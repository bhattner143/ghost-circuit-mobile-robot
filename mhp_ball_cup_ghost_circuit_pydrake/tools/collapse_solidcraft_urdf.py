#!/usr/bin/env python3
"""Collapse SolidCraft flat URDF (with +Y cup-rail prismatic joint) into 4 DOF links.

Reads the SolidCraft-exported flat URDF (where `jt_passive_wrist` is suppressed
so the kinematic graph is an open 2-branch tree):
  base_link_aka_shoulder_transmission
    ├── jt_upper_base (revolute)  -> upper_arm -> jt_lower_upper (revolute) -> lower_arm
    └── slider_jt (prismatic +Y)  -> cup_gantry

Merges fixed-joint connected parts into their 4 parent DOF links, scales each
link's CAD mass & central inertia tensor to realistic rig masses (validating SPD
and triangle inequalities for PyDrake), converts binary/ASCII STL meshes into
lightweight deduplicated Wavefront OBJ files under ``plant/assets/``, and
writes both ``plant/mhp_ball_cup_rail.urdf`` and ``plant/mhp_ball_cup_rail_obj.urdf``.
"""

from __future__ import annotations

import argparse
import copy
import math
import shutil
import struct
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

# Realistic physical hardware masses [kg]
TARGET_MASS_KG: dict[str, float] = {
    "base_link_aka_shoulder_transmission": 1.500,
    "upper_arm": 2.396,
    "lower_arm": 0.575,  # 0.480 kg MHP forearm + ~0.095 kg passive wrist stator + bearings
    "cup_gantry": 0.420,  # V-slot gantry carriage + 3D-printed post, shield, cup & wrist rotor
}


def rpy_to_R(rpy: np.ndarray) -> np.ndarray:
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def R_to_rpy(R: np.ndarray) -> np.ndarray:
    sp = max(-1.0, min(1.0, -float(R[2, 0])))
    p = math.asin(sp)
    cp = math.cos(p)
    if abs(cp) < 1e-9:
        r = 0.0
        y = math.atan2(-R[0, 1], R[1, 1])
    else:
        r = math.atan2(R[2, 1] / cp, R[2, 2] / cp)
        y = math.atan2(R[1, 0] / cp, R[0, 0] / cp)
    return np.array([r, p, y], dtype=float)


def origin_to_T(elem: ET.Element | None) -> np.ndarray:
    T = np.eye(4)
    if elem is None:
        return T
    xyz = [float(x) for x in elem.get("xyz", "0 0 0").split()]
    rpy = [float(x) for x in elem.get("rpy", "0 0 0").split()]
    T[:3, :3] = rpy_to_R(np.array(rpy))
    T[:3, 3] = xyz
    return T


def T_to_origin_attrs(T: np.ndarray) -> dict[str, str]:
    xyz = T[:3, 3]
    rpy = R_to_rpy(T[:3, :3])
    return {
        "xyz": f"{xyz[0]} {xyz[1]} {xyz[2]}",
        "rpy": f"{rpy[0]} {rpy[1]} {rpy[2]}",
    }


def inv_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def parse_inertia(inertial: ET.Element) -> tuple[float, np.ndarray, np.ndarray]:
    mass_el = inertial.find("mass")
    mass = float(mass_el.get("value")) if mass_el is not None else 0.0
    T = origin_to_T(inertial.find("origin"))
    com = T[:3, 3].copy()
    R = T[:3, :3]
    I_el = inertial.find("inertia")
    if I_el is None:
        return mass, com, np.eye(3) * 1e-6
    ixx = float(I_el.get("ixx", 0.0))
    ixy = float(I_el.get("ixy", 0.0))
    ixz = float(I_el.get("ixz", 0.0))
    iyy = float(I_el.get("iyy", 0.0))
    iyz = float(I_el.get("iyz", 0.0))
    izz = float(I_el.get("izz", 0.0))
    I_local = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=float)
    I_link = R @ I_local @ R.T
    return mass, com, 0.5 * (I_link + I_link.T)


def regularize_inertia(I: np.ndarray, mass: float) -> np.ndarray:
    """Guarantee symmetric positive-definite central inertia satisfying triangle inequalities."""
    I_sym = 0.5 * (I + I.T)
    vals, vecs = np.linalg.eigh(I_sym)
    min_eig = max(1e-5 * mass, 1e-6)
    vals = np.maximum(vals, min_eig)
    # Enforce triangle inequality: I_k <= I_i + I_j
    order = np.argsort(vals)
    v = vals[order].copy()
    if v[2] > v[0] + v[1] - 1e-7:
        v[2] = max(v[0] + v[1] - 1e-6, min_eig)
    vals[order] = v
    I_out = vecs @ np.diag(vals) @ vecs.T
    return 0.5 * (I_out + I_out.T)


def combine_inertias(
    parts: list[tuple[float, np.ndarray, np.ndarray]],
    target_mass: float | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    valid = [(m, c, I_c) for m, c, I_c in parts if m > 1e-9]
    m_tot = sum(m for m, _, _ in valid)
    if not valid or m_tot <= 1e-9:
        m_use = float(target_mass or 0.5)
        return m_use, np.zeros(3), np.eye(3) * (0.002 * m_use)
    com = sum(m * c for m, c, _ in valid) / m_tot
    I = np.zeros((3, 3), dtype=float)
    for m, c, I_c in valid:
        d = c - com
        I += I_c + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    if target_mass is not None and target_mass > 0.0:
        scale = float(target_mass) / m_tot
        m_tot = float(target_mass)
        I = I * scale
    I = regularize_inertia(I, m_tot)
    return m_tot, com, I


def _clean_link_name(raw_name: str, movable: list[ET.Element]) -> str:
    low = raw_name.lower()
    if "base_link" in low or "shoulder_transmission" in low:
        return "base_link_aka_shoulder_transmission"
    if "upper_arm" in low:
        return "upper_arm"
    if "lower_arm" in low:
        return "lower_arm"
    if "gantry" in low or "cup" in low:
        return "cup_gantry"
    # Fallback by joint name
    for j in movable:
        if j.find("child").get("link") == raw_name:
            jname = (j.get("name") or "").lower()
            if "upper_base" in jname:
                return "upper_arm"
            if "lower_upper" in jname:
                return "lower_arm"
            if "slider" in jname:
                return "cup_gantry"
    return raw_name


def stl_to_obj(stl_path: Path, obj_path: Path) -> None:
    """Convert binary or ASCII STL into compact deduplicated Wavefront OBJ."""
    data = stl_path.read_bytes()
    is_ascii = data[:5] == b"solid" and b"facet normal" in data[:512]
    if is_ascii:
        verts = []
        for line in data.decode("utf-8", "ignore").splitlines():
            s = line.strip()
            if s.startswith("vertex "):
                verts.append([float(x) for x in s.split()[1:4]])
        V_raw = np.array(verts, dtype=np.float32)
    else:
        n_tri = struct.unpack("<I", data[80:84])[0]
        dt = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("attr", "<u2")])
        arr = np.frombuffer(data, dtype=dt, offset=84, count=n_tri)
        V_raw = arr["v"].reshape(-1, 3)

    if len(V_raw) == 0:
        obj_path.write_text("# empty\nv 0 0 0\n")
        return

    # Deduplicate vertices quantized to 1e-6 m for fast Wavefront loading in PyDrake
    keys = np.round(V_raw.astype(np.float64), 6)
    _, unique_idx, inv_idx = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    # Preserve deterministic sorted order of unique_idx
    order = np.argsort(unique_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    V_uniq = V_raw[unique_idx[order]]
    F = (remap[inv_idx].reshape(-1, 3) + 1)

    lines = ["# Converted from STL by collapse_solidcraft_urdf.py\n"]
    lines.extend(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n" for v in V_uniq)
    lines.extend(f"f {f[0]} {f[1]} {f[2]}\n" for f in F)
    obj_path.write_text("".join(lines), encoding="utf-8")


def _indent(elem: ET.Element, level: int = 0) -> None:
    pad = "\n" + "  " * level
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = pad + "  "
        for i, child in enumerate(elem):
            _indent(child, level + 1)
            if not child.tail or not child.tail.strip():
                child.tail = pad + ("  " if i < len(elem) - 1 else "")
        if not elem[-1].tail or not elem[-1].tail.strip():
            elem[-1].tail = pad
    elif level and (not elem.tail or not elem.tail.strip()):
        elem.tail = pad


def collapse(
    in_urdf: Path,
    out_stl_urdf: Path,
    assets_dir: Path,
    *,
    convert_obj: bool = True,
) -> None:
    tree = ET.parse(in_urdf)
    root = tree.getroot()
    raw_dir = in_urdf.parent

    links = {el.get("name"): el for el in root.findall("link")}
    joints = list(root.findall("joint"))

    children: dict[str, list[tuple[str, ET.Element]]] = defaultdict(list)
    parent_of: dict[str, tuple[str, ET.Element]] = {}
    for j in joints:
        p = j.find("parent").get("link")
        c = j.find("child").get("link")
        children[p].append((c, j))
        parent_of[c] = (p, j)

    movable = [j for j in joints if j.get("type") in ("revolute", "prismatic", "continuous")]
    if not movable:
        raise RuntimeError(f"No movable joints found in {in_urdf}")

    body_roots: set[str] = {j.find("child").get("link") for j in movable}
    base_candidates = [n for n in links if "base_link" in n.lower() or "shoulder_transmission" in n.lower()]
    if base_candidates:
        base_root = base_candidates[0]
    else:
        base_root = movable[0].find("parent").get("link")
    body_roots.add(base_root)

    link_body: dict[str, str] = {}

    def flood(body: str, start: str) -> None:
        stack = [start]
        while stack:
            cur = stack.pop()
            if cur in link_body:
                continue
            link_body[cur] = body
            for ch, j in children[cur]:
                if j.get("type") == "fixed":
                    stack.append(ch)
            if cur in parent_of:
                p, j = parent_of[cur]
                if j.get("type") == "fixed" and p not in link_body:
                    stack.append(p)

    for br in sorted(body_roots):
        flood(br, br)

    changed = True
    while changed:
        changed = False
        for j in joints:
            if j.get("type") != "fixed":
                continue
            p = j.find("parent").get("link")
            c = j.find("child").get("link")
            if p in link_body and c not in link_body:
                link_body[c] = link_body[p]
                changed = True
            elif c in link_body and p not in link_body:
                link_body[p] = link_body[c]
                changed = True

    for n in links:
        if n not in link_body:
            link_body[n] = base_root

    T_root_link: dict[str, np.ndarray] = {br: np.eye(4) for br in body_roots}

    def ensure_T(link: str) -> np.ndarray:
        if link in T_root_link:
            return T_root_link[link]
        body = link_body[link]
        # BFS inside body from body_root
        prev: dict[str, tuple[str, np.ndarray]] = {}
        q = [body]
        seen = {body}
        while q:
            cur = q.pop(0)
            if cur == link:
                break
            for ch, j in children[cur]:
                if j.get("type") == "fixed" and link_body.get(ch) == body and ch not in seen:
                    seen.add(ch)
                    prev[ch] = (cur, origin_to_T(j.find("origin")))
                    q.append(ch)
            if cur in parent_of:
                p, j = parent_of[cur]
                if j.get("type") == "fixed" and link_body.get(p) == body and p not in seen:
                    seen.add(p)
                    prev[p] = (cur, inv_T(origin_to_T(j.find("origin"))))
                    q.append(p)
        if link not in prev:
            raise RuntimeError(f"Disconnected fixed component: {link} -> {body}")
        chain = []
        cur = link
        while cur != body:
            p, T_p_cur = prev[cur]
            chain.append((cur, T_p_cur))
            cur = p
        T = np.eye(4)
        for node, T_step in reversed(chain):
            T = T @ T_step
            T_root_link[node] = T.copy()
        return T_root_link[link]

    for n in links:
        ensure_T(n)

    out_name = {br: _clean_link_name(br, movable) for br in body_roots}
    order_pref = [
        "base_link_aka_shoulder_transmission",
        "upper_arm",
        "lower_arm",
        "cup_gantry",
    ]
    bodies_ordered = sorted(
        body_roots,
        key=lambda br: (order_pref.index(out_name[br]) if out_name[br] in order_pref else 99, out_name[br]),
    )

    robot = ET.Element("robot", {"name": "mhp_ball_cup_rail"})
    robot.append(ET.Comment(" Collapsed SolidCraft Open-Tree URDF (+Y rail slider_jt; passive wrist loop closed in PyDrake/Isaac) "))

    assets_dir.mkdir(parents=True, exist_ok=True)
    copied_meshes: set[str] = set()

    for br in bodies_ordered:
        clean_name = out_name[br]
        members = [n for n, b in link_body.items() if b == br]
        link_el = ET.SubElement(robot, "link", {"name": clean_name})
        link_el.append(ET.Comment(f" body root was {br}; {len(members)} CAD parts merged "))

        inertia_parts = []
        for n in members:
            in_el = links[n].find("inertial")
            if in_el is None:
                continue
            mass, com_l, I_l = parse_inertia(in_el)
            if mass <= 1e-9:
                continue
            T = T_root_link[n]
            R, t = T[:3, :3], T[:3, 3]
            inertia_parts.append((mass, R @ com_l + t, R @ I_l @ R.T))

        m_tot, com, I = combine_inertias(inertia_parts, TARGET_MASS_KG.get(clean_name))
        in_out = ET.SubElement(link_el, "inertial")
        ET.SubElement(in_out, "origin", {"xyz": f"{com[0]} {com[1]} {com[2]}", "rpy": "0 0 0"})
        ET.SubElement(in_out, "mass", {"value": f"{m_tot}"})
        ET.SubElement(in_out, "inertia", {
            "ixx": f"{I[0, 0]}", "ixy": f"{I[0, 1]}", "ixz": f"{I[0, 2]}",
            "iyy": f"{I[1, 1]}", "iyz": f"{I[1, 2]}", "izz": f"{I[2, 2]}",
        })

        for n in members:
            src = links[n]
            T_link = T_root_link[n]
            for tag in ("visual", "collision"):
                for el in src.findall(tag):
                    new_el = copy.deepcopy(el)
                    T_vis = T_link @ origin_to_T(el.find("origin"))
                    org_el = new_el.find("origin")
                    if org_el is None:
                        org_el = ET.Element("origin")
                        new_el.insert(0, org_el)
                    org_el.attrib.update(T_to_origin_attrs(T_vis))
                    geom = new_el.find("geometry")
                    mesh = geom.find("mesh") if geom is not None else None
                    if mesh is not None:
                        fn = mesh.get("filename", "")
                        rel = fn.replace("package://assets/", "").lstrip("/")
                        src_mesh = raw_dir / rel
                        if not src_mesh.is_file():
                            src_mesh = raw_dir / Path(rel).name
                        if src_mesh.is_file():
                            dst_stl = assets_dir / src_mesh.name
                            if src_mesh.name not in copied_meshes:
                                shutil.copy2(src_mesh, dst_stl)
                                if convert_obj and src_mesh.suffix.lower() == ".stl":
                                    stl_to_obj(dst_stl, dst_stl.with_suffix(".obj"))
                                copied_meshes.add(src_mesh.name)
                            mesh.set("filename", f"package://assets/{src_mesh.name}")
                    link_el.append(new_el)

    for j in movable:
        p_old = j.find("parent").get("link")
        c_old = j.find("child").get("link")
        p_body = link_body[p_old]
        c_body = link_body[c_old]
        assert c_body == c_old, f"Expected movable child {c_old} to be a body root"
        T_pb_cb = inv_T(T_root_link[p_old]) @ origin_to_T(j.find("origin"))
        new_j = ET.SubElement(robot, "joint", {"name": j.get("name"), "type": j.get("type")})
        ET.SubElement(new_j, "origin", T_to_origin_attrs(T_pb_cb))
        ET.SubElement(new_j, "parent", {"link": out_name[p_body]})
        ET.SubElement(new_j, "child", {"link": out_name[c_body]})
        axis = j.find("axis")
        if axis is not None:
            ET.SubElement(new_j, "axis", {"xyz": axis.get("xyz", "0 0 1")})
        limit = j.find("limit")
        if limit is not None:
            ET.SubElement(new_j, "limit", dict(limit.attrib))

    _indent(robot)
    out_stl_urdf.parent.mkdir(parents=True, exist_ok=True)
    xml_txt = '<?xml version="1.0"?>\n' + ET.tostring(robot, encoding="unicode") + "\n"
    out_stl_urdf.write_text(xml_txt, encoding="utf-8")
    print(f"Wrote {out_stl_urdf} ({len(bodies_ordered)} bodies, {len(copied_meshes)} unique meshes)")

    if convert_obj:
        obj_urdf = out_stl_urdf.with_name(out_stl_urdf.stem + "_obj.urdf")
        obj_urdf.write_text(xml_txt.replace(".stl", ".obj").replace(".STL", ".obj"), encoding="utf-8")
        print(f"Wrote {obj_urdf}")


def main() -> int:
    pkg = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", type=Path, default=pkg / "CAD" / "urdf_raw" / "mhp_ball_cup_flat.urdf")
    ap.add_argument("--out", type=Path, default=pkg / "plant" / "mhp_ball_cup_rail.urdf")
    ap.add_argument("--assets", type=Path, default=pkg / "plant" / "assets")
    args = ap.parse_args()
    collapse(args.inp, args.out, args.assets, convert_obj=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
