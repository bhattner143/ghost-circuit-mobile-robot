"""Drake Meshcat cable tubes for MHP routes."""
from __future__ import annotations

import numpy as np

try:
    from pydrake.math import RigidTransform, RotationMatrix
    from pydrake.geometry import Cylinder as _DrakeCylinder, Rgba as _DrakeRgba
    DRAKE_AVAILABLE = True
except ImportError:
    DRAKE_AVAILABLE = False

from cable.path_mhp import compute_cable_path
from cable.cable_config_mhp import CableRouteConfig
from cable.types_mhp import MHPKinematics

# Last drawn tube count per Meshcat instance / route.
_CABLE_SEG_COUNTS: dict[tuple[int, str], int] = {}


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build a 4×4 homogeneous transform from a 3×3 rotation and 3-vec translation."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def cylinder_transform_drake(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """4×4 transform mapping a Z-aligned Drake cylinder onto segment p1→p2."""
    mid = (p1 + p2) / 2.0
    direction = p2 - p1
    length = np.linalg.norm(direction)
    if length < 1e-9:
        return make_transform(np.eye(3), mid)
    direction = direction / length

    z_axis = np.array([0.0, 0.0, 1.0])
    dot = np.clip(np.dot(z_axis, direction), -1.0, 1.0)
    if 1.0 - dot < 1e-8:
        R = np.eye(3)
    elif 1.0 + dot < 1e-8:
        R = np.diag([-1.0, -1.0, 1.0]).astype(float)
    else:
        axis = np.cross(z_axis, direction)
        axis /= np.linalg.norm(axis)
        angle = np.arccos(dot)
        K = np.array(
            [
                [0, -axis[2], axis[1]],
                [axis[2], 0, -axis[0]],
                [-axis[1], axis[0], 0],
            ]
        )
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    return make_transform(R, mid)


def _draw_cables_drake(
    scene: dict,
    kin: "MHPKinematics",
    lower: CableRouteConfig,
    upper: CableRouteConfig,
    radius_m: float = 0.0015,
    *,
    clear: bool = False,
) -> None:
    """(Re)draw cable centre-line tubes on a Drake Meshcat server."""
    if not DRAKE_AVAILABLE:
        raise RuntimeError("pydrake is required for update_mhp_cable_tubes")

    drake_mc = scene["drake_mc"]
    mc_id = id(drake_mc)
    if clear:
        drake_mc.Delete("cables")
        for route in (lower, upper):
            _CABLE_SEG_COUNTS.pop((mc_id, route.name), None)

    for route in (lower, upper):
        cp = compute_cable_path(route, kin, cable_loc=route.path[0].cable)
        hex_str = route.color.lstrip("#")
        cable_rgba = _DrakeRgba(
            int(hex_str[0:2], 16) / 255.0,
            int(hex_str[2:4], 16) / 255.0,
            int(hex_str[4:6], 16) / 255.0,
            1.0,
        )
        seg_idx = 0
        for piece in cp.pieces:
            pts = piece
            for k in range(len(pts) - 1):
                p1, p2 = pts[k].astype(float), pts[k + 1].astype(float)
                seg_len = np.linalg.norm(p2 - p1)
                if seg_len < 1e-6:
                    continue
                T44 = cylinder_transform_drake(p1, p2)
                X = RigidTransform(RotationMatrix(T44[:3, :3]), T44[:3, 3])
                path = f"cables/{route.name}/seg_{seg_idx}"
                drake_mc.SetObject(path, _DrakeCylinder(radius_m, seg_len), cable_rgba)
                drake_mc.SetTransform(path, X)
                seg_idx += 1

        key = (mc_id, route.name)
        prev = 0 if clear else _CABLE_SEG_COUNTS.get(key, 0)
        for j in range(seg_idx, prev):
            drake_mc.Delete(f"cables/{route.name}/seg_{j}")
        _CABLE_SEG_COUNTS[key] = seg_idx


def update_mhp_cable_tubes(
    drake_mc,
    lower: CableRouteConfig,
    upper: CableRouteConfig,
    q1: float,
    q2: float,
    kin: MHPKinematics | None = None,
    radius_m: float = 0.0015,
    *,
    clear: bool = False,
) -> None:
    """Redraw MHP cable centre-line tubes on an existing Drake Meshcat server."""
    if kin is None:
        kin = MHPKinematics(q1, q2)
    _draw_cables_drake(
        {"drake_mc": drake_mc, "mode": "drake"},
        kin,
        lower,
        upper,
        radius_m=radius_m,
        clear=clear,
    )
