"""Damiao motor → exosleeve_elbow_spool_v2 antagonist cable routes (fusion_v3).

Physical layout
---------------
* ``right_pulley`` / ``left_pulley`` — Damiao DM-J4310 drive pulleys on ``upper_arm``.
* ``exosleeve_elbow_spool_v2`` — dual-groove elbow spool on ``lower_arm``.

Antagonist pairing (bench + user)::

    YELLOW  right_pulley → UPPER groove  — external tangent, wrap **CCW**
    BLUE    left_pulley  → LOWER groove  — external tangent, wrap **CW**

Geometry measured from the URDF visual meshes (link frames):

* Spool: centred on the elbow axis (0, 0) of ``lower_arm``; both V-grooves have
  root radius 17.5 mm at z = 75.7 mm (lower) and 86.4 mm (upper).
* Damiao drums: radius 20.0 mm, centres (±) at y = 17.9 mm on ``upper_arm``;
  drum surface spans z ≈ 82.6–101.8 mm, so both groove planes land on it.

Colours are deliberately distinct from the MHP manipulator cables
(orange ``#E37629`` / purple ``#8B34C4``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .paths import ensure_cable_importable

ensure_cable_importable()

from cable.geometry_mhp import arc_pts_3d, compute_tangent, polyline_length_m

# ── Spool (lower_arm) ─────────────────────────────────────────────────────────
EXO_SPOOL_XY = np.array([0.0, 0.0])
EXO_SPOOL_R = 0.0175
EXO_SPOOL_Z_LOWER = 0.0757
EXO_SPOOL_Z_UPPER = 0.0864

# ── Damiao pulleys (upper_arm) ────────────────────────────────────────────────
LEFT_PULLEY_XY = np.array([-0.0859, 0.0179])
RIGHT_PULLEY_XY = np.array([0.0883, 0.0179])
DAMIAO_PULLEY_R = 0.0200

_J2_Z = 0.0141
LEFT_PULLEY_Z = EXO_SPOOL_Z_LOWER + _J2_Z
RIGHT_PULLEY_Z = EXO_SPOOL_Z_UPPER + _J2_Z

# External tangents + wrap sense (user-specified)
# Yellow / right / upper: external, anti-clockwise
# Blue   / left  / lower: external, clockwise
YELLOW = "#F2C200"
BLUE = "#1E6FE0"

# Cable clamp: raised block on the spool spanning ≈30°–68° in the lower_arm
# frame (same angle for both grooves); the cable terminates at its centre.
EXO_SPOOL_ANCHOR_ANG = np.deg2rad(49.3)


@dataclass
class ExoCablePath:
    name: str
    color: str
    pieces: list
    length_m: float
    pulley_center_w: np.ndarray
    spool_center_w: np.ndarray
    radius_pulley: float
    radius_spool: float
    spool_wrap_dir: str
    anchor_w: np.ndarray
    spool_wrap_rad: float

def _spool_center_la(z: float) -> np.ndarray:
    return np.array([EXO_SPOOL_XY[0], EXO_SPOOL_XY[1], z], float)


def _pulley_center_ua(xy: np.ndarray, z: float) -> np.ndarray:
    return np.array([xy[0], xy[1], z], float)


def _spool_anchor_la(z: float) -> np.ndarray:
    return np.array([
        EXO_SPOOL_XY[0] + EXO_SPOOL_R * np.cos(EXO_SPOOL_ANCHOR_ANG),
        EXO_SPOOL_XY[1] + EXO_SPOOL_R * np.sin(EXO_SPOOL_ANCHOR_ANG),
        z,
    ], float)


def _directed_spool_wrap(
    spo_w: np.ndarray,
    radius: float,
    T_in: np.ndarray,
    anchor_w: np.ndarray,
    direction: str,
    q2: float,
    n: int = 64,
) -> tuple[np.ndarray, float]:
    """Wrap on spool from tangent entry ``T_in`` in CCW/CW until the clamp ``anchor_w``.

    The spool is centred on the elbow axis, so the wrap changes exactly as
    ``wrap(q2) = wrap(0) ± q2`` (+ for CCW). ``wrap(0)`` is taken in [0, 2π) and
    the result is unwrapped continuously in ``q2``. A wrap ≤ 0 means the cable
    has unwound past the clamp (caller then runs it straight to the clamp).

    Returns ``(points, wrap_angle_rad)``.
    """
    if direction not in ("ccw", "cw"):
        raise ValueError(direction)
    cx, cy, cz = float(spo_w[0]), float(spo_w[1]), float(spo_w[2])
    a_in = np.arctan2(float(T_in[1]) - cy, float(T_in[0]) - cx)
    a_anc = np.arctan2(float(anchor_w[1]) - cy, float(anchor_w[0]) - cx)
    s = 1.0 if direction == "ccw" else -1.0
    sweep = s * (a_anc - a_in)
    wrap0 = float(np.mod(sweep - s * q2, 2.0 * np.pi))
    sweep = wrap0 + s * q2
    if sweep <= 0.0:
        return np.empty((0, 3), np.float32), sweep
    sign = 1.0 if direction == "ccw" else -1.0
    ang = a_in + sign * np.linspace(0.0, sweep, n)
    pts = np.column_stack([
        cx + radius * np.cos(ang),
        cy + radius * np.sin(ang),
        np.full(n, cz),
    ]).astype(np.float32)
    return pts, sweep


def compute_exo_cable_path(kin, *, side: str) -> ExoCablePath:
    """World-frame Damiao→exo-spool path.

    ``side``: ``"right"`` / ``"yellow"`` → upper groove, external, CCW  
              ``"left"`` / ``"blue"`` → lower groove, external, CW
    """
    side = side.lower()
    if side in ("right", "yellow", "orange", "upper"):
        pul_ua = _pulley_center_ua(RIGHT_PULLEY_XY, RIGHT_PULLEY_Z)
        spo_la = _spool_center_la(EXO_SPOOL_Z_UPPER)
        spool_dir = "ccw"       # anti-clockwise
        name = "exo_yellow_upper"
        color = YELLOW
    elif side in ("left", "blue", "lower"):
        pul_ua = _pulley_center_ua(LEFT_PULLEY_XY, LEFT_PULLEY_Z)
        spo_la = _spool_center_la(EXO_SPOOL_Z_LOWER)
        spool_dir = "cw"        # clockwise
        name = "exo_blue_lower"
        color = BLUE
    else:
        raise ValueError(f"side must be right/yellow or left/blue, got {side!r}")

    # compute_tangent branch +1 puts both centres on the right of travel (CW wrap),
    # branch -1 puts them on the left (CCW wrap).
    branch = -1 if spool_dir == "ccw" else +1

    pul_w = kin.to_world(pul_ua, "upper_arm")
    spo_w = kin.to_world(spo_la, "lower_arm")

    plane_z = float(spo_w[2])
    pul_w = pul_w.copy()
    pul_w[2] = plane_z

    # External tangent pulley → spool (same plane)
    T_pul, T_spo = compute_tangent(
        pul_w, DAMIAO_PULLEY_R,
        spo_w, EXO_SPOOL_R,
        branch=branch,
        kind="external",
    )
    T_pul[2] = plane_z
    T_spo[2] = plane_z

    # Exo spool wrap: external arrival, then CCW (yellow) or CW (blue) to the clamp
    anchor_w = kin.to_world(_spool_anchor_la(spo_la[2]), "lower_arm")
    anchor_w[2] = plane_z
    spool_wrap, spool_wrap_ang = _directed_spool_wrap(
        spo_w, EXO_SPOOL_R, T_spo, anchor_w, direction=spool_dir, q2=kin.q2, n=72,
    )
    if spool_wrap_ang <= 0.0:
        # Fully unwound: free span runs from the drum straight to the clamp.
        T_pul, T_spo = compute_tangent(
            pul_w, DAMIAO_PULLEY_R, anchor_w, 0.0, branch=branch, kind="external",
        )
        T_pul[2] = plane_z
        T_spo = anchor_w.copy()

    # Damiao pulley wrap into the free span (same sense as spool for that side)
    a_exit = np.arctan2(T_pul[1] - pul_w[1], T_pul[0] - pul_w[0])
    pul_wrap_ang = np.deg2rad(150.0)
    if spool_dir == "ccw":
        a_back = a_exit - pul_wrap_ang
        pul_dir = "ccw"
    else:
        a_back = a_exit + pul_wrap_ang
        pul_dir = "cw"
    T_pul_back = np.array([
        pul_w[0] + DAMIAO_PULLEY_R * np.cos(a_back),
        pul_w[1] + DAMIAO_PULLEY_R * np.sin(a_back),
        plane_z,
    ])
    pul_wrap = arc_pts_3d(
        pul_w, DAMIAO_PULLEY_R, T_pul_back, T_pul, n=36, direction=pul_dir,
    )

    straight = np.vstack([T_pul, T_spo]).astype(np.float32)

    pieces = [pul_wrap, straight] + ([spool_wrap] if len(spool_wrap) else [])
    length = sum(polyline_length_m(p) for p in pieces)
    return ExoCablePath(
        name=name,
        color=color,
        pieces=pieces,
        length_m=length,
        pulley_center_w=pul_w,
        spool_center_w=spo_w,
        radius_pulley=DAMIAO_PULLEY_R,
        radius_spool=EXO_SPOOL_R,
        spool_wrap_dir=spool_dir,
        anchor_w=anchor_w,
        spool_wrap_rad=spool_wrap_ang,
    )


def compute_both_exo_cables(kin) -> tuple[ExoCablePath, ExoCablePath]:
    """Return ``(yellow/upper/CCW, blue/lower/CW)``."""
    return (
        compute_exo_cable_path(kin, side="yellow"),
        compute_exo_cable_path(kin, side="blue"),
    )
