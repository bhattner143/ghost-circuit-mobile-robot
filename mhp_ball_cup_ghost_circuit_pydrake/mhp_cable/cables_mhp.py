"""MHP cable routes for fusion_v3 (``.../fusion_v3/mhp_cable/``).

Remaps shared repo ``cable/cables_*_mhp`` configs into SolidCraft link frames
(arm is Rz(+90°) vs Onshape fusion_v2). Z matches v2 — no Δz offset.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .paths import ensure_cable_importable

# Shared MHP cable stack at repo root ``cable/``
ensure_cable_importable()

from cable.cables_lower_mhp import build_lower_cable_config as _build_lower_fusion
from cable.cables_upper_mhp import build_upper_cable_config as _build_upper_fusion
from cable.cable_config_mhp import CableComponent, CableRouteConfig
from cable.geometry_mhp import Rz

# fusion_v2 upper_arm / lower_arm → fusion_v3: Rz(+90°)
#   (x, y, z) ↦ (−y, x, z)
_R_UA = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

# Actual drive_spool drum axis in fusion_v3 upper_arm (matches drive_axle /
# 626-2RS bearings at x=0, y=-0.0595 m; R = 20 mm).  The upstream v2 config
# placed the spool centre at the back-rim clamp marker (-0.0795, 0) instead of
# the drum axis (-0.0595, 0), shifting the spool helix 20 mm off the drum.
_SPOOL_AXIS_XY_UA = np.array([0.0, -0.0595])
_SPOOL_CLAMP_XY_UA = np.array([0.0, -0.0795])  # -Y rim (angle = -90°, R = 20 mm)
_SPOOL_TURNS_V3 = 4
_SPOOL_PITCH_MM_V3 = 4.25  # 4 * 4.25 mm = 17.0 mm span (15.5→32.5 mm & 64.5→47.5 mm)

# SolidCraft fusion_v3 asset filenames and URDF visual origins (in link frames)
_V3_SPOOL_OBJ = "arm_exo_cables_solidcraft_flat-drive_spool.obj"
_V3_SPOOL_VIS_POS = np.array([1.9093345503444234e-09, 0.225, 0.1268])
_V3_SPOOL_VIS_RPY = np.array([0.0, 0.0, -np.pi / 2])

_V3_GP_OBJ = "arm_exo_cables_solidcraft_flat-Steel_V-Groove_Guide_Pulley_-_4x13x6mm.obj"
_V3_GP_VIS_RPY = np.array([0.0, 0.0, -np.pi / 2])

_V3_ROLLER_OBJ = "arm_exo_cables_solidcraft_flat-MHP_Arm_00_Elbow_Roller_v1.obj"
_V3_ROLLER_VIS_POS = np.array([0.0, 0.0, 0.0259])
_V3_ROLLER_VIS_RPY = np.array([0.0, 0.0, np.pi / 2])


def _map_xy(p) -> np.ndarray:
    return _R_UA @ np.asarray(p, float)


def _map_component(comp: CableComponent) -> CableComponent:
    if comp.link not in ("upper_arm", "lower_arm"):
        return comp
    pos = _map_xy(comp.pos_in_link)
    kwargs: dict = {"pos_in_link": pos}
    if comp.link == "upper_arm":
        if comp.role == "spool":
            kwargs["pos_in_link"] = np.array([_SPOOL_AXIS_XY_UA[0], _SPOOL_AXIS_XY_UA[1], pos[2]])
            kwargs["obj_filename"] = _V3_SPOOL_OBJ
            kwargs["visual_pos_in_link"] = _V3_SPOOL_VIS_POS.copy()
            kwargs["visual_rpy"] = _V3_SPOOL_VIS_RPY.copy()
        elif comp.role == "cable_anchor" or ("spool" in comp.obj_filename and "start" in comp.obj_filename):
            kwargs["pos_in_link"] = np.array([_SPOOL_CLAMP_XY_UA[0], _SPOOL_CLAMP_XY_UA[1], pos[2]])
        elif comp.role == "guide_pulley":
            kwargs["obj_filename"] = _V3_GP_OBJ
            kwargs["visual_pos_in_link"] = pos.copy()
            kwargs["visual_rpy"] = _V3_GP_VIS_RPY.copy()
    elif comp.link == "lower_arm" and comp.role == "elbow_roller":
        kwargs["obj_filename"] = _V3_ROLLER_OBJ
        kwargs["visual_pos_in_link"] = _V3_ROLLER_VIS_POS.copy()
        kwargs["visual_rpy"] = _V3_ROLLER_VIS_RPY.copy()
    elif comp.visual_pos_in_link is not None:
        kwargs["visual_pos_in_link"] = _map_xy(comp.visual_pos_in_link)
    return replace(comp, **kwargs)


def _map_route(route: CableRouteConfig, meshcat_name: str) -> CableRouteConfig:
    # Short ASCII name: Drake Meshcat path segment (no spaces / special chars).
    return replace(
        route,
        name=meshcat_name,
        physical=[_map_component(c) for c in route.physical],
        path=[_map_component(c) for c in route.path],
        n_spool_turns=_SPOOL_TURNS_V3,
        spool_pitch_mm=_SPOOL_PITCH_MM_V3,
    )


def build_lower_cable_config() -> CableRouteConfig:
    """Lower (+Y in fusion_v2 / remapped) shoulder cable for fusion_v3.

    Orange tube on the **+Y** side of the upper arm (world Y after FK at q=0).
    """
    return _map_route(_build_lower_fusion(), "cable_lower")


def build_upper_cable_config() -> CableRouteConfig:
    """Upper (−Y in fusion_v2 / remapped) elbow cable for fusion_v3.

    Purple tube on the **−Y** side of the upper arm (world Y after FK at q=0).
    """
    return _map_route(_build_upper_fusion(), "cable_upper")


def _T_xyz_rpy(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    """URDF origin → 4×4 (rpy = fixed XYZ / extrinsic ZYX)."""
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    R = np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T


def _T_rz(q: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rz(q)
    return T


class FusionV3MHPKinematics:
    """FK for fusion_v3 arm joints (matches collapsed SolidCraft URDF).

    Same duck-typed API as :class:`cable.types_mhp.MHPKinematics` so
    ``path_mhp.compute_cable_path`` / Meshcat tube drawing work unchanged.
    """

    # From arm_exo_cables.urdf movable joints
    _J1_XYZ = np.array([0.045, 0.0, 0.1249])
    _J1_RPY = np.array([0.0, 0.0, -np.pi / 2])
    _J2_XYZ = np.array([-0.047071065902707765, 0.399999998206959, 0.0141])
    _J2_RPY = np.array([0.0, 0.0, 0.0])

    def __init__(self, q1: float = 0.0, q2: float = 0.0):
        self.q1 = float(q1)
        self.q2 = float(q2)
        # URDF: X_parent_child(q) = X_origin * Rot_z(q)
        self._T_upper = (
            _T_xyz_rpy(self._J1_XYZ, self._J1_RPY) @ _T_rz(self.q1)
        )
        self._T_lower = (
            self._T_upper
            @ _T_xyz_rpy(self._J2_XYZ, self._J2_RPY)
            @ _T_rz(self.q2)
        )
        self.R1 = self._T_upper[:3, :3].copy()
        self.R2 = self._T_lower[:3, :3].copy()
        self.J1 = self._T_upper[:3, 3].copy()
        self.J2 = self._T_lower[:3, 3].copy()

    def to_world(self, pos_in_link: np.ndarray, link: str) -> np.ndarray:
        p = np.asarray(pos_in_link, float)
        if link in ("base_link", "base_link_aka_shoulder_transmission", "world"):
            return p.copy()
        if link == "upper_arm":
            return self._T_upper[:3, :3] @ p + self._T_upper[:3, 3]
        if link == "lower_arm":
            return self._T_lower[:3, :3] @ p + self._T_lower[:3, 3]
        raise ValueError(f"Unknown link: {link!r}")

    def link_frame_rotation(self, link: str) -> np.ndarray:
        if link in ("base_link", "base_link_aka_shoulder_transmission", "world"):
            return np.eye(3)
        if link == "upper_arm":
            return self.R1
        if link == "lower_arm":
            return self.R2
        raise ValueError(f"Unknown link: {link!r}")
