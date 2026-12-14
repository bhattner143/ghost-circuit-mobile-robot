"""MHP FK and computed cable-path result types."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cable.geometry_mhp import Rz
from cable.cable_config_mhp import CableRouteConfig  # noqa: F401 — re-export for callers


@dataclass
class CableLengths:
    """Geometric cable path lengths from routing geometry [m]."""

    lower_m: float
    upper_m: float
    lower_piece_m: list[float] = field(default_factory=list)
    upper_piece_m: list[float] = field(default_factory=list)

    @property
    def net_m(self) -> float:
        return self.lower_m - self.upper_m


@dataclass
class CablePathData:
    """Computed cable path geometry for one route in the world frame."""

    route: CableRouteConfig
    path_w: list
    phys_w: list
    phys_r: list
    T_spool_exit: np.ndarray
    T_gp1_entry: np.ndarray
    T_gp1_exit: np.ndarray
    T_gp2_entry: np.ndarray
    T_gp2_exit: np.ndarray
    T_gp3_entry: np.ndarray
    T_gp3_exit: np.ndarray
    T_roller_in: np.ndarray
    T_roller_out: np.ndarray
    helix_branch: int
    pieces: list
    length_m: float = 0.0
    piece_lengths_m: list = field(default_factory=list)


class MHPKinematics:
    """Forward kinematics for the 2-DOF MHP robot (fusion_v2 joint frames)."""

    _J1_IN_WORLD = np.array([0.045, 0.0, 0.1249])
    _J2_IN_UA = np.array([0.4, 0.0470711, 0.0141])

    def __init__(self, q1: float = 0.0, q2: float = 0.0):
        self.q1 = q1
        self.q2 = q2
        R1 = Rz(q1)
        R2 = Rz(q1 + q2)
        J1 = self._J1_IN_WORLD.copy()
        J2 = J1 + R1 @ self._J2_IN_UA
        self.R1 = R1
        self.R2 = R2
        self.J1 = J1
        self.J2 = J2

    def to_world(self, pos_in_link: np.ndarray, link: str) -> np.ndarray:
        """Transform *pos_in_link* (link frame) to world frame."""
        p = np.asarray(pos_in_link, float)
        if link in ("base_link", "world"):
            return p.copy()
        if link == "upper_arm":
            return self.J1 + self.R1 @ p
        if link == "lower_arm":
            return self.J2 + self.R2 @ p
        raise ValueError(f"Unknown link: {link!r}")

    def link_frame_rotation(self, link: str) -> np.ndarray:
        """3×3 rotation from *link* frame to world."""
        if link in ("base_link", "world"):
            return np.eye(3)
        if link == "upper_arm":
            return self.R1
        if link == "lower_arm":
            return self.R2
        raise ValueError(f"Unknown link: {link!r}")

    def cable_lengths(
        self,
        lower_route: CableRouteConfig,
        upper_route: CableRouteConfig,
    ) -> CableLengths:
        from cable.path_mhp import compute_cable_lengths_at_kin

        return compute_cable_lengths_at_kin(self, lower_route, upper_route)
