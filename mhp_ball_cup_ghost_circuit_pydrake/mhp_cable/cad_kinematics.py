"""CAD-aligned kinematics mapping URDF joint angles to world-frame cable & spring paths."""

from __future__ import annotations

import numpy as np

from .cables_mhp import FusionV3MHPKinematics

# Home pose offsets of `arm_rail_cup_passive_wrist.solidcraft` relative to
# FusionV3MHPKinematics (measured to 1e-6 rad from SolidCraft occurrences & URDF joints).
Q1_HOME_OFFSET_RAD = float(np.radians(-58.76379405))
Q2_HOME_OFFSET_RAD = float(np.radians(58.59037811 - (-58.76379405)))


def cad_aligned_kinematics(q1_urdf: float, q2_urdf: float) -> FusionV3MHPKinematics:
    """Return `FusionV3MHPKinematics` matching `mhp_ball_cup_rail_obj.urdf` at `(q1_urdf, q2_urdf)`."""
    return FusionV3MHPKinematics(
        Q1_HOME_OFFSET_RAD + float(q1_urdf),
        Q2_HOME_OFFSET_RAD + float(q2_urdf),
    )


def compute_passive_wrist_yaw_deg(q1_urdf: float, q2_urdf: float) -> float:
    """Passive wrist bearing yaw change [deg] relative to home (`q1_urdf = q2_urdf = 0`).

    Because the rail carriage is prismatic along +Y (zero rotation), the wrist
    stator-to-rotor relative yaw angle is `q1_urdf + q2_urdf`.
    """
    return float(np.degrees(float(q1_urdf) + float(q2_urdf)))
