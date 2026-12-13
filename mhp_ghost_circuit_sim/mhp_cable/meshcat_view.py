"""Default Meshcat camera for the fusion_v3 arm (~0.5–1 m workspace)."""
from __future__ import annotations

import numpy as np


def frame_fusion_v3_arm(meshcat) -> None:
    """Point the camera at the shoulder/upper-arm so the CAD is visible."""
    # eye (camera), target (look-at) — world frame [m]
    eye = np.array([0.55, -0.85, 0.40])
    target = np.array([0.18, 0.02, 0.10])
    meshcat.SetCameraPose(eye, target)
