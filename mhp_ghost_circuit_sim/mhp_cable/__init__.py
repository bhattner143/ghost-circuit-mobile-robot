"""Local MHP + exo cable routing for ``sfil_arm_mhp`` Meshcat viz.

Fork of ``manipulator_hybrid_planar_fusion_v3/mhp_cable`` (viz only).
Inertia / plant overlay stay in ``elbow_ak60_6_kv80`` — do not import them here.
"""

from .paths import ensure_cable_importable, package_root, repo_root_with_cable

ensure_cable_importable()

from .cables_mhp import (  # noqa: E402
    FusionV3MHPKinematics,
    build_lower_cable_config,
    build_upper_cable_config,
)
from .exo_damiao_cables import (  # noqa: E402
    compute_both_exo_cables,
    compute_exo_cable_path,
)

__all__ = [
    "FusionV3MHPKinematics",
    "build_lower_cable_config",
    "build_upper_cable_config",
    "compute_both_exo_cables",
    "compute_exo_cable_path",
    "ensure_cable_importable",
    "package_root",
    "repo_root_with_cable",
]
