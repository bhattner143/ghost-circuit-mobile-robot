"""
cable — MHP tendon routing (local fork under ``sfil_arm_mhp/``).

Independent copy of repo-root ``cable/`` for Meshcat viz. Edit here freely;
does not affect ``elbow_low_tension/06`` or repo ``cable/``.

Preferred imports::

    from cable.path_mhp import compute_cable_lengths_at_kin, compute_cable_path
    from cable.meshcat_mhp import update_mhp_cable_tubes, cylinder_transform_drake
    from cable.cables_mhp import build_lower_cable_config, build_upper_cable_config
    from cable.routing import spring_zigzag_points
"""

from cable.cables_mhp import (  # noqa: F401
    build_lower_cable_config,
    build_upper_cable_config,
)
from cable.routing import spring_zigzag_points  # noqa: F401
