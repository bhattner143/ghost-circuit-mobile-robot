"""MHP cable route configuration dataclasses (CableComponent, CableRouteConfig)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

@dataclass
class CableComponent:
    """One element in the cable routing path: spool, guide pulley, elbow roller, or ball marker.

    Instances appear in two ordered lists inside :class:`CableRouteConfig`:

    ``physical`` list — the 7 real mechanical components (must be in this order)::

        [0] cable_anchor  : clamp point fixing the cable to the spool rim
        [1] spool drum    : rotation axis of the drive spool (r = 20 mm)
        [2] GP1           : first guide pulley  (r = 5 mm)
        [3] GP2           : mid-span guide pulley
        [4] GP3           : pre-elbow guide pulley
        [5] elbow roller  : large roller driven by the cable (r ≈ 39.4 mm)
        [6] cable endpoint: mount point on the lower arm

    ``path`` list — URDF ball-marker waypoints for *display* only.  These are
    not used in any tangent or arc calculations.

    Attributes
    ----------
    name            : Human-readable component name for debugging / legend labels.
    obj_filename    : OBJ mesh asset filename (e.g. 'steel_v_groove_guide_pulley.obj').
                      Loaded from ``cable/assets/`` for matplotlib rendering.
    link            : Name of the URDF link this component is rigidly attached to.
                      Must be one of 'base_link', 'upper_arm', 'lower_arm'.
    pos_in_link     : (3,) position of the component centre in the *link* frame [m].
                      Used by :meth:`MHPKinematics.to_world` to resolve world position.
    diameter_mm     : Outer diameter of the component [mm].  Half of this is the
                      radius used in tangent calculations.  Set to 0.0 for the
                      cable anchor (point contact) and cable endpoint.
    color           : Matplotlib hex colour string (e.g. '#E37629') for rendering.
    role            : Functional role string — one of:
                      'cable_anchor', 'spool', 'guide_pulley', 'elbow_roller', 'ball_marker'.
    cable           : Which cable this belongs to: 'lower', 'upper', or 'shared'
                      (the elbow roller is shared between both cables).
    note            : Optional annotation string for documentation / debugging.
    visual_pos_in_link : Optional override for the URDF visual origin xyz [m].
                         When set, the Meshcat renderer uses this position for the
                         3-D mesh instead of pos_in_link.  Used for the spool drum
                         which has a different visual origin vs its rotation axis.
    visual_rpy      : Optional override for the URDF visual origin rpy [rad].
    """
    name: str
    obj_filename: str
    link: str                  # 'base_link' | 'upper_arm' | 'lower_arm'
    pos_in_link: np.ndarray    # (3,) URDF visual origin xyz [m]  — cable routing position
    diameter_mm: float         # outer diameter [mm]; half = radius used in tangent math
    color: str                 # matplotlib colour for rendering
    role: str                  # 'spool' | 'guide_pulley' | 'elbow_roller' | 'ball_marker'
    cable: str                 # 'lower' | 'upper' | 'shared'
    note: str = ""             # optional annotation
    visual_pos_in_link: object = None  # URDF visual mesh position override (for spool)
    visual_rpy: object = None          # URDF visual mesh RPY override

    def __post_init__(self):
        # Ensure pos_in_link is always a float64 numpy array, even if a plain
        # list was passed at construction time.
        self.pos_in_link = np.asarray(self.pos_in_link, float)

@dataclass
class CableRouteConfig:
    """Full tendon cable description: physical components + ordered path markers.

    This is the static hardware description of one cable route.  It is combined
    with a :class:`MHPKinematics` instance in ``compute_cable_path()`` to
    produce the fully resolved :class:`CablePathData` at a given joint pose.

    Physical component ordering
    ---------------------------
    The ``physical`` list **must** be in this exact order for ``compute_cable_path``
    to correctly index into it::

        physical[0] = cable_anchor  (clamp on spool rim, diameter = 0)
        physical[1] = spool drum    (rotation axis, diameter = 40 mm)
        physical[2] = GP1           (first guide pulley, diameter = 10 mm)
        physical[3] = GP2           (mid-span guide pulley)
        physical[4] = GP3           (pre-elbow guide pulley)
        physical[5] = elbow roller  (large driven roller, diameter = 78.8 mm)
        physical[6] = cable endpoint(mount on lower arm)

    Tangent sequence parameters
    ---------------------------
    Five tangent segments connect consecutive physical components
    (spool→GP1, GP1→GP2, GP2→GP3, GP3→roller, roller→endpoint)::

        branch_sign_seq[i] : +1 or −1  — selects the ±Y tangent branch
                             for segment i.  +1 picks the +Y side (lower
                             cable), −1 picks the −Y side (upper cable).
        kind_seq[i]        : 'external' — both circles on the same side of
                             the tangent line (cable doesn't cross).
                             'internal' — cable crosses between the circles
                             (figure-8 geometry at the pre-elbow pulley).

    Spool helix
    -----------
    The cable wraps ``n_spool_turns`` times around the drive spool drum with
    an axial advance of ``spool_pitch_mm`` per wrap.  The total axial span
    of the helix is ``n_spool_turns × spool_pitch_mm`` millimetres.
    """
    name: str                       # human-readable cable name
    color: str                      # matplotlib hex colour for drawing
    physical: List[CableComponent]  # 7 physical components — order is critical (see above)
    path: List[CableComponent]      # URDF ball-marker waypoints (display only)
    # ── Tangent routing geometry ───────────────────────────────────────────
    branch_sign_seq: List[int]   # [+1/-1] for each of the 5 tangent segments (length 5)
    kind_seq: List[str]          # ['external'/'internal'] for each tangent segment (length 5)
    elbow_roller_arc_dir: str    # wrap direction around elbow roller: 'cw' or 'ccw'
    n_spool_turns: int = 2       # number of full cable wraps around the drive spool
    spool_pitch_mm: float = 2.5  # axial advance per wrap [mm] — controls helix Z-span
