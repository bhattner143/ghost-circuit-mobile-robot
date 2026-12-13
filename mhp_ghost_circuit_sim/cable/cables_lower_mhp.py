"""Lower (+Y shoulder side) cable route configuration for the MHP manipulator.

The **lower cable** runs along the +Y side of the upper arm.  When this cable
is pulled (spool reels in), the elbow joint angle q2 *increases* (flexion).
When the lower cable is taut, the upper cable is slack.

Routing topology (upper_arm frame)
-----------------------------------
::

    Shoulder spool (+Y groove, Z=15.5 mm)
        ↓ helical wrap, 3 turns, CCW (helix_branch = −1 / CW in world frame)
    Spool exit (tangent departure at +Y, Z≃0.024 m)
        ↓ external tangent, branch +1
    GP1 at (x=−0.041, y=+0.034, z=0.033) in upper_arm
        ↓ external tangent, branch +1
    GP2 at (x=+0.330, y=+0.034, z=0.032) in upper_arm
        ↓ internal tangent, branch +1  [← cable crosses toward centreline here]
    GP3 at (x=+0.353, y=+0.017, z=0.032) in upper_arm
        ↓ external tangent, branch −1
    Elbow roller +Y groove at (x≈0, y≈0, z=0.018) in lower_arm
        ↓ CCW arc around roller
    Cable endpoint at lower_arm mount (lower groove, Z=18.4 mm)

All positions are in the link frame specified by each CableComponent.link.
"""
from __future__ import annotations

from cable.cable_config_mhp import CableComponent, CableRouteConfig

def build_lower_cable_config() -> CableRouteConfig:
    """Build the :class:`CableRouteConfig` for the lower (+Y) elbow cable.

    The lower cable occupies the +Y groove of the shoulder spool (Z=15.5 mm)
    and the lower groove of the elbow roller (Z=18.4 mm on the lower arm).

    Tangent sequence (5 segments in order)
    ---------------------------------------
    branch_sign_seq = [+1, +1, +1, -1, -1]::

        [0] Spool  → GP1    : external, +1  (both on +Y side)
        [1] GP1    → GP2    : external, +1  (both on +Y side)
        [2] GP2    → GP3    : internal, +1  (cable crosses from +Y toward arm centreline)
        [3] GP3    → Roller : external, -1  (approaches roller from −Y after crossing)
        [4] Roller → EP     : external, -1  (leaves roller on −Y side toward lower arm)

    kind_seq = ['external', 'external', 'internal', 'external', 'external']

    Elbow roller arc direction: 'ccw' (counter-clockwise in XY plane).
    Spool wraps: 3 turns, pitch = 2.5 mm (default).

    Returns
    -------
    CableRouteConfig  — fully populated lower cable configuration.
    """
    # ── Colour palette for this cable ───────────────────────────────────────────
    _C_LINE  = "#E37629"   # cable centre-line in matplotlib / Meshcat — orange
    _C_SPOOL = "#D45F00"   # drive spool marker
    _C_GUIDE = "#333333"   # guide pulleys (dark grey)
    _C_ROLLER= "#888888"   # elbow roller (mid-grey; shared with upper cable)
    _C_BALL  = "#87CEEB"   # sky-blue ball markers (URDF path waypoints)
    _C_LO_ARM= "#FFA500"   # lower-arm entry/exit endpoint marker

    # ─────────────────────────────────────────────────────────────────────────────
    # SPOOL POSITION CALCULATION (in upper_arm frame)
    #
    # Two different spool positions exist in the system:
    #
    # (1) URDF PHYSICAL POSITION [0.225, 0, 0.1268] (m)
    #     → From: manipulator_hybrid_planar_fusion_obj.urdf line ~391
    #     → Origin: Onshape CAD model geometry (mhp_arm_00_elbow_spool_v2.obj location)
    #     → Purpose: 3D visualization in Meshcat/Drake
    #     → Represents: Actual spool drum location inside the shoulder transmission housing
    #     → Note: High Z (0.1268 m) because spool sits near top of housing
    #
    # (2) CABLE ROUTING POSITION [-0.0795, 0, 0.0155] (m) ← USED HERE
    #
    #     EXTRACTION PROCESS (NOT CALCULATED):
    #     ─────────────────────────────────────
    #     Source: URDF file line 664, ball_cable_spool_upper_arm_start marker
    #
    #     URDF snippet:
    #       <!-- Part ball_cable_spool_upper_arm_start_2 -->
    #       <visual>
    #         <origin xyz="-0.0795 1.76602e-13 0.0155" rpy="..."/>
    #         <geometry>
    #           <mesh filename="package://assets/ball_cable_spool_upper_arm_start.obj"/>
    #         </geometry>
    #       </visual>
    #
    #     Value breakdown:
    #       X = -0.0795 m  ← backward from shoulder joint (negative direction)
    #       Y = 1.76602e-13 m ≈ 0  ← numerical precision artifact (Onshape export)
    #       Z = 0.0155 m   ← at lower arm channel height (18.4 mm groove level)
    #
    #     This position marks where the cable EXITS the housing into the arm channel.
    #     It was placed by the Onshape CAD designer as a reference point for cable routing.
    #
    # Why different positions?
    #   The physical spool (0.225, 0, 0.1268) is INSIDE the transmission housing.
    #   For cable routing visualization, we show the CABLE EXIT POINT (cable emerges from
    #   housing at -0.0795, 0, 0.0155) where the cable actually starts routing through
    #   pulleys. This makes the 2D visualization show the cable path from its actual
    #   routing starting point, not from the deep spool drum location.
    #
    # Coordinate system (upper_arm frame):
    #   Origin: jt_upper_base joint center
    #   X: along upper arm length (+ toward J2)
    #   Y: perpendicular (+ in original arm orientation)
    #   Z: vertical (+ upward)
    # ─────────────────────────────────────────────────────────────────────────────

    physical = [
        CableComponent(
            name="Cable anchor (clamp on spool rim)",
            obj_filename="ball_cable_spool_upper_arm_start.obj",
            link="upper_arm",
            pos_in_link=[-0.0795, -0.020, 0.0155],  # on spool rim at -Y, r=20mm from centre
            diameter_mm=0.0,
            color=_C_SPOOL,
            role="cable_anchor",
            cable="lower",
            note="Physical clamp point where lower cable is fixed to spool drum, -Y side",
        ),
        CableComponent(
            name="Shoulder drive spool",
            obj_filename="mhp_arm_00_elbow_spool_v2__2.obj",
            link="upper_arm",
            pos_in_link=[-0.0795, 1.76602e-13, 0.0155],
            diameter_mm=40.0,
            color=_C_SPOOL,
            role="spool",
            cable="lower",
            note="Drive spool drum — lower cable groove, Z=15.5 mm",
            visual_pos_in_link=[0.225, 0.0, 0.1268],
            visual_rpy=[0.0, 0.0, 3.14159],
        ),
        CableComponent(
            name="Guide pulley 1 (+Y)",
            obj_filename="steel_v_groove_guide_pulley___4x13x6mm.obj",
            link="upper_arm",
            pos_in_link=[-0.0409243, 0.03445, 0.0325],
            diameter_mm=10.0,
            color=_C_GUIDE,
            role="guide_pulley",
            cable="lower",
            note="First guide pulley, +Y side",
        ),
        CableComponent(
            name="Guide pulley 2 (+Y)",
            obj_filename="steel_v_groove_guide_pulley___4x13x6mm.obj",
            link="upper_arm",
            pos_in_link=[0.33, 0.03445, 0.0324],
            diameter_mm=10.0,
            color=_C_GUIDE,
            role="guide_pulley",
            cable="lower",
            note="Mid-span guide pulley, +Y side",
        ),
        CableComponent(
            name="Guide pulley 3 (+Y)",
            obj_filename="steel_v_groove_guide_pulley___4x13x6mm.obj",
            link="upper_arm",
            pos_in_link=[0.353129, 0.0165902, 0.0324],
            diameter_mm=10.0,
            color=_C_GUIDE,
            role="guide_pulley",
            cable="lower",
            note="Pre-elbow guide pulley",
        ),
        CableComponent(
            name="Elbow roller groove (+Y)",
            obj_filename="mhp_arm_00_elbow_roller_v1.obj",
            link="lower_arm",
            pos_in_link=[6.10623e-16, 6.93889e-18, 0.0184],#[6.10623e-16, 6.93889e-18, 0.0259],
            diameter_mm=78.8,
            color=_C_ROLLER,
            role="elbow_roller",
            cable="shared",
            note="Driven elbow roller, OD=85.44 mm (grove dia 78.8 mm)",
        ),
         CableComponent(
            name="Cable end point (leaves the roller and enters lower arm)",
            obj_filename="ball_cable_mount_lower_arm_enter.obj",
            link="lower_arm",
            pos_in_link=[0.0333444, -0.0372498, 0.0183897],
            diameter_mm=5.0, color=_C_LO_ARM, role="ball_marker", cable="lower",
            note="End point where cable enters the lower arm mount Z=18.4 mm (lower groove)",
        ),
    ]

    path = [
        CableComponent(
            name="Cable start point (spool start)",
            obj_filename="ball_cable_spool_upper_arm_start.obj",
            link="upper_arm",
            pos_in_link=[-0.0795, -0.020, 0.0155],  # on spool rim at -Y (anchor clamp, opp. to +Y pulleys)
            diameter_mm=5.0, color=_C_SPOOL, role="ball_marker", cable="lower",
            note="Cable clamp on spool rim — -Y side, angle=270°, r=20mm",
        ),
        CableComponent(
            name="Spool exit",
            obj_filename="ball_cable_spool_upper_arm_exit.obj",
            link="upper_arm",
            pos_in_link=[-0.0718787, 0.0159976, 0.0324999],
            diameter_mm=5.0, color=_C_BALL, role="ball_marker", cable="lower",
        ),
        CableComponent(
            name="Pulley A3",
            obj_filename="ball_cable_pulleys_upper_arm.obj",
            link="upper_arm",
            pos_in_link=[-0.0438212, 0.0387601, 0.0324999],
            diameter_mm=5.0, color=_C_BALL, role="ball_marker", cable="lower",
        ),
        CableComponent(
            name="Pulley A4",
            obj_filename="ball_cable_pulleys_upper_arm.obj",
            link="upper_arm",
            pos_in_link=[-0.0403245, 0.0400001, 0.0324999],
            diameter_mm=5.0, color=_C_BALL, role="ball_marker", cable="lower",
        ),
        CableComponent(
            name="Pulley A5",
            obj_filename="ball_cable_pulleys_upper_arm.obj",
            link="upper_arm",
            pos_in_link=[0.3306, 0.0400001, 0.0324999],
            diameter_mm=5.0, color=_C_BALL, role="ball_marker", cable="lower",
        ),
        CableComponent(
            name="Pulley A6",
            obj_filename="ball_cable_pulleys_upper_arm.obj",
            link="upper_arm",
            pos_in_link=[0.335406, 0.0372251, 0.0324999],
            diameter_mm=5.0, color=_C_BALL, role="ball_marker", cable="lower",
        ),
        CableComponent(
            name="Pulley A7",
            obj_filename="ball_cable_pulleys_upper_arm.obj",
            link="upper_arm",
            pos_in_link=[0.348922, 0.0138153, 0.0324999],
            diameter_mm=5.0, color=_C_BALL, role="ball_marker", cable="lower",
        ),
        CableComponent(
            name="Pulley A8",
            obj_filename="ball_cable_pulleys_upper_arm.obj",
            link="upper_arm",
            pos_in_link=[0.353245, 0.0110614, 0.0324999],
            diameter_mm=5.0, color=_C_BALL, role="ball_marker", cable="lower",
        ),
        CableComponent(
            name="Elbow roller enter",
            obj_filename="ball_cable_elbow_roller_enter.obj",
            link="upper_arm",
            pos_in_link=[0.397114, 0.00722337, 0.0324999],
            diameter_mm=5.0, color=_C_BALL, role="ball_marker", cable="lower",
        ),
        CableComponent(
            name="Cable end point (leaves the roller and enters lower arm)",
            obj_filename="ball_cable_mount_lower_arm_enter.obj",
            link="lower_arm",
            pos_in_link=[0.0333444, -0.0372498, 0.0183897],
            diameter_mm=5.0, color=_C_LO_ARM, role="ball_marker", cable="lower",
            note="Z=18.4 mm (lower groove)",
        ),
        # CableComponent(
        #     name="Lower arm exit",
        #     obj_filename="ball_cable_mount_lower_arm_exit.obj",
        #     link="lower_arm",
        #     pos_in_link=[0.0613398, -0.012071, 0.0184],
        #     diameter_mm=5.0, color=_C_BALL, role="ball_marker", cable="lower",
        #     note="Z=18.4 mm (lower groove)",
        # ),
    ]

    return CableRouteConfig(
        name="Lower Cable — shoulder (+Y)",
        color=_C_LINE,
        physical=physical,
        path=path,
        # Tangent branch signs (+1 = +Y side, -1 = -Y side) for each of the 5 segments:
        #   Spool→GP1, GP1→GP2  : +1  (cable runs along +Y edge of arm)
        #   GP2→GP3              : +1 internal (crosses from +Y toward centreline)
        #   GP3→Roller           : -1  (arrives at roller from below centreline)
        #   Roller→EP            : -1  (leaves roller on -Y side to reach lower arm)
        branch_sign_seq=[+1, +1, +1, -1, -1],
        # Tangent kinds for each segment:
        #   external = cable stays on same side of both pulleys (parallel)
        #   internal = cable crosses between pulleys (figure-8 geometry)
        kind_seq=['external', 'external', 'internal', 'external', 'external'],
        # Elbow roller wraps counter-clockwise (lower cable comes in from above +Y
        # and exits below toward the lower arm mount).
        elbow_roller_arc_dir='ccw',
        n_spool_turns=3,   # 3 full wraps on the spool drum
    )

    

