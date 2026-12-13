"""Composite PyDrake plant: Latest MHP manipulator (sfil_arm_mhp) + Cup-Ball-Rail Brake.

Hardware configuration matching user spec:
  - Shoulder (`jt_upper_base`): directly driven revolute joint (+Z).
  - Elbow (`jt_lower_upper`): driven by AK60 single-cable drive loop with NO spring
    (rigid reflected AK60 rotor inertia welded to `lower_arm`).
  - Antagonistic exoskeleton (`DmExoTwin`): two Damiao motors (DM03, DM04) pulling
    two unilateral cables in series with springs wrapped around the elbow spool.
    When co-contracted by pretension wrap `dtheta` [rad], both springs stretch
    equally (net static torque = 0), setting the bilateral taut window before one
    side goes slack under rail-brake disturbances.
  - End-effector payload: golden cup coupled via a 3D BallConstraint at
    `EE_TIP_IN_LOWER_ARM` to a prismatic Y-rail cart carrying an underdamped
    hanging ball pendulum (`theta_ball`) that traverses a solenoid rubber brake.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from pydrake.all import (
    AddMultibodyPlantSceneGraph,
    DiagramBuilder,
    JointActuatorIndex,
    MultibodyPlant,
    Parser,
    RevoluteJoint,
    SceneGraph,
)

from actuators.dm_exo_twin import DEFAULT_DM_PLANTS, DmExoTwin, DmMotorPlant
from actuators.pydrake_elbow_plant import (
    ELBOW_JOINT,
    SHOULDER_JOINT,
    Ak60ElbowInertia,
    apply_ak60_elbow_rotor,
    load_elbow_per_motor,
    load_overlay,
)
from cup_rail.cup_cart_pendulum import (
    DEFAULT_RAIL_X,
    DEFAULT_RAIL_Z,
    CupCartPendulumConfig,
    add_cup_cart_pendulum,
)
from mhp_cable import FusionV3MHPKinematics

PKG_ROOT = Path(__file__).resolve().parent.parent
PLANT_DIR = PKG_ROOT / "plant"
ASSETS_DIR = PLANT_DIR / "assets"
DEFAULT_URDF = PLANT_DIR / "arm_exo_cables_obj.urdf"
CUP_OBJ_PATH = ASSETS_DIR / "cup.obj"

# Exact lower-arm tip position:
#   - In `arm_exo_cables_obj.urdf` Drake `lower_arm` link frame (v2-aligned, visual
#     `end_effector.obj` has origin xyz=(0,0,0.0259), rpy=(0,0,pi)):
EE_TIP_IN_LOWER_ARM = np.array([+0.304573844, -0.037143095, +0.0259], dtype=float)
#   - In `FusionV3MHPKinematics` v3 `lower_arm` frame (`Rz(+90 deg) * p_drake`):
EE_TIP_IN_KIN_LOWER_ARM = np.array([+0.037143095, +0.304573844, +0.0259], dtype=float)


def _urdf_xml_filtered(urdf_path: Path, assets_dir: Path, keep_visuals: bool) -> str:
    """Prepare URDF XML: drop collision hulls; optionally keep existing visual meshes."""
    root = ET.parse(urdf_path).getroot()

    def _exists(filename: str | None) -> bool:
        if not filename:
            return False
        rel = filename.replace("package://assets/", "")
        return (assets_dir / rel).is_file()

    for link in root.findall("link"):
        for col in list(link.findall("collision")):
            link.remove(col)
        for vis in list(link.findall("visual")):
            if not keep_visuals:
                link.remove(vis)
                continue
            geom = vis.find("geometry")
            mesh = geom.find("mesh") if geom is not None else None
            if mesh is not None and not _exists(mesh.attrib.get("filename")):
                link.remove(vis)
    return ET.tostring(root, encoding="unicode")


def fk_tip_xy(q1_rad: float, q2_rad: float) -> np.ndarray:
    """World XY [m] of MHP lower-arm tip (matches Drake CalcPointsPositions to 1e-16 m)."""
    p = FusionV3MHPKinematics(float(q1_rad), float(q2_rad)).to_world(
        EE_TIP_IN_KIN_LOWER_ARM, "lower_arm"
    )
    return np.array([float(p[0]), float(p[1])], dtype=float)


def jacobian_tip_xy(q1_rad: float, q2_rad: float, eps: float = 1e-6) -> np.ndarray:
    """2x2 Jacobian d(x, y)/d(q1, q2) at `(q1_rad, q2_rad)`."""
    p0 = fk_tip_xy(q1_rad, q2_rad)
    p1 = fk_tip_xy(q1_rad + eps, q2_rad)
    p2 = fk_tip_xy(q1_rad, q2_rad + eps)
    return np.column_stack([(p1 - p0) / eps, (p2 - p0) / eps])


def ik_q_for_tip_xy(
    target_xy: np.ndarray | tuple[float, float],
    q_seed: np.ndarray | tuple[float, float] = (-0.15, 1.35),
    *,
    q1_limits: tuple[float, float] = (-1.45, 1.45),
    q2_limits: tuple[float, float] = (0.15, 2.40),
    n_iter: int = 35,
) -> tuple[np.ndarray, bool]:
    """Damped Gauss-Newton 2R IK onto world XY target in the flexed elbow branch."""
    q = np.array([float(q_seed[0]), float(q_seed[1])], dtype=float)
    target = np.array([float(target_xy[0]), float(target_xy[1])], dtype=float)
    lo = np.array(q1_limits[0:1] + q2_limits[0:1], dtype=float)
    hi = np.array(q1_limits[1:2] + q2_limits[1:2], dtype=float)
    damp = 1e-4
    for _ in range(n_iter):
        p = fk_tip_xy(q[0], q[1])
        err = target - p
        if float(np.linalg.norm(err)) < 1e-9:
            return q, True
        J = jacobian_tip_xy(q[0], q[1])
        step = np.linalg.solve(J.T @ J + damp * np.eye(2), J.T @ err)
        q = np.clip(q + step, lo, hi)
    err_norm = float(np.linalg.norm(target - fk_tip_xy(q[0], q[1])))
    return q, (err_norm < 1e-4)


@dataclass
class MhpCupCompositePlant:
    """Handles for the coupled MHP + Cup-Ball-Rail MultibodyPlant."""

    plant: MultibodyPlant
    scene_graph: SceneGraph | None
    arm_model: object
    payload: dict
    overlay: Ak60ElbowInertia
    elbow_per_motor: float
    q1_idx: int
    q2_idx: int
    y_idx: int
    theta_idx: int
    v1_idx: int
    v2_idx: int
    vy_idx: int
    vtheta_idx: int
    act_q1_idx: int
    act_q2_idx: int
    time_step: float
    urdf_path: Path


def build_mhp_cup_plant(
    *,
    time_step: float = 0.001,
    payload_cfg: CupCartPendulumConfig | None = None,
    with_scene_graph: bool = False,
    builder: DiagramBuilder | None = None,
    arm_joint_damping: tuple[float, float] = (0.06, 0.05),
) -> tuple[MhpCupCompositePlant, DiagramBuilder]:
    """Build finalized PyDrake MultibodyPlant coupling latest MHP arm to cup-rail."""
    if builder is None:
        builder = DiagramBuilder()

    if payload_cfg is None:
        payload_cfg = CupCartPendulumConfig(
            rail_x=DEFAULT_RAIL_X,
            rail_z=DEFAULT_RAIL_Z,
            cup_mesh_path=str(CUP_OBJ_PATH) if with_scene_graph else None,
        )
    elif with_scene_graph and payload_cfg.cup_mesh_path is None:
        payload_cfg = replace(payload_cfg, cup_mesh_path=str(CUP_OBJ_PATH))

    if with_scene_graph:
        plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=time_step)
    else:
        plant = builder.AddSystem(MultibodyPlant(time_step=time_step))
        scene_graph = None

    parser = Parser(plant)
    parser.package_map().Add("assets", str(ASSETS_DIR))
    xml_str = _urdf_xml_filtered(DEFAULT_URDF, ASSETS_DIR, keep_visuals=with_scene_graph)
    arm_model = parser.AddModelsFromString(xml_str, "urdf")[0]

    # Weld MHP shoulder base at world origin (exact match to sfil_arm_mhp & cable viz)
    plant.WeldFrames(
        plant.world_frame(),
        plant.GetFrameByName("base_link_aka_shoulder_transmission", arm_model),
    )

    # Rigid AK60 elbow drive (NO spring in the AK60 elbow): weld reflected rotor inertia
    overlay = load_overlay(PLANT_DIR / "plant_inertia_ak60_elbow.json")
    r_trans = load_elbow_per_motor(PLANT_DIR / "elbow_transmission.json", default=1.0)
    apply_ak60_elbow_rotor(plant, arm_model, overlay, elbow_per_motor=r_trans)

    # Downward gravity (-Z) excites the hanging pendulum ball at 2.56 Hz while
    # putting zero gravity bias on horizontal planar arm joints (+Z) & Y-rail cart (+Y).
    plant.mutable_gravity_field().set_gravity_vector([0.0, 0.0, -9.81])

    j_sh = plant.GetJointByName(SHOULDER_JOINT, arm_model)
    j_el = plant.GetJointByName(ELBOW_JOINT, arm_model)
    assert isinstance(j_sh, RevoluteJoint) and isinstance(j_el, RevoluteJoint)
    j_sh.set_default_damping(float(arm_joint_damping[0]))
    j_el.set_default_damping(float(arm_joint_damping[1]))

    plant.AddJointActuator(f"act_{SHOULDER_JOINT}", j_sh)
    plant.AddJointActuator(f"act_{ELBOW_JOINT}", j_el)

    # Add Y-rail, cart, golden cup, and underdamped hanging ball pendulum
    payload = add_cup_cart_pendulum(
        plant,
        payload_cfg,
        actuate_pendulum=False,
        register_visuals=with_scene_graph,
    )

    # 3D BallConstraint coupling MHP lower-arm tip to the Y-rail cart origin
    lower_arm = plant.GetBodyByName("lower_arm", arm_model)
    p_LP = EE_TIP_IN_LOWER_ARM.reshape(3, 1)
    plant.AddBallConstraint(lower_arm, p_LP, payload["cart_body"], np.zeros((3, 1)))

    plant.Finalize()

    act_by_name = {
        plant.get_joint_actuator(JointActuatorIndex(i)).joint().name(): i
        for i in range(plant.num_actuators())
    }
    jt_cart = plant.GetJointByName(payload["cart_joint_name"])
    jt_pend = plant.GetJointByName(payload["joint_name"])

    cp = MhpCupCompositePlant(
        plant=plant,
        scene_graph=scene_graph,
        arm_model=arm_model,
        payload=payload,
        overlay=overlay,
        elbow_per_motor=r_trans,
        q1_idx=int(j_sh.position_start()),
        q2_idx=int(j_el.position_start()),
        y_idx=int(jt_cart.position_start()),
        theta_idx=int(jt_pend.position_start()),
        v1_idx=int(j_sh.velocity_start()),
        v2_idx=int(j_el.velocity_start()),
        vy_idx=int(jt_cart.velocity_start()),
        vtheta_idx=int(jt_pend.velocity_start()),
        act_q1_idx=int(act_by_name[SHOULDER_JOINT]),
        act_q2_idx=int(act_by_name[ELBOW_JOINT]),
        time_step=float(time_step),
        urdf_path=DEFAULT_URDF,
    )
    return cp, builder


def set_mhp_rail_state(
    cp: MhpCupCompositePlant,
    plant_context,
    *,
    y_cart: float,
    theta_ball: float = 0.0,
    q_seed: tuple[float, float] = (-0.15, 1.35),
) -> np.ndarray:
    """Solve exact 2R IK for `(rail_x, y_cart)` and initialize consistent closed-chain state."""
    cfg: CupCartPendulumConfig = cp.payload["config"]
    y_clamped = float(np.clip(y_cart, cfg.y_min, cfg.y_max))
    q_ik, ok = ik_q_for_tip_xy((cfg.rail_x, y_clamped), q_seed=q_seed)
    if not ok:
        raise RuntimeError(
            f"IK failed for MHP rail pose (x={cfg.rail_x:.3f}, y={y_clamped:.3f})"
        )
    q = cp.plant.GetPositions(plant_context).copy()
    v = np.zeros(cp.plant.num_velocities(), dtype=float)
    q[cp.q1_idx] = float(q_ik[0])
    q[cp.q2_idx] = float(q_ik[1])
    q[cp.y_idx] = y_clamped
    q[cp.theta_idx] = float(theta_ball)
    cp.plant.SetPositions(plant_context, q)
    cp.plant.SetVelocities(plant_context, v)
    return q_ik


def make_dm_exo_twin(
    dtheta_rad: float,
    *,
    ks_nm_per_rad: float = 18.0,
    bs_cable_nm_s_per_rad: float = 1.6,
    dm_kp: float = 55.0,
    dm_kd: float = 3.8,
    backoff_deg: float = 0.45,
    use_friction: bool = True,
) -> DmExoTwin:
    """Create antagonistic Damiao DM03/DM04 spool + unilateral series-spring twin.

    Both motors wrap antagonistically by `dtheta_rad` around the desired elbow angle
    (`follow_mode='cocontract'`). Each cable transmits tension ONLY when taut
    (`T = max(0, ks * stretch + bs_cable * stretch_dot)` when `stretch > 0`, else 0).
    """
    p03 = replace(
        DEFAULT_DM_PLANTS[0x03],
        ks=float(ks_nm_per_rad),
        bs_cable=float(bs_cable_nm_s_per_rad),
        tau_c=0.18,
        tau_s=0.24,
    )
    p04 = replace(
        DEFAULT_DM_PLANTS[0x04],
        ks=float(ks_nm_per_rad),
        bs_cable=float(bs_cable_nm_s_per_rad),
        tau_c=0.18,
        tau_s=0.24,
    )
    return DmExoTwin(
        plants={0x03: p03, 0x04: p04},
        dm_kp=float(dm_kp),
        dm_kd=float(dm_kd),
        backoff_deg=float(backoff_deg),
        backoff_ramp_s=0.05,
        tau_hold_nm=0.04,
        use_friction=bool(use_friction),
        use_asymmetric_friction=True,
        unilateral=True,
        cc_rad=max(float(dtheta_rad), 0.0),
        follow_mode="cocontract",
        substeps=4,
    )
