"""Closed-loop PyDrake MultibodyPlant from SolidCraft open-tree URDF.

Architecture matching `/Volumes/Data/CAD/manip-rail/arm_rail_cup_open_tree.solidcraft`:
  - Open spanning tree loaded from `plant/mhp_ball_cup_rail_obj.urdf`:
      base_link_aka_shoulder_transmission (welded to World)
        ├── jt_upper_base (revolute +Z) -> upper_arm
        │     └── jt_lower_upper (revolute +Z) -> lower_arm (includes blue wrist stator + aligned white elbow spool)
        └── slider_jt (prismatic +Y along 2020 V-slot rail) -> cup_gantry (includes white cup, post & gold wrist rotor)
  - Hanging 1-DOF ball pendulum (`cup_ball_pendulum`, axis +X -> swings in YZ along rail)
    mounted inside the real CAD cup centered at `[0.661420, -0.037126, 0.142180] m`.
  - Loop closed at the MHP Passive Wrist bearing center `[0.507390, -0.037126, 0.164900] m`
    via PyDrake `AddBallConstraint(lower_arm, p_L_wrist, cup_gantry, p_G_wrist)` (zero 3D
    overconstraint!).
  - Rigid AK60 elbow inertia overlay welded to `lower_arm` (no AK60 SEA spring).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from pydrake.all import (
    AddMultibodyPlantSceneGraph,
    Cylinder,
    DiagramBuilder,
    FixedOffsetFrame,
    JointActuatorIndex,
    MultibodyPlant,
    Parser,
    PrismaticJoint,
    RevoluteJoint,
    Rgba,
    RigidTransform,
    RotationalInertia,
    SceneGraph,
    SpatialInertia,
    Sphere,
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
from mhp_cable.cad_kinematics import (
    cad_aligned_kinematics,
    compute_passive_wrist_yaw_deg,
)

PKG_ROOT = Path(__file__).resolve().parent.parent
PLANT_DIR = PKG_ROOT / "plant"
ASSETS_DIR = PLANT_DIR / "assets"
DEFAULT_URDF = PLANT_DIR / "mhp_ball_cup_rail_obj.urdf"

SLIDER_JOINT = "slider_jt"
PENDULUM_JOINT = "cup_ball_pendulum"

# Exact CAD world coordinates [m] at home pose (q1_urdf = 0, q2_urdf = 0, y_slider = 0)
WRIST_PIVOT_WORLD_0 = np.array([0.507390, -0.037126, 0.164900], dtype=float)
CUP_RIM_PIVOT_WORLD_0 = np.array([0.661420, -0.037126, 0.142180], dtype=float)

# Shoulder -> Elbow -> Wrist 2R linkage constants matching `mhp_ball_cup_rail_obj.urdf`
# (`jt_upper_base` and `jt_lower_upper` origins at home pose q1=0, q2=0).
_URDF_J1_XYZ = np.array([0.045, 0.0, 0.1014], dtype=float)
_URDF_J1_YAW0 = -2.596418007060464
_URDF_J2_XYZ = np.array([-0.04706474817221761, 0.400001813095248, 0.0585], dtype=float)
_URDF_J2_YAW0 = 2.0482803588688756


def _rot2d(th: float) -> np.ndarray:
    c, s = float(np.cos(th)), float(np.sin(th))
    return np.array([[c, -s], [s, c]], dtype=float)


# Exact `lower_arm`-frame wrist pivot XY at home (q1=0, q2=0):
_R_WU0_2D = _rot2d(_URDF_J1_YAW0)
_ELBOW_WORLD_XY_0 = _URDF_J1_XYZ[:2] + _R_WU0_2D @ _URDF_J2_XYZ[:2]
_R_WL0_2D = _R_WU0_2D @ _rot2d(_URDF_J2_YAW0)
_P_L_WRIST_XY = _R_WL0_2D.T @ (WRIST_PIVOT_WORLD_0[:2] - _ELBOW_WORLD_XY_0)
_L1 = float(np.linalg.norm(_URDF_J2_XYZ[:2]))
_L2 = float(np.linalg.norm(_P_L_WRIST_XY))


def _urdf_xml_filtered(urdf_path: Path, assets_dir: Path, keep_visuals: bool) -> str:
    root = ET.parse(urdf_path).getroot()
    for link in root.findall("link"):
        for col in list(link.findall("collision")):
            link.remove(col)
        for vis in list(link.findall("visual")):
            if not keep_visuals:
                link.remove(vis)
                continue
            geom = vis.find("geometry")
            mesh = geom.find("mesh") if geom is not None else None
            if mesh is not None:
                rel = (mesh.attrib.get("filename") or "").replace("package://assets/", "")
                if not (assets_dir / rel).is_file():
                    link.remove(vis)
    return ET.tostring(root, encoding="unicode")


def compute_arm_wrist_world(q1_urdf: float, q2_urdf: float) -> np.ndarray:
    """World XY [m] of the MHP `wrist_stator_housing` pivot bore at `(q1_urdf, q2_urdf)`."""
    R_U = _rot2d(_URDF_J1_YAW0 + float(q1_urdf))
    R_L = R_U @ _rot2d(_URDF_J2_YAW0 + float(q2_urdf))
    p_elbow = _URDF_J1_XYZ[:2] + R_U @ _URDF_J2_XYZ[:2]
    return p_elbow + R_L @ _P_L_WRIST_XY


def _jacobian_wrist_xy(q1_urdf: float, q2_urdf: float, eps: float = 1e-6) -> np.ndarray:
    p0 = compute_arm_wrist_world(q1_urdf, q2_urdf)
    p1 = compute_arm_wrist_world(q1_urdf + eps, q2_urdf)
    p2 = compute_arm_wrist_world(q1_urdf, q2_urdf + eps)
    return np.column_stack([(p1 - p0) / eps, (p2 - p0) / eps])


def ik_arm_for_slider_y(
    y_slider: float,
    q_seed: tuple[float, float] = (0.0, 0.0),
    *,
    n_iter: int = 40,
) -> tuple[np.ndarray, bool]:
    """Solve `(q1_urdf, q2_urdf)` so the MHP wrist bore meets `cup_gantry` at `y_slider` [m]."""
    target_xy = np.array([WRIST_PIVOT_WORLD_0[0], WRIST_PIVOT_WORLD_0[1] + float(y_slider)], dtype=float)
    q = np.array([float(q_seed[0]), float(q_seed[1])], dtype=float)
    lo = np.array([-1.60, -1.60], dtype=float)
    hi = np.array([1.60, 1.60], dtype=float)
    damp = 1e-6
    for _ in range(n_iter):
        err = target_xy - compute_arm_wrist_world(q[0], q[1])
        if float(np.linalg.norm(err)) < 1e-11:
            return q, True
        J = _jacobian_wrist_xy(q[0], q[1])
        dq = np.linalg.solve(J.T @ J + damp * np.eye(2), J.T @ err)
        q = np.clip(q + dq, lo, hi)
    err_norm = float(np.linalg.norm(target_xy - compute_arm_wrist_world(q[0], q[1])))
    return q, (err_norm < 1e-5)


@dataclass
class MhpBallCupCompositePlant:
    plant: MultibodyPlant
    scene_graph: SceneGraph | None
    arm_model: object
    overlay: Ak60ElbowInertia
    elbow_per_motor: float
    p_L_wrist: np.ndarray
    p_G_wrist: np.ndarray
    pendulum_length: float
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


def build_mhp_ball_cup_plant(
    *,
    time_step: float = 0.001,
    with_scene_graph: bool = False,
    builder: DiagramBuilder | None = None,
    arm_joint_damping: tuple[float, float] = (0.06, 0.05),
    slider_damping: float = 0.65,
    pendulum_length: float = 0.045,
    pendulum_mass: float = 0.025,
    pendulum_damping: float = 8e-6,
    bob_radius: float = 0.010,
) -> tuple[MhpBallCupCompositePlant, DiagramBuilder]:
    """Build closed-loop PyDrake MultibodyPlant from SolidCraft open-tree URDF."""
    if builder is None:
        builder = DiagramBuilder()

    # Probe exact home link frames first (visuals stripped, instant) to anchor ball & cup mounts
    probe = MultibodyPlant(time_step=time_step)
    xml_nv = _urdf_xml_filtered(DEFAULT_URDF, ASSETS_DIR, keep_visuals=False)
    pm = Parser(probe).AddModelsFromString(xml_nv, "urdf")[0]
    probe.WeldFrames(probe.world_frame(), probe.GetFrameByName("base_link_aka_shoulder_transmission", pm))
    probe.Finalize()
    pctx = probe.CreateDefaultContext()
    X_WL0 = probe.EvalBodyPoseInWorld(pctx, probe.GetBodyByName("lower_arm", pm))
    X_WG0 = probe.EvalBodyPoseInWorld(pctx, probe.GetBodyByName("cup_gantry", pm))

    p_L_wrist = (X_WL0.inverse() @ RigidTransform(WRIST_PIVOT_WORLD_0)).translation().copy()
    p_G_wrist = (X_WG0.inverse() @ RigidTransform(WRIST_PIVOT_WORLD_0)).translation().copy()
    X_GCup = X_WG0.inverse() @ RigidTransform(CUP_RIM_PIVOT_WORLD_0)

    # Now build real plant
    if with_scene_graph:
        plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=time_step)
    else:
        plant = builder.AddSystem(MultibodyPlant(time_step=time_step))
        scene_graph = None

    parser = Parser(plant)
    parser.package_map().Add("assets", str(ASSETS_DIR))
    xml_str = _urdf_xml_filtered(DEFAULT_URDF, ASSETS_DIR, keep_visuals=with_scene_graph)
    arm_model = parser.AddModelsFromString(xml_str, "urdf")[0]

    plant.WeldFrames(
        plant.world_frame(),
        plant.GetFrameByName("base_link_aka_shoulder_transmission", arm_model),
    )

    overlay = load_overlay(PLANT_DIR / "plant_inertia_ak60_elbow.json")
    r_trans = load_elbow_per_motor(PLANT_DIR / "elbow_transmission.json", default=1.0)
    apply_ak60_elbow_rotor(plant, arm_model, overlay, elbow_per_motor=r_trans)

    plant.mutable_gravity_field().set_gravity_vector([0.0, 0.0, -9.81])

    j_sh = plant.GetJointByName(SHOULDER_JOINT, arm_model)
    j_el = plant.GetJointByName(ELBOW_JOINT, arm_model)
    j_sl = plant.GetJointByName(SLIDER_JOINT, arm_model)
    assert isinstance(j_sh, RevoluteJoint) and isinstance(j_el, RevoluteJoint)
    assert isinstance(j_sl, PrismaticJoint)
    j_sh.set_default_damping(float(arm_joint_damping[0]))
    j_el.set_default_damping(float(arm_joint_damping[1]))
    j_sl.set_default_damping(float(slider_damping))

    plant.AddJointActuator(f"act_{SHOULDER_JOINT}", j_sh)
    plant.AddJointActuator(f"act_{ELBOW_JOINT}", j_el)

    # Dynamic hanging ball pendulum inside the real white CAD cup (`cup_gantry`)
    gantry_body = plant.GetBodyByName("cup_gantry", arm_model)
    cup_mount = plant.AddFrame(
        FixedOffsetFrame("cup_pendulum_mount", gantry_body, X_GCup)
    )
    I_sphere = max(0.4 * float(pendulum_mass) * float(bob_radius) ** 2, 1e-6)
    M_ball = SpatialInertia.MakeFromCentralInertia(
        float(pendulum_mass),
        np.array([0.0, 0.0, -float(pendulum_length)]),
        RotationalInertia(I_sphere, I_sphere, I_sphere),
    )
    ball_body = plant.AddRigidBody("cup_ball_bob", arm_model, M_ball)
    j_pend = plant.AddJoint(
        RevoluteJoint(
            name=PENDULUM_JOINT,
            frame_on_parent=cup_mount,
            frame_on_child=ball_body.body_frame(),
            axis=[1.0, 0.0, 0.0],  # swings in world YZ plane (inline with +Y rail)
            damping=float(pendulum_damping),
        )
    )
    if with_scene_graph:
        plant.RegisterVisualGeometry(
            ball_body,
            RigidTransform([0.0, 0.0, -float(pendulum_length)]),
            Sphere(float(bob_radius)),
            "cup_ball_bob_sphere",
            np.array([0.90, 0.16, 0.14, 1.0]),
        )
        plant.RegisterVisualGeometry(
            ball_body,
            RigidTransform([0.0, 0.0, -0.5 * float(pendulum_length)]),
            Cylinder(0.0020, float(pendulum_length)),
            "cup_ball_pendulum_rod",
            np.array([0.16, 0.18, 0.22, 1.0]),
        )
        plant.RegisterVisualGeometry(
            gantry_body,
            X_GCup,
            Cylinder(0.0055, 0.008),
            "cup_pendulum_pivot_cap",
            np.array([0.85, 0.65, 0.12, 1.0]),
        )

    # Close loop at the passive wrist center [0.507390, -0.037126, 0.164900]
    lower_arm = plant.GetBodyByName("lower_arm", arm_model)
    plant.AddBallConstraint(lower_arm, p_L_wrist.reshape(3, 1), gantry_body, p_G_wrist.reshape(3, 1))

    plant.Finalize()

    act_by_name = {
        plant.get_joint_actuator(JointActuatorIndex(i)).joint().name(): i
        for i in range(plant.num_actuators())
    }

    cp = MhpBallCupCompositePlant(
        plant=plant,
        scene_graph=scene_graph,
        arm_model=arm_model,
        overlay=overlay,
        elbow_per_motor=r_trans,
        p_L_wrist=p_L_wrist,
        p_G_wrist=p_G_wrist,
        pendulum_length=float(pendulum_length),
        q1_idx=int(j_sh.position_start()),
        q2_idx=int(j_el.position_start()),
        y_idx=int(j_sl.position_start()),
        theta_idx=int(j_pend.position_start()),
        v1_idx=int(j_sh.velocity_start()),
        v2_idx=int(j_el.velocity_start()),
        vy_idx=int(j_sl.velocity_start()),
        vtheta_idx=int(j_pend.velocity_start()),
        act_q1_idx=int(act_by_name[SHOULDER_JOINT]),
        act_q2_idx=int(act_by_name[ELBOW_JOINT]),
        time_step=float(time_step),
        urdf_path=DEFAULT_URDF,
    )
    return cp, builder


def set_closed_loop_state(
    cp: MhpBallCupCompositePlant,
    plant_context,
    *,
    y_slider: float,
    theta_ball: float = 0.0,
    q1_dot: float = 0.0,
    q2_dot: float = 0.0,
    vy_slider: float = 0.0,
    theta_dot: float = 0.0,
    q_seed: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Solve closed-loop IK for `y_slider` and set state in `plant_context`."""
    q_arm, ok = ik_arm_for_slider_y(y_slider, q_seed=q_seed)
    if not ok:
        raise RuntimeError(f"Closed-loop wrist IK failed at y_slider={y_slider:.4f} m")
    q = cp.plant.GetPositions(plant_context).copy()
    v = np.zeros(cp.plant.num_velocities(), dtype=float)
    q[cp.q1_idx] = float(q_arm[0])
    q[cp.q2_idx] = float(q_arm[1])
    q[cp.y_idx] = float(y_slider)
    q[cp.theta_idx] = float(theta_ball)
    v[cp.v1_idx] = float(q1_dot)
    v[cp.v2_idx] = float(q2_dot)
    v[cp.vy_idx] = float(vy_slider)
    v[cp.vtheta_idx] = float(theta_dot)
    cp.plant.SetPositions(plant_context, q)
    cp.plant.SetVelocities(plant_context, v)
    return q_arm


def make_dm_exo_twin(
    dtheta_rad: float = 0.0,
    *,
    ks_nm_per_rad: float = 18.0,
    dm_kp: float = 48.0,
    dm_kd: float = 1.2,
    backoff_deg: float = 0.45,
    use_friction: bool = True,
) -> DmExoTwin:
    """Create hardware-calibrated Damiao DM03 + DM04 antagonistic spool twin.

    Uses real steel coil springs only (``T = ks * max(stretch, 0)``), paired
    with measured in-rig Karnopp spool friction and onboard Damiao CAN MIT
    ``(dm_kp, dm_kd)`` clamped to ±7.0 N·m.
    """
    p03 = replace(
        DEFAULT_DM_PLANTS[0x03],
        ks=float(ks_nm_per_rad),
        tau_c=0.28,
        tau_s=0.35,
    )
    p04 = replace(
        DEFAULT_DM_PLANTS[0x04],
        ks=float(ks_nm_per_rad),
        tau_c=0.20,
        tau_s=0.24,
    )
    return DmExoTwin(
        plants={0x03: p03, 0x04: p04},
        dm_kp=float(dm_kp),
        dm_kd=float(dm_kd),
        tau_mit_max=7.0,
        backoff_deg=float(backoff_deg),
        backoff_ramp_s=0.05,
        tau_hold_nm=0.06,
        use_friction=bool(use_friction),
        use_asymmetric_friction=True,
        unilateral=True,
        cc_rad=max(float(dtheta_rad), 0.0),
        follow_mode="cocontract",
        substeps=4,
    )
