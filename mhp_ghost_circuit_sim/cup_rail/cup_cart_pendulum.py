"""Cart-pendulum on a world-Y rail under the cup, coupled to the CSAM EE.

Geometry
--------
The kinematic rail frame is welded in world at the EE (rail_x, 0, rail_z)
so the prismatic Y joint stays at the cup coupling.  Visuals only: a
carriage plate and T-slot extrusion sit under the cup (offset -Z by the
cup depth), matching the hardware photo.  A 1-DOF pendulum hangs from the
cart along world -Z into the cup.  theta_ball = 0 is hanging straight down;
the joint axis is world +X so the bob swings in the YZ plane.

The cup mesh stays on the tendon EE.  A ball constraint (added in
composite_plant) keeps the EE origin coincident with the cart origin, so
the arm can only drive the payload along the rail: EE x stays at rail_x,
only y changes.

This is the Schmidt WP1 two-rail task reduced to one translational cart
DOF, matching sim-framework coordinates g = (q1, q2, y, theta_ball).
"""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path
import numpy as np
from pydrake.geometry import Box, Cylinder, Mesh, Sphere
from pydrake.math import RigidTransform, RotationMatrix
from pydrake.multibody.plant import MultibodyPlant
from pydrake.multibody.tree import (
    FixedOffsetFrame,
    PrismaticJoint,
    RevoluteJoint,
    SpatialInertia,
)


# Cup mesh: radius 51.5 mm, depth 51.5 mm along -Z of the EE/cup visual.
CUP_DEPTH_M = 0.0515

# Latest sfil_arm_mhp URDF (`arm_exo_cables_obj.urdf`) end-effector mesh sits at
# world z = 0.1649 m. At rail_x = 0.580 m and y in [0.15, 0.39] m (mid y = 0.270 m):
#   q1 sweeps smoothly in [-20 deg, +6 deg], q2 sweeps in [89 deg, 64 deg],
#   giving strong elbow-to-rail leverage |dq2/dy| ~ 2.41 rad/m.
DEFAULT_RAIL_X = 0.580
DEFAULT_RAIL_Z = 0.1649


@dataclass
class CupCartPendulumConfig:
    """Physical parameters for the rail-mounted cart-pendulum."""

    cart_mass: float = 0.04
    cart_lx: float = 0.022
    cart_ly: float = 0.022
    cart_lz: float = 0.006
    cart_damping: float = 0.8

    pendulum_mass: float = 0.025
    pendulum_length: float = 0.038  # pivot to bob centre; stays inside cup
    bob_radius: float = 0.0075
    rod_radius: float = 0.0018
    pendulum_damping: float = 8e-6  # underdamped; 5e-4 was overdamped

    # Kinematic rail frame in world: cart origin = (rail_x, y, rail_z).
    rail_x: float = DEFAULT_RAIL_X
    rail_z: float = DEFAULT_RAIL_Z
    rail_length: float = 0.30
    y_min: float = 0.15
    y_max: float = 0.39
    cup_mesh_path: str | None = None
    # Viz-only hardware under the cup (does not move the prismatic frame).
    rail_vis_wx: float = 0.040   # extrusion width (world X)
    rail_vis_hz: float = 0.020   # extrusion height (world Z)
    plate_lx: float = 0.12
    plate_ly: float = 0.08
    plate_lz: float = 0.006

    # Revolute axis in the cart / world-aligned rail frame (swing in YZ).
    axis_B: tuple = (1.0, 0.0, 0.0)

    name_prefix: str = "cup"

    def __post_init__(self) -> None:
        max_len = CUP_DEPTH_M - self.bob_radius - 0.002
        if self.pendulum_length > max_len:
            raise ValueError(
                f"pendulum_length={self.pendulum_length:.4f} m would put the "
                f"bob outside the cup (max {max_len:.4f} m)."
            )
        if self.y_min >= self.y_max:
            raise ValueError("y_min must be < y_max")


def bump_zone_interval(
    y_center: float,
    width: float,
    y_min: float,
    y_max: float,
) -> tuple[float, float]:
    """Clipped rail interval Z = [y_a, y_b] for the perturbation region.

    ``width`` is the length along world Y; ``y_center`` is the midpoint.
    The interval is clipped to ``[y_min, y_max]``.
    """
    w = max(float(width), 1e-4)
    yc = float(y_center)
    ya = yc - 0.5 * w
    yb = yc + 0.5 * w
    lo, hi = float(y_min), float(y_max)
    ya = min(max(ya, lo), hi)
    yb = min(max(yb, lo), hi)
    if yb < ya:
        ya, yb = yb, ya
    if (yb - ya) < 1e-4:
        mid = min(max(yc, lo), hi)
        half = 0.5 * min(w, hi - lo, 0.01)
        ya = max(lo, mid - half)
        yb = min(hi, mid + half)
    return float(ya), float(yb)


def cart_in_bump_zone(y: float, y_a: float, y_b: float) -> bool:
    """True when cart y lies in the marked bump interval (inclusive)."""
    return float(y_a) <= float(y) <= float(y_b)


def solenoid_brake_force(
    y: float,
    ydot: float,
    y_a: float,
    y_b: float,
    *,
    normal_N: float,
    mu: float = 0.85,
    viscous: float = 3.0,
    v_smear: float = 0.02,
) -> float:
    """Rail-tangent force [N] from a solenoid rubber brake (proposal w on y).

    Zero outside Z.  Inside Z the solenoid presses a rubber pad onto the
    rail: Coulomb friction plus a small viscous term, both opposing ydot.
    This is a drag on the cart, not a geometric bump and not a torque on
    the pendulum.
    """
    if not cart_in_bump_zone(y, y_a, y_b):
        return 0.0
    N = max(float(normal_N), 0.0)
    vs = max(float(v_smear), 1e-4)
    coulomb = -float(mu) * N * np.tanh(float(ydot) / vs)
    visc = -float(viscous) * float(ydot)
    return float(coulomb + visc)


def add_cup_cart_pendulum(
    plant: MultibodyPlant,
    cfg: CupCartPendulumConfig | None = None,
    *,
    actuate_pendulum: bool = True,
    register_visuals: bool = True,
) -> dict:
    """Add a Y-rail, translating cart, and hanging pendulum.

    Must be called **before** ``plant.Finalize()``.  Does not weld the cart
    to the EE; the EE-cart ball constraint is added in composite_plant.

    Returns a dict of names / indices used by the viz and controllers.
    """
    cfg = cfg or CupCartPendulumConfig()
    prefix = cfg.name_prefix
    instance = plant.AddModelInstance(f"{prefix}_cart_pendulum")

    # --- kinematic rail frame (welded at EE; visuals offset to cup bottom)
    M_rail = SpatialInertia.SolidBoxWithMass(0.3, 0.02, cfg.rail_length, 0.02)
    rail = plant.AddRigidBody(f"{prefix}_rail", instance, M_rail)
    X_WRail = RigidTransform([cfg.rail_x, 0.0, cfg.rail_z])
    plant.WeldFrames(plant.world_frame(), rail.body_frame(), X_WRail)

    # Cup rim is at the rail/EE frame; bowl extends CUP_DEPTH along -Z.
    # Plate sits under the bowl; extrusion sits under the plate.
    z_plate = -(CUP_DEPTH_M + 0.5 * cfg.plate_lz)
    z_rail_vis = -(CUP_DEPTH_M + cfg.plate_lz + 0.5 * cfg.rail_vis_hz)

    y_mid = 0.5 * (float(cfg.y_min) + float(cfg.y_max))
    if register_visuals:
        alum = np.array([0.72, 0.74, 0.76, 1.0])
        slot = np.array([0.38, 0.40, 0.42, 1.0])
        plant.RegisterVisualGeometry(
            rail,
            RigidTransform([0.0, y_mid, z_rail_vis]),
            Box(cfg.rail_vis_wx, cfg.rail_length, cfg.rail_vis_hz),
            f"{prefix}_rail_visual",
            alum,
        )
        plant.RegisterVisualGeometry(
            rail,
            RigidTransform([0.0, y_mid, z_rail_vis + 0.25 * cfg.rail_vis_hz]),
            Box(0.010, cfg.rail_length, 0.006),
            f"{prefix}_rail_slot_visual",
            slot,
        )

    # --- cart (prismatic along world +Y; same frame as before) ----------
    M_cart = SpatialInertia.SolidBoxWithMass(
        cfg.cart_mass, cfg.cart_lx, cfg.cart_ly, cfg.cart_lz,
    )
    cart = plant.AddRigidBody(f"{prefix}_cart", instance, M_cart)
    cart_joint = plant.AddJoint(
        PrismaticJoint(
            name=f"{prefix}_cart_y",
            frame_on_parent=rail.body_frame(),
            frame_on_child=cart.body_frame(),
            axis=[0.0, 1.0, 0.0],
            damping=cfg.cart_damping,
            pos_lower_limit=cfg.y_min,
            pos_upper_limit=cfg.y_max,
        )
    )
    cart_joint.set_default_translation(y_mid)

    if register_visuals:
        plate_color = np.array([0.08, 0.08, 0.09, 1.0])
        plant.RegisterVisualGeometry(
            cart,
            RigidTransform([0.0, 0.0, z_plate]),
            Box(cfg.plate_lx, cfg.plate_ly, cfg.plate_lz),
            f"{prefix}_cart_plate_visual",
            plate_color,
        )
        if cfg.cup_mesh_path and Path(cfg.cup_mesh_path).is_file():
            # Translucent golden cup so both the 3D cup bowl and inner ball are visible.
            cup_rgba = np.array([0.98, 0.71, 0.02, 0.52])
            plant.RegisterVisualGeometry(
                cart,
                RigidTransform(),
                Mesh(str(cfg.cup_mesh_path), 1.0),
                f"{prefix}_golden_bowl_visual",
                cup_rgba,
            )

    # --- pendulum: COM at the bob, pivot offset +L along body +Z ---------
    M_bob = SpatialInertia.SolidSphereWithMass(cfg.pendulum_mass, cfg.bob_radius)
    pendulum = plant.AddRigidBody(f"{prefix}_pendulum", instance, M_bob)

    L = cfg.pendulum_length
    X_BPivot = RigidTransform([0.0, 0.0, L])  # pivot in pendulum body frame
    pivot = plant.AddFrame(
        FixedOffsetFrame(
            f"{prefix}_pendulum_pivot",
            pendulum.body_frame(),
            X_BPivot,
            instance,
        )
    )

    axis = np.array(cfg.axis_B, dtype=float)
    joint = plant.AddJoint(
        RevoluteJoint(
            name=f"{prefix}_pendulum_theta",
            frame_on_parent=cart.body_frame(),
            frame_on_child=pivot,
            axis=[float(axis[0]), float(axis[1]), float(axis[2])],
            damping=cfg.pendulum_damping,
        )
    )

    if register_visuals:
        rod_color = np.array([0.25, 0.25, 0.28, 1.0])
        bob_color = np.array([0.92, 0.22, 0.18, 1.0])
        plant.RegisterVisualGeometry(
            pendulum,
            RigidTransform(RotationMatrix(), [0.0, 0.0, L / 2.0]),
            Cylinder(cfg.rod_radius, L),
            f"{prefix}_rod_visual",
            rod_color,
        )
        plant.RegisterVisualGeometry(
            pendulum,
            RigidTransform(),
            Sphere(cfg.bob_radius),
            f"{prefix}_bob_visual",
            bob_color,
        )

    actuator_name = None
    if actuate_pendulum:
        actuator_name = f"tau_{prefix}_pendulum_theta"
        plant.AddJointActuator(actuator_name, joint, effort_limit=2.0)

    return {
        "instance": instance,
        "rail_body": rail,
        "cart_body": cart,
        "cart_joint": cart_joint,
        "cart_joint_name": cart_joint.name(),
        "pendulum_body": pendulum,
        "joint": joint,
        "joint_name": joint.name(),
        "actuator_name": actuator_name,
        "config": cfg,
        "cup_depth": CUP_DEPTH_M,
    }
