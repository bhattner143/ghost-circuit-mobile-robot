"""Self-contained PyDrake elbow plant (copied CAD + AK60 overlay; no v3 imports).

Uses ``plant/arm_exo_cables.urdf`` + ``plant/plant_inertia_ak60_elbow.json``
under ``elbow_ak60_6_kv80/``.

Policy::

    J_eff = N^2 * J_rotor + Izz_lower_arm_about_elbow
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ELBOW_ROOT = HERE.parent
PLANT_DIR = ELBOW_ROOT / "plant"
DEFAULT_URDF = PLANT_DIR / "arm_exo_cables.urdf"
DEFAULT_OVERLAY = PLANT_DIR / "plant_inertia_ak60_elbow.json"
DEFAULT_TRANSMISSION = PLANT_DIR / "elbow_transmission.json"

ELBOW_JOINT = "jt_lower_upper"
SHOULDER_JOINT = "jt_upper_base"
ELBOW_LINK = "lower_arm"


@dataclass(frozen=True)
class Ak60ElbowInertia:
    gear_ratio: float
    J_rotor: float
    J_link_elbow: float
    N2_J_rotor: float
    J_eff: float
    tau_c: float
    tau_s: float
    b_visc: float
    dq_stick: float
    rotor_body_name: str
    rotor_fictitious_mass_kg: float
    rotor_Ixx_Iyy_factor: float
    raw: dict[str, Any]


def load_overlay(path: Path | None = None) -> Ak60ElbowInertia:
    path = Path(path) if path is not None else DEFAULT_OVERLAY
    raw = json.loads(path.read_text())
    iner = raw["inertia"]
    bench = raw.get("bench", {})
    drake = raw.get("drake", {})
    N = float(iner["gear_ratio"])
    Jr = float(iner["J_rotor_kg_m2"])
    J_link = float(iner["J_link_elbow_kg_m2"])
    N2Jr = float(iner.get("N2_J_rotor_kg_m2", N * N * Jr))
    J_eff = float(iner.get("J_eff_kg_m2", N2Jr + J_link))
    return Ak60ElbowInertia(
        gear_ratio=N,
        J_rotor=Jr,
        J_link_elbow=J_link,
        N2_J_rotor=N2Jr,
        J_eff=J_eff,
        tau_c=float(bench.get("tau_c", 0.0)),
        tau_s=float(bench.get("tau_s", bench.get("tau_c", 0.0))),
        b_visc=float(bench.get("b_visc", 0.0)),
        dq_stick=float(bench.get("dq_stick_rad_s", 0.03)),
        rotor_body_name=str(drake.get("rotor_body_name", "ak60_reflected_rotor")),
        rotor_fictitious_mass_kg=float(drake.get("rotor_fictitious_mass_kg", 1e-4)),
        rotor_Ixx_Iyy_factor=float(drake.get("rotor_Ixx_Iyy_factor", 0.5)),
        raw=raw,
    )


def motor_friction_nm(
    tau_m: float,
    dq_m: float,
    *,
    tau_c: float,
    tau_s: float,
    b_visc: float = 0.0,
    dq_stick: float = 0.03,
) -> float:
    """Karnopp friction at the motor output (Nm).

    Stuck (|q̇|<dq_stick): cancel applied torque up to tau_s (stiction).
    Sliding: Coulomb tau_c·tanh(q̇/0.05) + viscous.
    """
    if tau_c <= 0.0 and tau_s <= 0.0 and b_visc == 0.0:
        return 0.0
    if abs(dq_m) < dq_stick:
        ts = max(float(tau_s), float(tau_c))
        if abs(tau_m) <= ts:
            return float(tau_m)  # net torque → 0
        return math.copysign(ts, tau_m)
    return float(tau_c) * math.tanh(dq_m / 0.05) + float(b_visc) * dq_m



def _urdf_xml_plant_only(urdf_path: Path) -> str:
    """Drop visuals/collisions so Drake does not need mesh assets."""
    root = ET.parse(urdf_path).getroot()
    for link in root.findall("link"):
        for tag in ("visual", "collision"):
            for el in list(link.findall(tag)):
                link.remove(el)
    return ET.tostring(root, encoding="unicode")


def load_elbow_per_motor(path: Path | None = None, default: float = 1.0) -> float:
    """Transmission r = Δelbow / Δmotor (AK60 output → elbow), from plant/elbow_transmission.json."""
    path = Path(path) if path is not None else DEFAULT_TRANSMISSION
    if not path.is_file():
        return default
    r = float(json.loads(path.read_text()).get("elbow_per_motor", default))
    if not 0.05 <= r <= 20.0:
        raise ValueError(f"elbow_per_motor={r} out of range in {path}")
    return r


def apply_ak60_elbow_rotor(
    plant, model_instance, overlay: Ak60ElbowInertia, *, elbow_per_motor: float = 1.0,
):
    """Weld reflected AK60 inertia at the elbow: N² J_r / r² (r = Δelbow/Δmotor)."""
    from pydrake.math import RigidTransform
    from pydrake.multibody.tree import RotationalInertia, SpatialInertia

    J = float(overlay.N2_J_rotor) / (float(elbow_per_motor) ** 2)
    factor = float(overlay.rotor_Ixx_Iyy_factor)
    I = RotationalInertia(factor * J, factor * J, J)
    M = SpatialInertia.MakeFromCentralInertia(
        float(overlay.rotor_fictitious_mass_kg), np.zeros(3), I,
    )
    if not M.IsPhysicallyValid():
        raise RuntimeError("AK60 reflected-rotor SpatialInertia invalid")
    body = plant.GetBodyByName(ELBOW_LINK, model_instance)
    rotor = plant.AddRigidBody(overlay.rotor_body_name, model_instance, M)
    plant.WeldFrames(body.body_frame(), rotor.body_frame(), RigidTransform())
    return rotor


def build_elbow_plant(
    *,
    time_step: float = 0.001,
    urdf_path: Path | None = None,
    overlay_path: Path | None = None,
    apply_overlay: bool = True,
    gravity: bool = False,
):
    """Build finalized MultibodyPlant (no SceneGraph) with elbow actuator.

    Returns ``(plant, model, joints, overlay)`` where ``joints`` maps name→RevoluteJoint.
    """
    from pydrake.multibody.parsing import Parser
    from pydrake.multibody.plant import MultibodyPlant
    from pydrake.multibody.tree import RevoluteJoint

    urdf_path = Path(urdf_path) if urdf_path is not None else DEFAULT_URDF
    overlay = load_overlay(overlay_path)

    plant = MultibodyPlant(time_step)
    parser = Parser(plant)
    # Package map unused (meshes stripped) but keep a stub dir if referenced.
    assets = PLANT_DIR / "assets"
    assets.mkdir(exist_ok=True)
    parser.package_map().Add("assets", str(assets))
    model = parser.AddModelsFromString(_urdf_xml_plant_only(urdf_path), "urdf")[0]
    plant.WeldFrames(
        plant.world_frame(),
        plant.GetFrameByName("base_link_aka_shoulder_transmission", model),
    )
    if apply_overlay:
        apply_ak60_elbow_rotor(plant, model, overlay)

    joints: dict[str, RevoluteJoint] = {}
    for idx in plant.GetJointIndices(model):
        j = plant.get_joint(idx)
        if isinstance(j, RevoluteJoint):
            joints[j.name()] = j
            plant.AddJointActuator(f"act_{j.name()}", j)

    if not gravity:
        plant.mutable_gravity_field().set_gravity_vector([0.0, 0.0, 0.0])
    plant.Finalize()
    return plant, model, joints, overlay


def format_overlay_banner(ov: Ak60ElbowInertia) -> str:
    return (
        f"AK60 overlay  N={ov.gear_ratio:g}  "
        f"J_r={ov.J_rotor:.3e}  N²J_r={ov.N2_J_rotor:.3e}  "
        f"J_link={ov.J_link_elbow:.5f}  J_eff={ov.J_eff:.5f} kg·m²  "
        f"τ_c={ov.tau_c:.2f}  τ_s={ov.tau_s:.2f} Nm"
    )
