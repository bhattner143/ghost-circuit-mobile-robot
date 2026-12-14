"""3D PyDrake Meshcat visualizer for Latest MHP + DM Springs + Cup-Ball-Rail Brake.

Uses **pre-allocated fixed-length DrakeCylinder pools updated exclusively via
`SetTransform(..., time_in_recording=t_sim)` and `SetProperty(..., "visible", ...,
time_in_recording=t_sim)`**. Because Drake's `MeshcatAnimation` records transforms
and visibility properties cleanly (unlike `Delete`/`SetObject`), every MHP drive
cable, Damiao unilateral spring coil, slack/taut color transition, and brake-zone
highlight animates smoothly both in live HTTP Meshcat and in `StaticHtml()`.

Renders:
  1. Full SolidCraft v3 MHP 3D CAD meshes (`arm_exo_cables_obj.urdf`).
  2. Orange/purple AK60 elbow drive cables with NO SEA spring (rigid AK60 loop).
  3. Yellow/blue Damiao DM03/DM04 antagonistic cables WITH animated 12-coil
     constant-wire-length unilateral springs (steel-blue when slack; gold when taut).
  4. World-Y aluminum rail, translucent golden 3D `cup.obj`, swinging red ball
     pendulum, and solenoid rubber brake pad.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from pydrake.all import (
    Box as DrakeBox,
    Cylinder as DrakeCylinder,
    DiagramBuilder,
    Meshcat,
    MeshcatVisualizer,
    MeshcatVisualizerParams,
    Rgba as DrakeRgba,
    RigidTransform,
    RotationMatrix,
    Simulator,
)

from actuators.pydrake_elbow_plant import motor_friction_nm
from cable.meshcat_mhp import cylinder_transform_drake
from cable.path_mhp import compute_cable_path
from cup_rail.bump_rail_trajectory import bump_one_way_y
from cup_rail.cup_cart_pendulum import (
    CUP_DEPTH_M,
    CupCartPendulumConfig,
    bump_zone_interval,
    cart_in_bump_zone,
    solenoid_brake_force,
)
from cup_rail.feedback_delay import DelayedState
from cup_rail.mhp_cup_plant import (
    build_mhp_cup_plant,
    ik_q_for_tip_xy,
    make_dm_exo_twin,
    set_mhp_rail_state,
)
from cup_rail.rollout import BrakePassSpec, MhpRBFFeedforward
from mhp_cable import (
    FusionV3MHPKinematics,
    build_lower_cable_config,
    build_upper_cable_config,
)
from mhp_cable.exo_damiao_cables import DAMIAO_PULLEY_R, compute_both_exo_cables

SPRING_L0_EXO_M = 0.04751
SPRING_N_COILS_EXO = 12
SPRING_PTS_PER_COIL = 12
SPRING_N_HELIX_SEGS = SPRING_N_COILS_EXO * SPRING_PTS_PER_COIL
SPRING_LEAD_LEN0_M = 0.0022
SPRING_COIL_L0_M = SPRING_L0_EXO_M - 2.0 * SPRING_LEAD_LEN0_M
SPRING_AMPLITUDE_M = 0.0044
SPRING_TUBE_RADIUS_M = 0.00062
SPRING_FRACTION_CAP = 0.35
EXO_STRETCH_VIZ_GAIN = 9.0

_DTHETA = 2.0 * float(np.pi) / SPRING_PTS_PER_COIL
_TWO_SIN_HALF = 2.0 * float(np.sin(0.5 * _DTHETA))
SPRING_HELIX_CHORD_M = float(
    np.hypot(SPRING_COIL_L0_M / SPRING_N_HELIX_SEGS, SPRING_AMPLITUDE_M * _TWO_SIN_HALF)
)
SPRING_HELIX_CYL_LEN_M = float(
    SPRING_HELIX_CHORD_M + 2.0 * SPRING_TUBE_RADIUS_M * np.tan(0.5 * _DTHETA)
)
SPRING_HOOK_CHORD_M = float(np.hypot(SPRING_LEAD_LEN0_M, SPRING_AMPLITUDE_M))
SPRING_HOOK_CYL_LEN_M = float(SPRING_HOOK_CHORD_M + SPRING_TUBE_RADIUS_M)
_COLLAR_RADIUS_M, _COLLAR_LEN_M = 0.0019, 0.0026
_COLLAR_RGBA = DrakeRgba(0.20, 0.23, 0.28, 1.0)

# Pre-allocated fixed cylinder pool sizes & lengths [m]
# Every MHP piece except piece 8 (elbow wrap) has fixed arc length across all poses;
# piece 8 and Damiao spool_wrap / straight leads use overlapping flush cylinders.
_MHP_PIECE_PLAN: dict[int, tuple[int, float]] = {
    0: (24, 0.0172),  # spool wrap + upper exit (~395 mm)
    1: (2, 0.0190),   # tangent (~36 mm)
    2: (2, 0.0028),   # small GP arc (~3.4 mm)
    3: (20, 0.0205),  # long upper-arm free span (371-391 mm)
    4: (2, 0.0030),   # small GP arc (~4.6 mm)
    5: (3, 0.0102),   # guide span (16-28 mm)
    6: (2, 0.0028),   # small GP arc (~4.3 mm)
    7: (5, 0.0145),   # elbow entry (44-67 mm)
    8: (18, 0.0068),  # variable-length elbow roller wrap (33-102 mm)
    9: (3, 0.0110),   # anchor termination (~31 mm)
}
_EXO_PUL_SEGS, _EXO_PUL_LEN = 10, 0.0060
_EXO_LEAD_SEGS, _EXO_LEAD_LEN = 10, 0.0250
_EXO_SPOOL_SEGS, _EXO_SPOOL_LEN = 12, 0.0052

_GOLD_TAUT = DrakeRgba(0.96, 0.65, 0.06, 1.0)
_BLUE_SLACK = DrakeRgba(0.38, 0.60, 0.88, 1.0)


def _hex_rgba(hex_color: str, alpha: float = 1.0) -> DrakeRgba:
    s = hex_color.lstrip("#")
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0
    return DrakeRgba(r, g, b, alpha)


def _xform_from_endpoints(p1: np.ndarray, p2: np.ndarray) -> RigidTransform:
    T44 = cylinder_transform_drake(np.asarray(p1, float), np.asarray(p2, float))
    return RigidTransform(RotationMatrix(T44[:3, :3]), T44[:3, 3])


def _sample_polyline(pts: np.ndarray, s_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return positions & unit tangents along polyline `pts` at arc lengths `s_vals`."""
    arr = np.asarray(pts, dtype=float)
    diffs = np.diff(arr, axis=0)
    lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = float(cum[-1])
    if total < 1e-8 or len(arr) < 2:
        p0 = np.tile(arr[0], (len(s_vals), 1))
        t0 = np.tile(np.array([1.0, 0.0, 0.0]), (len(s_vals), 1))
        return p0, t0
    pos_out = np.zeros((len(s_vals), 3), dtype=float)
    tan_out = np.zeros((len(s_vals), 3), dtype=float)
    for idx, s in enumerate(s_vals):
        sc = float(np.clip(s, 0.0, total))
        seg = int(np.searchsorted(cum[1:-1], sc, side="right"))
        seg = min(max(seg, 0), len(diffs) - 1)
        L = max(float(lens[seg]), 1e-9)
        u = (sc - float(cum[seg])) / L
        pos_out[idx] = arr[seg] + np.clip(u, 0.0, 1.0) * diffs[seg]
        tan_out[idx] = diffs[seg] / L
    return pos_out, tan_out


def _set_prop(
    meshcat: Meshcat,
    path: str,
    prop: str,
    value: object,
    t_rec: float,
    apply_base: bool,
) -> None:
    if apply_base:
        meshcat.SetProperty(path, prop, value)
    meshcat.SetProperty(path, prop, value, time_in_recording=t_rec)


def _set_xform(
    meshcat: Meshcat,
    path: str,
    X: RigidTransform,
    t_rec: float,
    apply_base: bool,
) -> None:
    if apply_base:
        meshcat.SetTransform(path, X)
    meshcat.SetTransform(path, X, time_in_recording=t_rec)


def _place_flush_cylinders_on_polyline(
    meshcat: Meshcat,
    prefix: str,
    pts: np.ndarray,
    n_segs: int,
    cyl_len: float,
    t_rec: float,
    apply_base: bool = False,
) -> None:
    """Place `n_segs` fixed-length cylinders along polyline without protruding past ends."""
    arr = np.asarray(pts, dtype=float)
    if len(arr) < 2:
        for j in range(n_segs):
            _set_prop(meshcat, f"{prefix}/seg_{j}", "visible", False, t_rec, apply_base)
        return
    diffs = np.diff(arr, axis=0)
    total = float(np.sum(np.linalg.norm(diffs, axis=1)))
    if total < 1e-4:
        for j in range(n_segs):
            _set_prop(meshcat, f"{prefix}/seg_{j}", "visible", False, t_rec, apply_base)
        return

    half_l = 0.5 * float(cyl_len)
    if total <= cyl_len + 1e-6:
        mid_pt, mid_tan = _sample_polyline(arr, np.array([0.5 * total]))
        p1 = mid_pt[0] - half_l * mid_tan[0]
        p2 = mid_pt[0] + half_l * mid_tan[0]
        _set_prop(meshcat, f"{prefix}/seg_0", "visible", True, t_rec, apply_base)
        _set_xform(meshcat, f"{prefix}/seg_0", _xform_from_endpoints(p1, p2), t_rec, apply_base)
        for j in range(1, n_segs):
            _set_prop(meshcat, f"{prefix}/seg_{j}", "visible", False, t_rec, apply_base)
        return

    centers_s = np.linspace(half_l, total - half_l, n_segs)
    c_pts, c_tans = _sample_polyline(arr, centers_s)
    for j in range(n_segs):
        p1 = c_pts[j] - half_l * c_tans[j]
        p2 = c_pts[j] + half_l * c_tans[j]
        _set_prop(meshcat, f"{prefix}/seg_{j}", "visible", True, t_rec, apply_base)
        _set_xform(meshcat, f"{prefix}/seg_{j}", _xform_from_endpoints(p1, p2), t_rec, apply_base)


def _split_free_span(
    p0: np.ndarray, p1: np.ndarray, length_m: float, fraction_cap: float, pos: float = 0.50
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    span = float(np.linalg.norm(p1 - p0))
    if span < 1e-6:
        return p0, p0, p1, p1
    body = max(min(float(length_m), float(fraction_cap) * span, 0.92 * span), 1e-3)
    sf = body / span
    sp = float(np.clip(pos, sf / 2.0, 1.0 - sf / 2.0))
    t0, t1 = sp - sf / 2.0, sp + sf / 2.0
    return p0, p0 + t0 * (p1 - p0), p0 + t1 * (p1 - p0), p1


def _constant_wire_helix_points(pa: np.ndarray, pb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return 3D 12-coil constant-wire helix points (N+1, 3) and unit axis u between pa and pb."""
    pa, pb = np.asarray(pa, dtype=float), np.asarray(pb, dtype=float)
    axis = pb - pa
    L = float(np.linalg.norm(axis))
    u = axis / max(L, 1e-9)
    n_hat = np.cross(np.array([0.0, 0.0, 1.0]), u)
    if float(np.linalg.norm(n_hat)) < 1e-6:
        n_hat = np.cross(np.array([0.0, 1.0, 0.0]), u)
    n_hat = n_hat / max(float(np.linalg.norm(n_hat)), 1e-9)
    b_hat = np.cross(u, n_hat)

    d_lead = SPRING_LEAD_LEN0_M
    R = SPRING_AMPLITUDE_M
    for _ in range(6):
        L_coil = max(L - 2.0 * d_lead, 1e-4)
        step_ax = min(L_coil / SPRING_N_HELIX_SEGS, SPRING_HELIX_CHORD_M - 1e-7)
        trans = float(np.sqrt(max(SPRING_HELIX_CHORD_M**2 - step_ax**2, 1e-12)))
        R = trans / _TWO_SIN_HALF
        d_lead = float(np.sqrt(max(SPRING_HOOK_CHORD_M**2 - R**2, 1e-12)))
    L_coil = max(L - 2.0 * d_lead, 1e-4)

    frac = np.linspace(0.0, 1.0, SPRING_N_HELIX_SEGS + 1)
    theta = 2.0 * np.pi * SPRING_N_COILS_EXO * frac
    helix_pts = (
        pa[None, :]
        + (d_lead + L_coil * frac)[:, None] * u[None, :]
        + (R * np.cos(theta))[:, None] * n_hat[None, :]
        + (R * np.sin(theta))[:, None] * b_hat[None, :]
    )
    return helix_pts, u


def _update_taut_slack_segment(
    meshcat: Meshcat,
    seg_path: str,
    p1: np.ndarray,
    p2: np.ndarray,
    is_slack: bool,
    t_rec: float,
    apply_base: bool,
) -> None:
    _set_xform(meshcat, seg_path, _xform_from_endpoints(p1, p2), t_rec, apply_base)
    _set_prop(meshcat, f"{seg_path}/taut", "visible", not is_slack, t_rec, apply_base)
    _set_prop(meshcat, f"{seg_path}/slack", "visible", is_slack, t_rec, apply_base)


class AnimatedMhpCableRig:
    """Pre-allocated recordable Meshcat rig for AK60 cables + Damiao springs + Brake pad."""

    def __init__(
        self,
        meshcat: Meshcat,
        cfg: CupCartPendulumConfig,
        lower_cfg,
        upper_cfg,
        bump_y: float = 0.27,
        bump_width: float = 0.045,
        radius_m: float = 0.00115,
    ) -> None:
        self.meshcat = meshcat
        self.cfg = cfg
        self.lower_cfg = lower_cfg
        self.upper_cfg = upper_cfg
        self._base_initialized = False

        # 1. Pre-allocate MHP AK60 drive cable tubes (NO springs on AK60!)
        for route in (lower_cfg, upper_cfg):
            rgba = _hex_rgba(route.color)
            for piece_i, (n_segs, cyl_len) in _MHP_PIECE_PLAN.items():
                for j in range(n_segs):
                    meshcat.SetObject(
                        f"cables/{route.name}/p{piece_i}/seg_{j}",
                        DrakeCylinder(radius_m, cyl_len),
                        rgba,
                    )

        # 2. Pre-allocate Damiao DM03/DM04 unilateral 12-coil 3D helical spring cables
        for name, color_hex in (("exo_yellow_upper", "#F2C200"), ("exo_blue_lower", "#1E6FE0")):
            rgba = _hex_rgba(color_hex)
            base = f"exo_cables/{name}"
            for j in range(_EXO_PUL_SEGS):
                meshcat.SetObject(f"{base}/pul/seg_{j}", DrakeCylinder(radius_m, _EXO_PUL_LEN), rgba)
            for j in range(_EXO_LEAD_SEGS):
                meshcat.SetObject(f"{base}/lead_a/seg_{j}", DrakeCylinder(radius_m, _EXO_LEAD_LEN), rgba)
                meshcat.SetObject(f"{base}/lead_b/seg_{j}", DrakeCylinder(radius_m, _EXO_LEAD_LEN), rgba)
            for j in range(_EXO_SPOOL_SEGS):
                meshcat.SetObject(f"{base}/spool/seg_{j}", DrakeCylinder(radius_m, _EXO_SPOOL_LEN), rgba)
            for end_name in ("collar_a", "collar_b"):
                meshcat.SetObject(
                    f"{base}/spring/{end_name}",
                    DrakeCylinder(_COLLAR_RADIUS_M, _COLLAR_LEN_M),
                    _COLLAR_RGBA,
                )
            for hook_name in ("hook_a", "hook_b"):
                hp = f"{base}/spring/{hook_name}"
                meshcat.SetObject(f"{hp}/taut", DrakeCylinder(SPRING_TUBE_RADIUS_M, SPRING_HOOK_CYL_LEN_M), _GOLD_TAUT)
                meshcat.SetObject(f"{hp}/slack", DrakeCylinder(SPRING_TUBE_RADIUS_M, SPRING_HOOK_CYL_LEN_M), _BLUE_SLACK)
                meshcat.SetProperty(f"{hp}/slack", "visible", False)
            for j in range(SPRING_N_HELIX_SEGS):
                seg_p = f"{base}/spring/seg_{j}"
                meshcat.SetObject(
                    f"{seg_p}/taut", DrakeCylinder(SPRING_TUBE_RADIUS_M, SPRING_HELIX_CYL_LEN_M), _GOLD_TAUT
                )
                meshcat.SetObject(
                    f"{seg_p}/slack", DrakeCylinder(SPRING_TUBE_RADIUS_M, SPRING_HELIX_CYL_LEN_M), _BLUE_SLACK
                )
                meshcat.SetProperty(f"{seg_p}/slack", "visible", False)

        # 3. Pre-allocate solenoid rubber brake pad (idle & active glow meshes)
        ya, yb = bump_zone_interval(bump_y, bump_width, cfg.y_min, cfg.y_max)
        w = max(yb - ya, 0.005)
        ym = 0.5 * (ya + yb)
        z_pad = cfg.rail_z - (CUP_DEPTH_M + cfg.plate_lz + 0.35 * cfg.rail_vis_hz)
        box = DrakeBox(cfg.rail_vis_wx + 0.014, w, cfg.rail_vis_hz + 0.008)
        meshcat.SetObject("brake_zone/pad_idle", box, DrakeRgba(0.88, 0.32, 0.16, 0.50))
        meshcat.SetObject("brake_zone/pad_active", box, DrakeRgba(0.98, 0.14, 0.12, 0.90))
        X_pad = RigidTransform([cfg.rail_x, ym, z_pad])
        meshcat.SetTransform("brake_zone/pad_idle", X_pad)
        meshcat.SetTransform("brake_zone/pad_active", X_pad)
        meshcat.SetProperty("brake_zone/pad_active", "visible", False)

    def update(
        self,
        kin: FusionV3MHPKinematics,
        *,
        stretch_dm03_rad: float,
        stretch_dm04_rad: float,
        slack_dm03: bool,
        slack_dm04: bool,
        bump_y: float,
        in_zone: bool,
        time_in_recording: float,
    ) -> None:
        t_rec = float(time_in_recording)
        apply_base = not self._base_initialized
        mc = self.meshcat

        # A. Rigid AK60 MHP cables (per-piece exact resampling, NO springs)
        for route, cable_loc in ((self.lower_cfg, "lower"), (self.upper_cfg, "upper")):
            cp = compute_cable_path(route, kin, cable_loc=cable_loc)
            for piece_i, (n_segs, cyl_len) in _MHP_PIECE_PLAN.items():
                if piece_i < len(cp.pieces):
                    _place_flush_cylinders_on_polyline(
                        mc,
                        f"cables/{route.name}/p{piece_i}",
                        cp.pieces[piece_i],
                        n_segs,
                        cyl_len,
                        t_rec,
                        apply_base=apply_base,
                    )

        # B. Antagonistic Damiao DM03 (yellow) + DM04 (blue) cables with unilateral 12-coil springs
        yellow, blue = compute_both_exo_cables(kin)
        for route, stretch_rad, is_slack in (
            (yellow, float(stretch_dm03_rad), bool(slack_dm03)),
            (blue, float(stretch_dm04_rad), bool(slack_dm04)),
        ):
            base = f"exo_cables/{route.name}"
            _place_flush_cylinders_on_polyline(
                mc, f"{base}/pul", route.pieces[0], _EXO_PUL_SEGS, _EXO_PUL_LEN, t_rec, apply_base=apply_base
            )
            free_pts = np.asarray(route.pieces[1], dtype=float)
            span = float(np.linalg.norm(free_pts[-1] - free_pts[0]))
            dL = EXO_STRETCH_VIZ_GAIN * float(DAMIAO_PULLEY_R) * max(stretch_rad, 0.0)
            L_body = float(
                np.clip(
                    SPRING_L0_EXO_M + dL,
                    SPRING_L0_EXO_M,
                    min(0.095, SPRING_FRACTION_CAP * max(span, SPRING_L0_EXO_M)),
                )
            )
            p0, pa, pb, p1 = _split_free_span(
                free_pts[0], free_pts[-1], L_body, SPRING_FRACTION_CAP, pos=0.50
            )
            helix_pts, u_ax = _constant_wire_helix_points(pa, pb)
            _place_flush_cylinders_on_polyline(
                mc, f"{base}/lead_a", np.vstack([p0, pa]), _EXO_LEAD_SEGS, _EXO_LEAD_LEN, t_rec, apply_base=apply_base
            )
            _place_flush_cylinders_on_polyline(
                mc, f"{base}/lead_b", np.vstack([pb, p1]), _EXO_LEAD_SEGS, _EXO_LEAD_LEN, t_rec, apply_base=apply_base
            )
            _set_xform(
                mc,
                f"{base}/spring/collar_a",
                _xform_from_endpoints(pa - 0.5 * _COLLAR_LEN_M * u_ax, pa + 0.5 * _COLLAR_LEN_M * u_ax),
                t_rec,
                apply_base,
            )
            _set_xform(
                mc,
                f"{base}/spring/collar_b",
                _xform_from_endpoints(pb - 0.5 * _COLLAR_LEN_M * u_ax, pb + 0.5 * _COLLAR_LEN_M * u_ax),
                t_rec,
                apply_base,
            )
            _update_taut_slack_segment(mc, f"{base}/spring/hook_a", pa, helix_pts[0], is_slack, t_rec, apply_base)
            _update_taut_slack_segment(mc, f"{base}/spring/hook_b", helix_pts[-1], pb, is_slack, t_rec, apply_base)
            for j in range(SPRING_N_HELIX_SEGS):
                _update_taut_slack_segment(
                    mc, f"{base}/spring/seg_{j}", helix_pts[j], helix_pts[j + 1], is_slack, t_rec, apply_base
                )

            spool_pts = route.pieces[2] if len(route.pieces) > 2 else np.empty((0, 3))
            _place_flush_cylinders_on_polyline(
                mc, f"{base}/spool", spool_pts, _EXO_SPOOL_SEGS, _EXO_SPOOL_LEN, t_rec, apply_base=apply_base
            )

        # C. Brake zone position & highlight toggle
        z_pad = self.cfg.rail_z - (CUP_DEPTH_M + self.cfg.plate_lz + 0.35 * self.cfg.rail_vis_hz)
        X_pad = RigidTransform([self.cfg.rail_x, float(bump_y), z_pad])
        _set_xform(mc, "brake_zone/pad_idle", X_pad, t_rec, apply_base)
        _set_xform(mc, "brake_zone/pad_active", X_pad, t_rec, apply_base)
        _set_prop(mc, "brake_zone/pad_idle", "visible", not in_zone, t_rec, apply_base)
        _set_prop(mc, "brake_zone/pad_active", "visible", in_zone, t_rec, apply_base)
        self._base_initialized = True


def run_meshcat_episode(
    meshcat: Meshcat,
    *,
    dtheta_rad: float,
    kd_esc: float = 1.40,
    bs_cable: float | None = None,  # deprecated alias for kd_esc
    n_passes: int = 5,
    world: str = "learnable",
    seed: int = 1000,
    realtime_rate: float = 1.0,
    draw_cables: bool = True,
    save_static_html: Path | None = None,
) -> list[dict]:
    """Play and record an N-pass learning episode in 3D Meshcat with dynamic cables."""
    if bs_cable is not None:
        kd_esc = float(bs_cable)
    dt = 0.002
    builder = DiagramBuilder()
    cp, builder = build_mhp_cup_plant(time_step=dt, with_scene_graph=True, builder=builder)
    assert cp.scene_graph is not None

    vis_params = MeshcatVisualizerParams()
    vis_params.publish_period = 1.0 / 50.0
    visualizer = MeshcatVisualizer.AddToBuilder(
        builder, cp.scene_graph.get_query_output_port(), meshcat, vis_params
    )
    diagram = builder.Build()
    cfg: CupCartPendulumConfig = cp.payload["config"]

    meshcat.SetCameraPose(
        camera_in_world=[0.95, -0.32, 0.62],
        target_in_world=[0.36, 0.24, 0.14],
    )

    cable_rig: AnimatedMhpCableRig | None = None
    if draw_cables:
        lower_cfg = build_lower_cable_config()
        upper_cfg = build_upper_cable_config()
        cable_rig = AnimatedMhpCableRig(meshcat, cfg, lower_cfg, upper_cfg)

    rng = np.random.default_rng(int(seed))
    ff = MhpRBFFeedforward(eta=0.55, sig_q2=0.038, sig_dq2=0.45)
    summaries: list[dict] = []

    # StartRecording(True) records ALL RigidTransform & visible keyframes for meshes,
    # AK60 cables, Damiao springs, and brake pad across both live HTTP and StaticHtml!
    visualizer.StartRecording(True)
    t_offset_rec = 0.0

    for pass_i in range(int(n_passes)):
        if world == "learnable":
            by, bN, bS, dk = 0.27, 13.5, 1.0, 48.0
        else:
            by = float(rng.uniform(0.20, 0.34))
            bN = float(rng.uniform(7.5, 18.5))
            bS = float(rng.choice([-1.0, 1.0]))
            dk = float(rng.choice([-48.0, 48.0]))

        spec = BrakePassSpec(
            dtheta_rad=float(dtheta_rad),
            kd_esc_nm_s_per_rad=float(kd_esc),
            bump_y=by,
            brake_N=bN,
            brake_sign=bS,
            divergent_k=dk,
            seed=int(seed) * 100 + pass_i + 1,
        )

        sim = Simulator(diagram)
        sim.set_publish_every_time_step(False)
        ctx = sim.get_mutable_context()
        ctx.SetTime(t_offset_rec)
        pctx = cp.plant.GetMyMutableContextFromRoot(ctx)

        z_a, z_b = bump_zone_interval(spec.bump_y, spec.bump_width, cfg.y_min, cfg.y_max)
        q_init = set_mhp_rail_state(cp, pctx, y_cart=spec.y_start, theta_ball=0.0)
        cp.plant.get_actuation_input_port().FixValue(
            pctx, np.zeros(cp.plant.num_actuators())
        )
        cp.plant.get_applied_generalized_force_input_port().FixValue(
            pctx, np.zeros(cp.plant.num_velocities())
        )
        sim.Initialize()

        dm_exo = make_dm_exo_twin(
            spec.dtheta_rad,
            ks_nm_per_rad=spec.ks_dm_nm_per_rad,
            dm_kp=spec.dm_kp,
            dm_kd=spec.resolved_dm_kd,
            use_friction=spec.use_spool_friction,
        )
        dm_exo.reset(float(q_init[1]), t0=t_offset_rec)
        delay_buf = DelayedState(delay_s=spec.delay_s, dt=dt)
        pass_rng = np.random.default_rng(spec.seed)

        n_steps = int(round(spec.total_duration_s / dt))
        ts_local = np.arange(n_steps, dtype=float) * dt
        ys_des = np.array(
            [
                bump_one_way_y(
                    t_l,
                    spec.y_start,
                    spec.y_end,
                    spec.move_duration_s,
                    bump_y=spec.bump_y,
                    bump_width=spec.bump_width,
                    y_min=cfg.y_min,
                    y_max=cfg.y_max,
                    zone_v_scale=spec.zone_v_scale,
                    pre_margin=spec.pre_margin,
                )
                for t_l in ts_local
            ]
        )
        qs_des = np.zeros((n_steps, 2))
        q_s = np.array([-0.20, 1.45])
        for k, yv in enumerate(ys_des):
            q_s, _ = ik_q_for_tip_xy((cfg.rail_x, float(yv)), q_seed=q_s)
            qs_des[k] = q_s
        dqs_des = np.gradient(qs_des, dt, axis=0)

        kp = np.array(spec.kp_arm, dtype=float)
        kd = np.array(spec.kd_arm, dtype=float)
        ou_f = 0.0
        cable_every = max(1, int(round(0.025 / dt)))  # 40 Hz keyframe rate

        q2_log, dq2_log, y_log, ball_log = [], [], [], []
        tau1_pd_log, tau2_pd_log, tau_assist_log, slack_log = [], [], [], []
        wall_t0 = time.time()

        for k in range(n_steps):
            t_sim = t_offset_rec + float(ts_local[k])
            qv = cp.plant.GetPositions(pctx)
            vv = cp.plant.GetVelocities(pctx)
            q1, q2 = float(qv[cp.q1_idx]), float(qv[cp.q2_idx])
            yc, th_b = float(qv[cp.y_idx]), float(qv[cp.theta_idx])
            dq1, dq2, vyc = float(vv[cp.v1_idx]), float(vv[cp.v2_idx]), float(vv[cp.vy_idx])

            q_del, v_del = delay_buf.push(np.array([q1, q2]), np.array([dq1, dq2]))
            qd, dqd = qs_des[k], dqs_des[k]
            tau_pd = kp * (qd - q_del) + kd * (dqd - v_del)

            in_z = cart_in_bump_zone(yc, z_a, z_b)
            tau_ff = ff(q2, dq2) if (0.182 < yc < 0.358) else np.zeros(2)
            tau_vol = tau_pd + tau_ff
            if spec.motor_noise_sigma > 0.0:
                tau_vol = tau_vol + spec.motor_noise_sigma * np.abs(tau_vol) * pass_rng.standard_normal(2)

            tau_exo = dm_exo.step(
                q2, dq2, dt, t_sim, q_cmd=float(qd[1]), dq_cmd=float(dqd[1])
            )
            snap = dm_exo.snapshot()
            t03 = float(snap["dm03_tension_nm"])
            t04 = float(snap["dm04_tension_nm"])
            tau_wrap_fric = -float(spec.mu_pulley_wrap) * (t03 + t04) * float(np.tanh(dq2 / 0.05))
            tau_ak_esc = float(spec.kd_esc_nm_s_per_rad) * (float(dqd[1]) - dq2)
            tau_ak_fric = motor_friction_nm(
                float(tau_vol[1]),
                dq2,
                tau_c=0.06,
                tau_s=0.08,
                b_visc=cp.overlay.b_visc,
                dq_stick=cp.overlay.dq_stick,
            )

            u_act = np.zeros(cp.plant.num_actuators())
            u_act[cp.act_q1_idx] = float(np.clip(tau_vol[0], -28.0, 28.0))
            u_act[cp.act_q2_idx] = float(
                np.clip(tau_vol[1] + tau_ak_esc - tau_ak_fric + tau_exo + tau_wrap_fric, -24.0, 24.0)
            )
            cp.plant.get_actuation_input_port().FixValue(pctx, u_act)

            ou_f = (
                ou_f
                - 8.0 * ou_f * dt
                + spec.ou_force_sigma_N * np.sqrt(dt) * float(pass_rng.standard_normal())
            )
            f_brk = float(spec.brake_sign) * solenoid_brake_force(
                yc, vyc, z_a, z_b, normal_N=spec.brake_N, mu=spec.brake_mu, viscous=spec.brake_viscous
            )
            if in_z and spec.divergent_k != 0.0:
                f_brk += float(spec.divergent_k) * (yc - float(spec.bump_y))
            gen_f = np.zeros(cp.plant.num_velocities())
            gen_f[cp.vy_idx] = float(f_brk + ou_f)
            cp.plant.get_applied_generalized_force_input_port().FixValue(pctx, gen_f)

            if cable_rig is not None and (k % cable_every == 0):
                kin = FusionV3MHPKinematics(q1, q2)
                cable_rig.update(
                    kin,
                    stretch_dm03_rad=float(snap["dm03_stretch_rad"]),
                    stretch_dm04_rad=float(snap["dm04_stretch_rad"]),
                    slack_dm03=bool(snap["dm03_slack"] > 0.5),
                    slack_dm04=bool(snap["dm04_slack"] > 0.5),
                    bump_y=spec.bump_y,
                    in_zone=in_z,
                    time_in_recording=t_sim,
                )

            sim.AdvanceTo(t_sim + dt)

            ball_deg = float(np.degrees(th_b))
            q2_log.append(q2)
            dq2_log.append(dq2)
            y_log.append(yc)
            ball_log.append(ball_deg)
            tau1_pd_log.append(float(tau_pd[0]))
            tau2_pd_log.append(float(tau_pd[1]))
            tau_assist_log.append(float(tau_exo + tau_ak_esc))
            slack_log.append(
                1.0 if (snap["dm03_slack"] > 0.5 or snap["dm04_slack"] > 0.5) else 0.0
            )

            if realtime_rate > 0.0 and (k % 15 == 0):
                target_wall = float(ts_local[k]) / float(realtime_rate)
                rem = target_wall - (time.time() - wall_t0)
                if rem > 0.001:
                    time.sleep(min(rem, 0.04))

            if abs(ball_deg) > 80.0:
                break

        pass_dict = {
            "q2": np.asarray(q2_log),
            "dq2": np.asarray(dq2_log),
            "y": np.asarray(y_log),
            "tau1_pd": np.asarray(tau1_pd_log),
            "tau2_pd": np.asarray(tau2_pd_log),
            "tau_assist": np.asarray(tau_assist_log),
            "peak_ball_deg": float(np.max(np.abs(ball_log))) if ball_log else 0.0,
            "slack_pct": 100.0 * float(np.mean(slack_log)) if slack_log else 0.0,
        }
        updated = ff.learn_from_pass(pass_dict)
        summaries.append(
            {
                "pass": pass_i + 1,
                "peak_ball_deg": pass_dict["peak_ball_deg"],
                "slack_pct": pass_dict["slack_pct"],
                "fel_updated": updated,
            }
        )
        t_offset_rec = float(ctx.get_time()) + 0.15

    visualizer.StopRecording()
    visualizer.PublishRecording()
    if save_static_html is not None:
        save_static_html.parent.mkdir(parents=True, exist_ok=True)
        save_static_html.write_text(meshcat.StaticHtml(), encoding="utf-8")

    return summaries
