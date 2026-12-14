"""3D PyDrake Meshcat visualizer with animated AK60 cables, Damiao 12-coil springs, and V-slot brake."""

from __future__ import annotations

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
from ball_cup_plant.composite_plant import (
    build_mhp_ball_cup_plant,
    make_dm_exo_twin,
    set_closed_loop_state,
)
from ball_cup_plant.demo_rollout import (
    DelayedState,
    DemoPassSpec,
    MhpRBFFeedforward,
    bump_zone_interval,
    cart_in_bump_zone,
    precompute_ref_traj,
    solenoid_brake_force,
)
from cable.meshcat_mhp import cylinder_transform_drake
from cable.path_mhp import compute_cable_path
from mhp_cable import (
    build_lower_cable_config,
    build_upper_cable_config,
    cad_aligned_kinematics,
)
from mhp_cable.exo_damiao_cables import DAMIAO_PULLEY_R, compute_both_exo_cables

# Physical 2020 V-slot extrusion centerline in `arm_rail_cup_open_tree.solidcraft` at slider_jt = 0
_RAIL_BASE_X = 0.56474
_RAIL_BASE_Y0 = -0.037126
_RAIL_PAD_Z = 0.064155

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

_MHP_PIECE_PLAN: dict[int, tuple[int, float]] = {
    0: (24, 0.0172),
    1: (2, 0.0190),
    2: (2, 0.0028),
    3: (20, 0.0205),
    4: (2, 0.0030),
    5: (3, 0.0102),
    6: (2, 0.0028),
    7: (5, 0.0145),
    8: (18, 0.0068),
    9: (3, 0.0110),
}
_EXO_PUL_SEGS, _EXO_PUL_LEN = 10, 0.0060
_EXO_LEAD_SEGS, _EXO_LEAD_LEN = 10, 0.0250
_EXO_SPOOL_SEGS, _EXO_SPOOL_LEN = 12, 0.0052

_GOLD_TAUT = DrakeRgba(0.96, 0.65, 0.06, 1.0)
_BLUE_SLACK = DrakeRgba(0.38, 0.60, 0.88, 1.0)


def _hex_rgba(hex_color: str, alpha: float = 1.0) -> DrakeRgba:
    s = hex_color.lstrip("#")
    return DrakeRgba(
        int(s[0:2], 16) / 255.0,
        int(s[2:4], 16) / 255.0,
        int(s[4:6], 16) / 255.0,
        alpha,
    )


def _xform_from_endpoints(p1: np.ndarray, p2: np.ndarray) -> RigidTransform:
    T44 = cylinder_transform_drake(np.asarray(p1, float), np.asarray(p2, float))
    return RigidTransform(RotationMatrix(T44[:3, :3]), T44[:3, 3])


def _sample_polyline(pts: np.ndarray, s_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(pts, dtype=float)
    diffs = np.diff(arr, axis=0)
    lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = float(cum[-1])
    if total < 1e-8 or len(arr) < 2:
        return np.tile(arr[0], (len(s_vals), 1)), np.tile(np.array([1.0, 0.0, 0.0]), (len(s_vals), 1))
    pos_out = np.zeros((len(s_vals), 3), dtype=float)
    tan_out = np.zeros((len(s_vals), 3), dtype=float)
    for idx, s in enumerate(s_vals):
        sc = float(np.clip(s, 0.0, total))
        seg = min(max(int(np.searchsorted(cum[1:-1], sc, side="right")), 0), len(diffs) - 1)
        L = max(float(lens[seg]), 1e-9)
        u = np.clip((sc - float(cum[seg])) / L, 0.0, 1.0)
        pos_out[idx] = arr[seg] + u * diffs[seg]
        tan_out[idx] = diffs[seg] / L
    return pos_out, tan_out


def _set_prop(
    meshcat: Meshcat,
    path: str,
    prop: str,
    value: object,
    t_rec: float | None,
    apply_base: bool,
    vis_cache: dict[str, bool] | None = None,
) -> None:
    if t_rec is None:
        if prop == "visible" and vis_cache is not None:
            bval = bool(value)
            if vis_cache.get(path) == bval:
                return
            vis_cache[path] = bval
        meshcat.SetProperty(path, prop, value)
        return
    if apply_base:
        meshcat.SetProperty(path, prop, value)
    meshcat.SetProperty(path, prop, value, time_in_recording=float(t_rec))


def _set_xform(
    meshcat: Meshcat,
    path: str,
    X: RigidTransform,
    t_rec: float | None,
    apply_base: bool,
) -> None:
    if t_rec is None:
        meshcat.SetTransform(path, X)
        return
    if apply_base:
        meshcat.SetTransform(path, X)
    meshcat.SetTransform(path, X, time_in_recording=float(t_rec))


def _place_flush_cylinders_on_polyline(
    meshcat: Meshcat,
    prefix: str,
    pts: np.ndarray,
    n_segs: int,
    cyl_len: float,
    t_rec: float | None,
    apply_base: bool = False,
    vis_cache: dict[str, bool] | None = None,
) -> None:
    arr = np.asarray(pts, dtype=float)
    if len(arr) < 2 or float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1))) < 1e-4:
        for j in range(n_segs):
            _set_prop(meshcat, f"{prefix}/seg_{j}", "visible", False, t_rec, apply_base, vis_cache)
        return
    total = float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1)))
    half_l = 0.5 * float(cyl_len)
    if total <= cyl_len + 1e-6:
        mid_pt, mid_tan = _sample_polyline(arr, np.array([0.5 * total]))
        p1, p2 = mid_pt[0] - half_l * mid_tan[0], mid_pt[0] + half_l * mid_tan[0]
        _set_prop(meshcat, f"{prefix}/seg_0", "visible", True, t_rec, apply_base, vis_cache)
        _set_xform(meshcat, f"{prefix}/seg_0", _xform_from_endpoints(p1, p2), t_rec, apply_base)
        for j in range(1, n_segs):
            _set_prop(meshcat, f"{prefix}/seg_{j}", "visible", False, t_rec, apply_base, vis_cache)
        return
    centers_s = np.linspace(half_l, total - half_l, n_segs)
    c_pts, c_tans = _sample_polyline(arr, centers_s)
    for j in range(n_segs):
        p1, p2 = c_pts[j] - half_l * c_tans[j], c_pts[j] + half_l * c_tans[j]
        _set_prop(meshcat, f"{prefix}/seg_{j}", "visible", True, t_rec, apply_base, vis_cache)
        _set_xform(meshcat, f"{prefix}/seg_{j}", _xform_from_endpoints(p1, p2), t_rec, apply_base)


def _split_free_span(
    p0: np.ndarray, p1: np.ndarray, length_m: float, fraction_cap: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    span = float(np.linalg.norm(p1 - p0))
    if span < 1e-6:
        return p0, p0, p1, p1
    body = max(min(float(length_m), float(fraction_cap) * span, 0.92 * span), 1e-3)
    sf = body / span
    t0, t1 = 0.5 - 0.5 * sf, 0.5 + 0.5 * sf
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
    t_rec: float | None,
    apply_base: bool,
    vis_cache: dict[str, bool] | None = None,
) -> None:
    _set_xform(meshcat, seg_path, _xform_from_endpoints(p1, p2), t_rec, apply_base)
    _set_prop(meshcat, f"{seg_path}/taut", "visible", not is_slack, t_rec, apply_base, vis_cache)
    _set_prop(meshcat, f"{seg_path}/slack", "visible", is_slack, t_rec, apply_base, vis_cache)


class AnimatedMhpCableRig:
    """Pre-allocated live + recordable Meshcat rig for AK60 cables + Damiao springs + V-slot brake."""

    def __init__(
        self,
        meshcat: Meshcat,
        lower_cfg,
        upper_cfg,
        bump_y: float = 0.26,
        bump_width: float = 0.045,
        radius_m: float = 0.00115,
    ) -> None:
        self.meshcat = meshcat
        self.lower_cfg = lower_cfg
        self.upper_cfg = upper_cfg
        self._base_initialized = False
        self._vis_cache: dict[str, bool] = {}

        for route in (lower_cfg, upper_cfg):
            rgba = _hex_rgba(route.color)
            for piece_i, (n_segs, cyl_len) in _MHP_PIECE_PLAN.items():
                for j in range(n_segs):
                    meshcat.SetObject(
                        f"cables/{route.name}/p{piece_i}/seg_{j}",
                        DrakeCylinder(radius_m, cyl_len),
                        rgba,
                    )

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
                meshcat.SetObject(f"{seg_p}/taut", DrakeCylinder(SPRING_TUBE_RADIUS_M, SPRING_HELIX_CYL_LEN_M), _GOLD_TAUT)
                meshcat.SetObject(f"{seg_p}/slack", DrakeCylinder(SPRING_TUBE_RADIUS_M, SPRING_HELIX_CYL_LEN_M), _BLUE_SLACK)
                meshcat.SetProperty(f"{seg_p}/slack", "visible", False)

        box = DrakeBox(0.052, max(float(bump_width), 0.01), 0.028)
        meshcat.SetObject("brake_zone/pad_idle", box, DrakeRgba(0.90, 0.35, 0.14, 0.45))
        meshcat.SetObject("brake_zone/pad_active", box, DrakeRgba(0.98, 0.12, 0.12, 0.88))
        X_pad = RigidTransform([_RAIL_BASE_X, _RAIL_BASE_Y0 + float(bump_y), _RAIL_PAD_Z])
        meshcat.SetTransform("brake_zone/pad_idle", X_pad)
        meshcat.SetTransform("brake_zone/pad_active", X_pad)
        meshcat.SetProperty("brake_zone/pad_active", "visible", False)

    def set_cables_visible(self, visible: bool) -> None:
        v = bool(visible)
        self.meshcat.SetProperty("cables", "visible", v)
        self.meshcat.SetProperty("exo_cables", "visible", v)

    def update(
        self,
        q1_urdf: float,
        q2_urdf: float,
        *,
        stretch_dm03_rad: float,
        stretch_dm04_rad: float,
        slack_dm03: bool,
        slack_dm04: bool,
        bump_y: float,
        in_zone: bool,
        time_in_recording: float | None = None,
    ) -> None:
        t_rec = None if time_in_recording is None else float(time_in_recording)
        apply_base = (t_rec is not None) and (not self._base_initialized)
        vis_cache = self._vis_cache if t_rec is None else None
        mc = self.meshcat
        kin = cad_aligned_kinematics(q1_urdf, q2_urdf)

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
                        vis_cache=vis_cache,
                    )

        yellow, blue = compute_both_exo_cables(kin)
        for route, stretch_rad, is_slack in (
            (yellow, float(stretch_dm03_rad), bool(slack_dm03)),
            (blue, float(stretch_dm04_rad), bool(slack_dm04)),
        ):
            base = f"exo_cables/{route.name}"
            _place_flush_cylinders_on_polyline(
                mc,
                f"{base}/pul",
                route.pieces[0],
                _EXO_PUL_SEGS,
                _EXO_PUL_LEN,
                t_rec,
                apply_base=apply_base,
                vis_cache=vis_cache,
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
            p0, pa, pb, p1 = _split_free_span(free_pts[0], free_pts[-1], L_body, SPRING_FRACTION_CAP)
            helix_pts, u_ax = _constant_wire_helix_points(pa, pb)
            _place_flush_cylinders_on_polyline(
                mc,
                f"{base}/lead_a",
                np.vstack([p0, pa]),
                _EXO_LEAD_SEGS,
                _EXO_LEAD_LEN,
                t_rec,
                apply_base=apply_base,
                vis_cache=vis_cache,
            )
            _place_flush_cylinders_on_polyline(
                mc,
                f"{base}/lead_b",
                np.vstack([pb, p1]),
                _EXO_LEAD_SEGS,
                _EXO_LEAD_LEN,
                t_rec,
                apply_base=apply_base,
                vis_cache=vis_cache,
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
            _update_taut_slack_segment(
                mc, f"{base}/spring/hook_a", pa, helix_pts[0], is_slack, t_rec, apply_base, vis_cache
            )
            _update_taut_slack_segment(
                mc, f"{base}/spring/hook_b", helix_pts[-1], pb, is_slack, t_rec, apply_base, vis_cache
            )
            for j in range(SPRING_N_HELIX_SEGS):
                _update_taut_slack_segment(
                    mc, f"{base}/spring/seg_{j}", helix_pts[j], helix_pts[j + 1], is_slack, t_rec, apply_base, vis_cache
                )
            spool_pts = route.pieces[2] if len(route.pieces) > 2 else np.empty((0, 3))
            _place_flush_cylinders_on_polyline(
                mc,
                f"{base}/spool",
                spool_pts,
                _EXO_SPOOL_SEGS,
                _EXO_SPOOL_LEN,
                t_rec,
                apply_base=apply_base,
                vis_cache=vis_cache,
            )

        X_pad = RigidTransform([_RAIL_BASE_X, _RAIL_BASE_Y0 + float(bump_y), _RAIL_PAD_Z])
        _set_xform(mc, "brake_zone/pad_idle", X_pad, t_rec, apply_base)
        _set_xform(mc, "brake_zone/pad_active", X_pad, t_rec, apply_base)
        _set_prop(mc, "brake_zone/pad_idle", "visible", not in_zone, t_rec, apply_base, vis_cache)
        _set_prop(mc, "brake_zone/pad_active", "visible", in_zone, t_rec, apply_base, vis_cache)
        if t_rec is not None:
            self._base_initialized = True


def record_meshcat_demo(
    meshcat: Meshcat,
    spec_template: DemoPassSpec,
    *,
    n_passes: int = 3,
    save_static_html: Path | None = None,
) -> list[dict]:
    """Run & record an N-pass FEL episode in full 3D PyDrake Meshcat with dynamic cables."""
    dt = 0.002
    builder = DiagramBuilder()
    cp, builder = build_mhp_ball_cup_plant(time_step=dt, with_scene_graph=True, builder=builder)
    assert cp.scene_graph is not None

    vis_params = MeshcatVisualizerParams()
    vis_params.publish_period = 1.0 / 40.0
    visualizer = MeshcatVisualizer.AddToBuilder(
        builder, cp.scene_graph.get_query_output_port(), meshcat, vis_params
    )
    diagram = builder.Build()

    meshcat.SetCameraPose(
        camera_in_world=[1.08, -0.58, 0.72],
        target_in_world=[0.36, -0.02, 0.16],
    )

    lower_cfg = build_lower_cable_config()
    upper_cfg = build_upper_cable_config()
    cable_rig = AnimatedMhpCableRig(
        meshcat, lower_cfg, upper_cfg, bump_y=spec_template.bump_y, bump_width=spec_template.bump_width
    )

    ff = MhpRBFFeedforward()
    pass_logs: list[dict] = []

    visualizer.StartRecording(True)
    t_offset = 0.0
    cable_every = max(1, int(round(0.025 / dt)))  # 40 Hz keyframes

    for pass_i in range(int(n_passes)):
        spec = DemoPassSpec(
            dtheta_rad=spec_template.dtheta_rad,
            kd_esc_nm_s_per_rad=spec_template.kd_esc_nm_s_per_rad,
            dm_kd_nm_s_per_rad=spec_template.dm_kd_nm_s_per_rad,
            brake_N=spec_template.brake_N,
            bump_y=spec_template.bump_y,
            bump_width=spec_template.bump_width,
            seed=int(spec_template.seed) + pass_i,
        )
        sim = Simulator(diagram)
        sim.set_publish_every_time_step(False)
        ctx = sim.get_mutable_context()
        ctx.SetTime(t_offset)
        pctx = cp.plant.GetMyMutableContextFromRoot(ctx)

        z_a, z_b = bump_zone_interval(spec.bump_y, spec.bump_width)
        q_init = set_closed_loop_state(cp, pctx, y_slider=spec.y_start, theta_ball=0.0)
        cp.plant.get_actuation_input_port().FixValue(pctx, np.zeros(cp.plant.num_actuators()))
        cp.plant.get_applied_generalized_force_input_port().FixValue(pctx, np.zeros(cp.plant.num_velocities()))
        sim.Initialize()

        dm_exo = make_dm_exo_twin(
            spec.dtheta_rad,
            ks_nm_per_rad=spec.ks_dm_nm_per_rad,
            dm_kp=spec.dm_kp,
            dm_kd=spec.dm_kd_nm_s_per_rad,
            use_friction=True,
        )
        dm_exo.reset(float(q_init[1]), t0=t_offset)
        delay_buf = DelayedState(delay_s=spec.delay_s, dt=dt)
        rng = np.random.default_rng(int(spec.seed))
        ts_local, ys_des, qs_des, dqs_des = precompute_ref_traj(spec, dt)
        n_steps = len(ts_local)

        kp = np.array(spec.kp_arm, dtype=float)
        kd = np.array(spec.kd_arm, dtype=float)
        ou_f = 0.0

        y_l, q2_l, dq2_l, ball_l, t1_pd_l, t2_pd_l, ta_l, sl_l, iz_l = ([] for _ in range(9))

        for k in range(n_steps):
            t_sim = t_offset + float(ts_local[k])
            qv = cp.plant.GetPositions(pctx)
            vv = cp.plant.GetVelocities(pctx)
            q1, q2 = float(qv[cp.q1_idx]), float(qv[cp.q2_idx])
            y_sl, th_b = float(qv[cp.y_idx]), float(qv[cp.theta_idx])
            dq1, dq2, vy_sl = float(vv[cp.v1_idx]), float(vv[cp.v2_idx]), float(vv[cp.vy_idx])

            q_del, v_del = delay_buf.push(np.array([q1, q2]), np.array([dq1, dq2]))
            qd, dqd = qs_des[k], dqs_des[k]
            tau_pd = kp * (qd - q_del) + kd * (dqd - v_del)
            in_z = cart_in_bump_zone(y_sl, z_a, z_b)
            tau_ff = ff(q2, dq2) if (0.04 < y_sl < 0.34) else np.zeros(2)
            tau_vol = tau_pd + tau_ff
            if spec.motor_noise_sigma > 0.0:
                tau_vol = tau_vol + spec.motor_noise_sigma * np.abs(tau_vol) * rng.standard_normal(2)

            tau_exo = dm_exo.step(q2, dq2, dt, t_sim, q_cmd=float(qd[1]), dq_cmd=float(dqd[1]))
            snap = dm_exo.snapshot()
            t03, t04 = float(snap["dm03_tension_nm"]), float(snap["dm04_tension_nm"])
            tau_wrap_fric = -float(spec.mu_pulley_wrap) * (t03 + t04) * float(np.tanh(dq2 / 0.05))
            tau_ak_esc = float(spec.kd_esc_nm_s_per_rad) * (float(dqd[1]) - dq2)
            tau_ak_fric = motor_friction_nm(
                float(tau_vol[1]), dq2, tau_c=0.06, tau_s=0.08, b_visc=cp.overlay.b_visc, dq_stick=cp.overlay.dq_stick
            )

            u_act = np.zeros(cp.plant.num_actuators())
            u_act[cp.act_q1_idx] = float(np.clip(tau_vol[0], -28.0, 28.0))
            u_act[cp.act_q2_idx] = float(np.clip(tau_vol[1] + tau_ak_esc - tau_ak_fric + tau_exo + tau_wrap_fric, -24.0, 24.0))
            cp.plant.get_actuation_input_port().FixValue(pctx, u_act)

            ou_f = ou_f - 8.0 * ou_f * dt + spec.ou_force_sigma_N * np.sqrt(dt) * float(rng.standard_normal())
            f_brk = solenoid_brake_force(
                y_sl, vy_sl, z_a, z_b, normal_N=spec.brake_N, mu=spec.brake_mu, viscous=spec.brake_viscous
            )
            if in_z and spec.divergent_k != 0.0:
                f_brk += float(spec.divergent_k) * (y_sl - float(spec.bump_y))
            gen_f = np.zeros(cp.plant.num_velocities())
            gen_f[cp.vy_idx] = float(f_brk + ou_f)
            cp.plant.get_applied_generalized_force_input_port().FixValue(pctx, gen_f)

            if k % cable_every == 0:
                cable_rig.update(
                    q1,
                    q2,
                    stretch_dm03_rad=float(snap["dm03_stretch_rad"]),
                    stretch_dm04_rad=float(snap["dm04_stretch_rad"]),
                    slack_dm03=bool(snap["dm03_slack"] > 0.5),
                    slack_dm04=bool(snap["dm04_slack"] > 0.5),
                    bump_y=spec.bump_y,
                    in_zone=in_z,
                    time_in_recording=t_sim,
                )

            sim.AdvanceTo(t_sim + dt)

            y_l.append(y_sl); q2_l.append(q2); dq2_l.append(dq2)
            ball_l.append(float(np.degrees(th_b)))
            t1_pd_l.append(float(tau_pd[0])); t2_pd_l.append(float(tau_pd[1]))
            ta_l.append(float(tau_exo + tau_ak_esc))
            sl_l.append(1.0 if (snap["dm03_slack"] > 0.5 or snap["dm04_slack"] > 0.5) else 0.0)
            iz_l.append(1.0 if in_z else 0.0)

        log = {
            "y_slider": np.array(y_l),
            "y_des": ys_des,
            "q2_rad": np.array(q2_l),
            "dq2_rad_s": np.array(dq2_l),
            "ball_deg": np.array(ball_l),
            "tau1_pd": np.array(t1_pd_l),
            "tau2_pd": np.array(t2_pd_l),
            "tau_assist": np.array(ta_l),
            "slack_any": np.array(sl_l),
            "in_zone": np.array(iz_l),
            "peak_ball_deg": float(np.max(np.abs(ball_l))),
        }
        iz_m = log["in_zone"] > 0.5
        log["zone_slack_frac"] = float(np.mean(log["slack_any"][iz_m])) if np.any(iz_m) else 0.0
        log["zone_track_rmse_mm"] = float(np.sqrt(np.mean(((log["y_slider"] - log["y_des"])[iz_m] * 1000.0) ** 2))) if np.any(iz_m) else 0.0
        ff.learn_from_pass(log)
        pass_logs.append({
            "pass": pass_i + 1,
            "peak_ball_deg": log["peak_ball_deg"],
            "zone_slack_frac": log["zone_slack_frac"],
            "zone_track_rmse_mm": log["zone_track_rmse_mm"],
        })
        t_offset += float(spec.total_duration_s)

    visualizer.StopRecording()
    visualizer.PublishRecording()

    if save_static_html is not None:
        save_static_html.parent.mkdir(parents=True, exist_ok=True)
        save_static_html.write_text(meshcat.StaticHtml(), encoding="utf-8")

    return pass_logs
