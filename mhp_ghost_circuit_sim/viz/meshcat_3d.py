"""3D PyDrake Meshcat visualizer for Latest MHP + DM Springs + Cup-Ball-Rail Brake.

Renders:
  1. Full SolidCraft v3 MHP 3D CAD meshes (`arm_exo_cables_obj.urdf`).
  2. Orange/purple AK60 elbow drive cables with NO SEA spring (rigid AK60 loop).
  3. Yellow/blue Damiao DM03/DM04 antagonistic cables WITH animated unilateral
     coil springs (steel-blue at L0 when slack; gold -> red as stretched).
  4. World-Y aluminum rail, translucent golden 3D `cup.obj`, swinging red ball
     pendulum, and glowing mid-rail solenoid rubber brake zone.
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
from cable.meshcat_mhp import cylinder_transform_drake, update_mhp_cable_tubes
from cable.routing import spring_zigzag_points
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
SPRING_AMPLITUDE_M = 0.0042
SPRING_TUBE_RADIUS_M = 0.00055
SPRING_FRACTION_CAP = 0.42
SPRING_LEAD_FRACTION = 0.04


def _hex_rgba(hex_color: str, alpha: float = 1.0) -> DrakeRgba:
    s = hex_color.lstrip("#")
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0
    return DrakeRgba(r, g, b, alpha)


def _draw_polyline_tubes(
    meshcat: Meshcat,
    prefix: str,
    pts: np.ndarray,
    rgba: DrakeRgba,
    radius_m: float,
    *,
    start_idx: int = 0,
) -> int:
    seg_idx = int(start_idx)
    for i in range(len(pts) - 1):
        p1 = np.asarray(pts[i], dtype=float)
        p2 = np.asarray(pts[i + 1], dtype=float)
        seg_len = float(np.linalg.norm(p2 - p1))
        if seg_len < 1e-6:
            continue
        T44 = cylinder_transform_drake(p1, p2)
        X = RigidTransform(RotationMatrix(T44[:3, :3]), T44[:3, 3])
        path = f"{prefix}/seg_{seg_idx}"
        meshcat.SetObject(path, DrakeCylinder(radius_m, seg_len), rgba)
        meshcat.SetTransform(path, X)
        seg_idx += 1
    return seg_idx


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


def draw_damiao_exo_springs(
    meshcat: Meshcat,
    kin: FusionV3MHPKinematics,
    *,
    stretch_dm03_rad: float,
    stretch_dm04_rad: float,
    slack_dm03: bool,
    slack_dm04: bool,
    radius_m: float = 0.0015,
) -> None:
    """Draw yellow (DM03) and blue (DM04) cables with unilateral series coil springs."""
    meshcat.Delete("exo_cables")
    yellow, blue = compute_both_exo_cables(kin)
    route_specs = [
        (yellow, float(stretch_dm03_rad), bool(slack_dm03)),
        (blue, float(stretch_dm04_rad), bool(slack_dm04)),
    ]
    for route, stretch_rad, is_slack in route_specs:
        rgba = _hex_rgba(route.color)
        prefix = f"exo_cables/{route.name}"
        seg_idx = 0
        for piece_i, piece in enumerate(route.pieces):
            pts = np.asarray(piece, dtype=float)
            if piece_i == 1 and len(pts) >= 2:
                span = float(np.linalg.norm(pts[-1] - pts[0]))
                dL = float(DAMIAO_PULLEY_R) * max(stretch_rad, 0.0)
                L_body = float(
                    np.clip(
                        SPRING_L0_EXO_M + dL,
                        SPRING_L0_EXO_M,
                        min(0.11, SPRING_FRACTION_CAP * max(span, SPRING_L0_EXO_M)),
                    )
                )
                u = float(np.clip(dL / (0.35 * SPRING_L0_EXO_M), 0.0, 1.0))
                if is_slack:
                    # Steel-blue indicates slack unilateral cable (T = 0)
                    s_rgba = DrakeRgba(0.42, 0.62, 0.88, 1.0)
                else:
                    # Gold -> warm red indicates active spring tension
                    s_rgba = DrakeRgba(
                        0.88 + 0.12 * u, 0.66 * (1.0 - 0.55 * u), 0.10 * (1.0 - u), 1.0
                    )
                amp = float(
                    np.clip(
                        SPRING_AMPLITUDE_M * np.sqrt(SPRING_L0_EXO_M / max(L_body, 1e-4)),
                        0.45 * SPRING_AMPLITUDE_M,
                        1.8 * SPRING_AMPLITUDE_M,
                    )
                )
                p0, pa, pb, p1 = _split_free_span(
                    pts[0], pts[-1], L_body, SPRING_FRACTION_CAP, pos=0.50
                )
                seg_idx = _draw_polyline_tubes(
                    meshcat, prefix, np.vstack([p0, pa]), rgba, radius_m, start_idx=seg_idx
                )
                zz = spring_zigzag_points(
                    pa,
                    pb,
                    n_coils=SPRING_N_COILS_EXO,
                    amplitude=amp,
                    lead_fraction=SPRING_LEAD_FRACTION,
                )
                _draw_polyline_tubes(
                    meshcat,
                    f"{prefix}/spring",
                    zz,
                    s_rgba,
                    SPRING_TUBE_RADIUS_M,
                    start_idx=0,
                )
                seg_idx = _draw_polyline_tubes(
                    meshcat, prefix, np.vstack([pb, p1]), rgba, radius_m, start_idx=seg_idx
                )
            else:
                seg_idx = _draw_polyline_tubes(
                    meshcat, prefix, pts, rgba, radius_m, start_idx=seg_idx
                )


def draw_brake_zone_meshcat(
    meshcat: Meshcat,
    cfg: CupCartPendulumConfig,
    bump_y: float,
    bump_width: float,
    *,
    active: bool = False,
) -> None:
    """Draw the solenoid rubber brake pad along the Y-rail in Meshcat."""
    ya, yb = bump_zone_interval(bump_y, bump_width, cfg.y_min, cfg.y_max)
    w = max(yb - ya, 0.005)
    ym = 0.5 * (ya + yb)
    z_pad = cfg.rail_z - (CUP_DEPTH_M + cfg.plate_lz + 0.35 * cfg.rail_vis_hz)
    rgba = DrakeRgba(0.95, 0.18, 0.15, 0.88) if active else DrakeRgba(0.88, 0.32, 0.16, 0.55)
    meshcat.SetObject(
        "brake_zone/rubber_pad",
        DrakeBox(cfg.rail_vis_wx + 0.014, w, cfg.rail_vis_hz + 0.008),
        rgba,
    )
    meshcat.SetTransform(
        "brake_zone/rubber_pad",
        RigidTransform([cfg.rail_x, ym, z_pad]),
    )


def run_meshcat_episode(
    meshcat: Meshcat,
    *,
    dtheta_rad: float,
    bs_cable: float = 1.80,
    n_passes: int = 5,
    world: str = "learnable",
    seed: int = 1000,
    realtime_rate: float = 1.0,
    draw_cables: bool = True,
    save_static_html: Path | None = None,
) -> list[dict]:
    """Play an N-pass learning episode live in 3D Meshcat (and optionally save HTML)."""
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

    # Set clean 3/4 bench camera angle viewing MHP arm + DM springs + golden cup + rail
    meshcat.SetCameraPose(
        camera_in_world=[0.95, -0.32, 0.62],
        target_in_world=[0.36, 0.24, 0.14],
    )

    lower_cfg = build_lower_cable_config() if draw_cables else None
    upper_cfg = build_upper_cable_config() if draw_cables else None

    rng = np.random.default_rng(int(seed))
    ff = MhpRBFFeedforward(eta=0.55, sig_q2=0.038, sig_dq2=0.45)
    summaries: list[dict] = []

    if save_static_html is not None:
        visualizer.StartRecording(False)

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
            bs_cable_nm_s_per_rad=float(bs_cable),
            bump_y=by,
            brake_N=bN,
            brake_sign=bS,
            divergent_k=dk,
            seed=int(seed) * 100 + pass_i + 1,
        )
        draw_brake_zone_meshcat(meshcat, cfg, spec.bump_y, spec.bump_width, active=False)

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
            bs_cable_nm_s_per_rad=spec.bs_cable_nm_s_per_rad,
            dm_kp=spec.dm_kp,
            dm_kd=spec.dm_kd,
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
        cable_every = max(1, int(round(0.025 / dt)))

        q2_log, dq2_log, y_log, ball_log = [], [], [], []
        tau1_pd_log, tau2_pd_log, tau_exo_log, slack_log = [], [], [], []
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
                np.clip(tau_vol[1] - tau_ak_fric + tau_exo, -24.0, 24.0)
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

            if draw_cables and (k % cable_every == 0):
                kin = FusionV3MHPKinematics(q1, q2)
                assert lower_cfg is not None and upper_cfg is not None
                # Rigid AK60 elbow drive cables: NO SEA spring!
                update_mhp_cable_tubes(
                    meshcat, lower_cfg, upper_cfg, q1, q2, kin=kin, radius_m=0.0015, clear=True
                )
                # Damiao DM03/DM04 cables WITH unilateral series coil springs!
                draw_damiao_exo_springs(
                    meshcat,
                    kin,
                    stretch_dm03_rad=float(snap["dm03_stretch_rad"]),
                    stretch_dm04_rad=float(snap["dm04_stretch_rad"]),
                    slack_dm03=bool(snap["dm03_slack"] > 0.5),
                    slack_dm04=bool(snap["dm04_slack"] > 0.5),
                )
                draw_brake_zone_meshcat(meshcat, cfg, spec.bump_y, spec.bump_width, active=in_z)

            sim.AdvanceTo(t_sim + dt)

            ball_deg = float(np.degrees(th_b))
            q2_log.append(q2)
            dq2_log.append(dq2)
            y_log.append(yc)
            ball_log.append(ball_deg)
            tau1_pd_log.append(float(tau_pd[0]))
            tau2_pd_log.append(float(tau_pd[1]))
            tau_exo_log.append(float(tau_exo))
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
            "tau_exo": np.asarray(tau_exo_log),
            "peak_ball_deg": float(np.max(np.abs(ball_log))) if ball_log else 0.0,
            "slack_pct": 100.0 * float(np.mean(slack_log)) if slack_log else 0.0,
        }
        updated = ff.learn_from_pass(pass_dict)
        pass_dict["fel_updated"] = updated
        summaries.append(
            {
                "pass": pass_i + 1,
                "peak_ball_deg": pass_dict["peak_ball_deg"],
                "slack_pct": pass_dict["slack_pct"],
                "fel_updated": updated,
            }
        )
        t_offset_rec = float(ctx.get_time()) + 0.25

    if save_static_html is not None:
        visualizer.StopRecording()
        visualizer.PublishRecording()
        save_static_html.parent.mkdir(parents=True, exist_ok=True)
        save_static_html.write_text(meshcat.StaticHtml(), encoding="utf-8")

    return summaries
