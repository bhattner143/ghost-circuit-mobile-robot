"""Demo rollout engine for Closed-Loop SolidCraft MHP + Passive Wrist + +Y Cup-Rail."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from pydrake.all import Simulator

from actuators.pydrake_elbow_plant import motor_friction_nm
from ball_cup_plant.composite_plant import (
    MhpBallCupCompositePlant,
    build_mhp_ball_cup_plant,
    ik_arm_for_slider_y,
    make_dm_exo_twin,
    set_closed_loop_state,
)
from mhp_cable import compute_passive_wrist_yaw_deg


class DelayedState:
    """Ring buffer returning delayed proprioceptive arm state."""

    def __init__(self, delay_s: float = 0.035, dt: float = 0.002) -> None:
        self.n_steps = max(int(round(max(float(delay_s), 0.0) / float(dt))), 0)
        self._buf: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=self.n_steps + 1)

    def push(self, q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._buf.append((np.array(q, dtype=float), np.array(v, dtype=float)))
        return self._buf[0]


def minjerk_y_profile(
    t: float, y_start: float, y_end: float, move_duration_s: float
) -> float:
    """Smooth minimum-jerk trajectory along the +Y cup rail."""
    s = float(np.clip(t / max(float(move_duration_s), 1e-6), 0.0, 1.0))
    tau = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
    return float(y_start + (y_end - y_start) * tau)


def bump_zone_interval(bump_y: float, bump_width: float) -> tuple[float, float]:
    half = 0.5 * max(float(bump_width), 1e-4)
    return float(bump_y - half), float(bump_y + half)


def cart_in_bump_zone(y_slider: float, y_a: float, y_b: float) -> bool:
    return float(y_a) <= float(y_slider) <= float(y_b)


def solenoid_brake_force(
    y_slider: float,
    vy_slider: float,
    y_a: float,
    y_b: float,
    *,
    normal_N: float = 14.0,
    mu: float = 0.85,
    viscous: float = 2.5,
    v_smear: float = 0.015,
) -> float:
    """Rail-tangent brake force [N] along slider_jt (+Y) inside the solenoid pad zone."""
    if not cart_in_bump_zone(y_slider, y_a, y_b):
        return 0.0
    coul = -float(mu) * max(float(normal_N), 0.0) * float(np.tanh(vy_slider / max(v_smear, 1e-4)))
    visc = -float(viscous) * float(vy_slider)
    return float(coul + visc)


@dataclass
class MhpRBFFeedforward:
    """Normalized Gaussian RBF Feedback-Error-Learning (FEL) brake compensator."""

    eta: float = 0.50
    q2_centres: tuple[float, ...] = (-0.34, -0.26, -0.18, -0.10, -0.02)
    dq2_centres: tuple[float, ...] = (-0.8, -0.4, 0.0, 0.4, 0.8)
    sig_q2: float = 0.045
    sig_dq2: float = 0.32
    W: np.ndarray | None = field(default=None)

    def __post_init__(self) -> None:
        self._c = np.array(
            [(a, b) for a in self.q2_centres for b in self.dq2_centres], dtype=float
        )
        self._inv2 = np.array(
            [1.0 / (2.0 * self.sig_q2**2), 1.0 / (2.0 * self.sig_dq2**2)], dtype=float
        )
        if self.W is None:
            self.W = np.zeros((2, self._c.shape[0]), dtype=float)

    def _phi(self, q2: float, dq2: float) -> np.ndarray:
        d = self._c - np.array([q2, dq2], dtype=float)
        g = np.exp(-(d * d) @ self._inv2)
        s = float(g.sum())
        return g / s if s > 1e-12 else np.full(g.shape, 1.0 / g.size)

    def __call__(self, q2: float, dq2: float) -> np.ndarray:
        return self.W @ self._phi(float(q2), float(dq2))

    def learn_from_pass(self, log: dict, survive_gate_deg: float = 35.0) -> bool:
        if float(log["peak_ball_deg"]) > float(survive_gate_deg):
            return False
        q2 = np.asarray(log["q2_rad"], dtype=float)
        dq2 = np.asarray(log["dq2_rad_s"], dtype=float)
        y_arr = np.asarray(log["y_slider"], dtype=float)
        active = (y_arr > 0.04) & (y_arr < 0.34)
        if int(np.sum(active)) < 8:
            return False
        q2, dq2 = q2[active], dq2[active]
        assist_arr = np.asarray(log["tau_assist"], dtype=float)
        tau_res = np.vstack(
            [
                np.asarray(log["tau1_pd"], dtype=float)[active],
                np.asarray(log["tau2_pd"], dtype=float)[active] + assist_arr[active],
            ]
        )
        Phi = np.stack([self._phi(a, b) for a, b in zip(q2, dq2)])
        mass = Phi.sum(axis=0)
        local_mean = (tau_res @ Phi) / np.maximum(mass, 1e-9)
        seen = mass / max(float(mass.max()), 1e-9)
        self.W = self.W + self.eta * seen * local_mean
        return True


@dataclass
class DemoPassSpec:
    """Configuration for a closed-loop +Y rail reaching pass across the solenoid brake."""

    dtheta_rad: float = np.deg2rad(4.50)
    kd_esc_nm_s_per_rad: float = 0.80
    dm_kd_nm_s_per_rad: float = 1.50
    mu_pulley_wrap: float = 0.045
    ks_dm_nm_per_rad: float = 18.0
    dm_kp: float = 48.0
    y_start: float = 0.02
    y_end: float = 0.36
    move_duration_s: float = 2.40
    total_duration_s: float = 3.20
    bump_y: float = 0.26
    bump_width: float = 0.045
    brake_N: float = 14.0
    brake_mu: float = 0.85
    brake_viscous: float = 2.5
    divergent_k: float = 45.0
    delay_s: float = 0.035
    kp_arm: tuple[float, float] = (26.0, 4.2)
    kd_arm: tuple[float, float] = (3.4, 0.48)
    motor_noise_sigma: float = 0.10
    ou_force_sigma_N: float = 0.45
    seed: int = 42


def precompute_ref_traj(
    spec: DemoPassSpec, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(ts, ys_des, qs_des, dqs_des)` along the +Y rail using exact wrist IK."""
    n_steps = int(round(spec.total_duration_s / dt))
    ts = np.arange(n_steps, dtype=float) * dt
    ys = np.array(
        [minjerk_y_profile(t, spec.y_start, spec.y_end, spec.move_duration_s) for t in ts],
        dtype=float,
    )
    qs = np.zeros((n_steps, 2), dtype=float)
    q_seed = (0.0, 0.0)
    for k, y_val in enumerate(ys):
        q_arm, ok = ik_arm_for_slider_y(float(y_val), q_seed=q_seed)
        if not ok:
            raise RuntimeError(f"Trajectory IK failed at y_slider={y_val:.4f} m")
        q_seed = (float(q_arm[0]), float(q_arm[1]))
        qs[k] = q_arm
    dqs = np.gradient(qs, dt, axis=0)
    return ts, ys, qs, dqs


class DemoRolloutRunner:
    """Headless fast simulator for closed-loop SolidCraft MHP + Passive Wrist + Cup-Rail."""

    def __init__(self, dt: float = 0.002) -> None:
        self.dt = float(dt)
        self.cp, builder = build_mhp_ball_cup_plant(time_step=self.dt, with_scene_graph=False)
        self.diagram = builder.Build()

    def run_pass(
        self, spec: DemoPassSpec, ff_model: MhpRBFFeedforward | None = None
    ) -> dict:
        cp = self.cp
        plant = cp.plant
        sim = Simulator(self.diagram)
        sim.set_publish_every_time_step(False)
        ctx = sim.get_mutable_context()
        pctx = plant.GetMyMutableContextFromRoot(ctx)

        z_a, z_b = bump_zone_interval(spec.bump_y, spec.bump_width)
        q_init = set_closed_loop_state(cp, pctx, y_slider=spec.y_start, theta_ball=0.0)
        plant.get_actuation_input_port().FixValue(pctx, np.zeros(plant.num_actuators()))
        plant.get_applied_generalized_force_input_port().FixValue(
            pctx, np.zeros(plant.num_velocities())
        )
        sim.Initialize()

        dm_exo = make_dm_exo_twin(
            spec.dtheta_rad,
            ks_nm_per_rad=spec.ks_dm_nm_per_rad,
            dm_kp=spec.dm_kp,
            dm_kd=spec.dm_kd_nm_s_per_rad,
            use_friction=True,
        )
        dm_exo.reset(float(q_init[1]), t0=0.0)

        delay_buf = DelayedState(delay_s=spec.delay_s, dt=self.dt)
        rng = np.random.default_rng(int(spec.seed))
        ts, ys_des, qs_des, dqs_des = precompute_ref_traj(spec, self.dt)
        n_steps = len(ts)

        kp = np.array(spec.kp_arm, dtype=float)
        kd = np.array(spec.kd_arm, dtype=float)
        lower_arm = plant.GetBodyByName("lower_arm", cp.arm_model)
        gantry = plant.GetBodyByName("cup_gantry", cp.arm_model)
        ou_f = 0.0

        t_log = np.zeros(n_steps)
        y_log = np.zeros(n_steps)
        y_des_log = ys_des.copy()
        q1_log = np.zeros(n_steps)
        q2_log = np.zeros(n_steps)
        dq2_log = np.zeros(n_steps)
        wrist_yaw_log = np.zeros(n_steps)
        ball_deg_log = np.zeros(n_steps)
        t03_log = np.zeros(n_steps)
        t04_log = np.zeros(n_steps)
        slack_03_log = np.zeros(n_steps)
        slack_04_log = np.zeros(n_steps)
        in_zone_log = np.zeros(n_steps)
        f_brake_log = np.zeros(n_steps)
        tau1_pd_log = np.zeros(n_steps)
        tau2_pd_log = np.zeros(n_steps)
        tau_assist_log = np.zeros(n_steps)
        wrist_err_mm = np.zeros(n_steps)

        max_dm_tau_nm = 0.0
        max_ak_tau_nm = 0.0

        for k in range(n_steps):
            t_now = float(ts[k])
            qv = plant.GetPositions(pctx)
            vv = plant.GetVelocities(pctx)
            q1, q2 = float(qv[cp.q1_idx]), float(qv[cp.q2_idx])
            y_sl, th_b = float(qv[cp.y_idx]), float(qv[cp.theta_idx])
            dq1, dq2, vy_sl = float(vv[cp.v1_idx]), float(vv[cp.v2_idx]), float(vv[cp.vy_idx])

            pw_a = plant.EvalBodyPoseInWorld(pctx, lower_arm) @ cp.p_L_wrist
            pw_g = plant.EvalBodyPoseInWorld(pctx, gantry) @ cp.p_G_wrist
            wrist_err_mm[k] = float(np.linalg.norm(pw_a - pw_g)) * 1000.0

            q_del, v_del = delay_buf.push(np.array([q1, q2]), np.array([dq1, dq2]))
            qd, dqd = qs_des[k], dqs_des[k]
            tau_pd = kp * (qd - q_del) + kd * (dqd - v_del)

            in_z = cart_in_bump_zone(y_sl, z_a, z_b)
            tau_ff = ff_model(q2, dq2) if (ff_model is not None and 0.04 < y_sl < 0.34) else np.zeros(2)
            tau_vol = tau_pd + tau_ff
            if spec.motor_noise_sigma > 0.0:
                tau_vol = tau_vol + spec.motor_noise_sigma * np.abs(tau_vol) * rng.standard_normal(2)

            tau_exo = dm_exo.step(q2, dq2, self.dt, t_now, q_cmd=float(qd[1]), dq_cmd=float(dqd[1]))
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

            u1 = float(np.clip(tau_vol[0], -28.0, 28.0))
            u2 = float(np.clip(tau_vol[1] + tau_ak_esc - tau_ak_fric + tau_exo + tau_wrap_fric, -24.0, 24.0))
            max_ak_tau_nm = max(max_ak_tau_nm, abs(float(tau_vol[1] + tau_ak_esc)))
            max_dm_tau_nm = max(max_dm_tau_nm, abs(float(snap["dm03_tau_mit_nm"])), abs(float(snap["dm04_tau_mit_nm"])))

            u_act = np.zeros(plant.num_actuators())
            u_act[cp.act_q1_idx] = u1
            u_act[cp.act_q2_idx] = u2
            plant.get_actuation_input_port().FixValue(pctx, u_act)

            ou_f = ou_f - 8.0 * ou_f * self.dt + spec.ou_force_sigma_N * np.sqrt(self.dt) * float(rng.standard_normal())
            f_brk = solenoid_brake_force(
                y_sl, vy_sl, z_a, z_b,
                normal_N=spec.brake_N, mu=spec.brake_mu, viscous=spec.brake_viscous,
            )
            if in_z and spec.divergent_k != 0.0:
                f_brk += float(spec.divergent_k) * (y_sl - float(spec.bump_y))
            gen_f = np.zeros(plant.num_velocities())
            gen_f[cp.vy_idx] = float(f_brk + ou_f)
            plant.get_applied_generalized_force_input_port().FixValue(pctx, gen_f)

            sim.AdvanceTo(t_now + self.dt)

            t_log[k] = t_now
            y_log[k] = y_sl
            q1_log[k] = q1
            q2_log[k] = q2
            dq2_log[k] = dq2
            wrist_yaw_log[k] = compute_passive_wrist_yaw_deg(q1, q2)
            ball_deg_log[k] = float(np.degrees(th_b))
            t03_log[k] = t03
            t04_log[k] = t04
            slack_03_log[k] = float(snap["dm03_slack"])
            slack_04_log[k] = float(snap["dm04_slack"])
            in_zone_log[k] = 1.0 if in_z else 0.0
            f_brake_log[k] = f_brk
            tau1_pd_log[k] = float(tau_pd[0])
            tau2_pd_log[k] = float(tau_pd[1])
            tau_assist_log[k] = float(tau_exo + tau_ak_esc)

        slack_any = np.maximum(slack_03_log, slack_04_log)
        in_z_mask = in_zone_log > 0.5
        return {
            "t": t_log,
            "y_slider": y_log,
            "y_des": y_des_log,
            "q1_rad": q1_log,
            "q2_rad": q2_log,
            "dq2_rad_s": dq2_log,
            "wrist_yaw_deg": wrist_yaw_log,
            "ball_deg": ball_deg_log,
            "t03_nm": t03_log,
            "t04_nm": t04_log,
            "slack_03": slack_03_log,
            "slack_04": slack_04_log,
            "slack_any": slack_any,
            "in_zone": in_zone_log,
            "f_brake_N": f_brake_log,
            "tau1_pd": tau1_pd_log,
            "tau2_pd": tau2_pd_log,
            "tau_assist": tau_assist_log,
            "wrist_err_mm": wrist_err_mm,
            "peak_ball_deg": float(np.max(np.abs(ball_deg_log))),
            "zone_slack_frac": float(np.mean(slack_any[in_z_mask])) if np.any(in_z_mask) else 0.0,
            "total_slack_frac": float(np.mean(slack_any)),
            "zone_track_rmse_mm": float(np.sqrt(np.mean(((y_log - y_des_log)[in_z_mask] * 1000.0) ** 2))) if np.any(in_z_mask) else 0.0,
            "max_wrist_err_mm": float(np.max(wrist_err_mm)),
            "max_dm_tau_nm": float(max_dm_tau_nm),
            "max_ak_tau_nm": float(max_ak_tau_nm),
        }
