"""Fast & Meshcat-ready rollout engine for MHP + DM-Springs + Cup-Rail-Brake.

Simulates A -> B reaching passes along the world-Y rail through a solenoid rubber
brake zone using PyDrake `MultibodyPlant` (`AddBallConstraint`), rigid AK60 elbow
drive, delayed voluntary PD + Feedback-Error-Learned (FEL) feedforward model,
and zero-delay Damiao DM03/DM04 unilateral series-spring cables (`DmExoTwin`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pydrake.all import Simulator

from actuators.pydrake_elbow_plant import motor_friction_nm
from cup_rail.bump_rail_trajectory import bump_one_way_y
from cup_rail.cup_cart_pendulum import (
    CupCartPendulumConfig,
    bump_zone_interval,
    cart_in_bump_zone,
    solenoid_brake_force,
)
from cup_rail.feedback_delay import DEFAULT_VOLUNTARY_DELAY_S, DelayedState
from cup_rail.mhp_cup_plant import (
    MhpCupCompositePlant,
    build_mhp_cup_plant,
    ik_q_for_tip_xy,
    make_dm_exo_twin,
    set_mhp_rail_state,
)

# Physical inner bowl rim / wall spill angle for 38 mm pendulum + 7.5 mm ball inside 51.5 mm cup
THETA_RIM_DEG = 32.0
THETA_ABORT_DEG = 80.0


@dataclass
class MhpRBFFeedforward:
    """Normalized Gaussian RBF Feedback-Error-Learning (FEL) brake internal model.

    Adapted from `tuning-sim/scripts/strategies_common.py` (`RBFFeedforward`) to
    the latest MHP workspace `(q2 in [0.55, 1.25] rad, y in [0.13, 0.35] m)`.
    Indexing on `(q2, dq2)` means high state scatter / brake oscillation spreads
    visitation across bases and corrupts/slows learning, whereas crisp bilateral
    cable engagement narrows `(q2, dq2)` visitation and accelerates convergence!
    """

    eta: float = 0.50
    q2_centres: tuple[float, ...] = (0.95, 1.10, 1.25, 1.40, 1.55, 1.70)
    dq2_centres: tuple[float, ...] = (-1.6, -0.8, 0.0, 0.8, 1.6)
    sig_q2: float = 0.075
    sig_dq2: float = 0.55
    W: np.ndarray = field(default=None)

    def __post_init__(self) -> None:
        self._c = np.array(
            [(a, b) for a in self.q2_centres for b in self.dq2_centres],
            dtype=float,
        )
        self._inv2 = np.array(
            [1.0 / (2.0 * self.sig_q2**2), 1.0 / (2.0 * self.sig_dq2**2)],
            dtype=float,
        )
        if self.W is None:
            self.W = np.zeros((2, self._c.shape[0]), dtype=float)

    def copy(self) -> MhpRBFFeedforward:
        out = MhpRBFFeedforward(
            eta=self.eta,
            q2_centres=self.q2_centres,
            dq2_centres=self.dq2_centres,
            sig_q2=self.sig_q2,
            sig_dq2=self.sig_dq2,
        )
        out.W = self.W.copy()
        return out

    def _phi(self, q2: float, dq2: float) -> np.ndarray:
        d = self._c - np.array([q2, dq2], dtype=float)
        g = np.exp(-(d * d) @ self._inv2)
        s = float(g.sum())
        return g / s if s > 1e-12 else np.full(g.shape, 1.0 / g.size)

    def __call__(self, q2: float, dq2: float) -> np.ndarray:
        return self.W @ self._phi(float(q2), float(dq2))

    def learn_from_pass(self, log: dict, survive_gate_deg: float = THETA_RIM_DEG) -> bool:
        """Update feedforward weights from full-reach PD residual (no oracle zone gate!)."""
        if float(log["peak_ball_deg"]) > float(survive_gate_deg):
            # Spilled trials provide corrupted / aborted brake traversal (S6 gate)
            return False
        # Learn across the active moving reach (|dq2_des| > 0.03 rad/s) without knowing
        # in advance where the hidden brake zone was located!
        q2 = np.asarray(log["q2"], dtype=float)
        dq2 = np.asarray(log["dq2"], dtype=float)
        y_arr = np.asarray(log["y"], dtype=float)
        active = (y_arr > 0.185) & (y_arr < 0.355)
        if int(np.sum(active)) < 8:
            return False
        q2 = q2[active]
        dq2 = dq2[active]
        # Feedback-error learning uses total corrective joint torque (voluntary PD +
        # hardware unilateral DM spring restoring torque + collocated ESC MIT damping)
        # so the internal model acquires full brake compensation rather than becoming device-dependent.
        assist_arr = (
            np.asarray(log["tau_assist"], dtype=float)
            if "tau_assist" in log
            else np.asarray(log["tau_exo"], dtype=float)
        )
        tau_res = np.vstack(
            [
                np.asarray(log["tau1_pd"], dtype=float)[active],
                np.asarray(log["tau2_pd"], dtype=float)[active] + assist_arr[active],
            ]
        )
        Phi = np.stack([self._phi(a, b) for a, b in zip(q2, dq2)])  # (n, M)
        mass = Phi.sum(axis=0)
        local_mean = (tau_res @ Phi) / np.maximum(mass, 1e-9)
        seen = mass / max(float(mass.max()), 1e-9)
        self.W = self.W + self.eta * seen * local_mean
        return True


@dataclass
class BrakePassSpec:
    """Parameters for a single A -> B reaching pass along the cup-ball rail."""

    dtheta_rad: float = 0.0
    kd_esc_nm_s_per_rad: float = 1.35  # AK60 onboard ESC MIT kd (--tq-drive-kd, [0, 5] N*m*s/rad)
    dm_kd_nm_s_per_rad: float | None = None  # DM03/04 onboard MIT kd ([0, 5]); auto-paired if None
    mu_pulley_wrap: float = 0.045      # Physical guide-pulley capstan friction coeff
    use_spool_friction: bool = True    # Measured DM spool Karnopp friction
    ks_dm_nm_per_rad: float = 18.0
    dm_kp: float = 48.0
    y_start: float = 0.18
    y_end: float = 0.36
    move_duration_s: float = 2.80
    total_duration_s: float = 3.80
    bump_y: float = 0.27
    bump_width: float = 0.045
    brake_N: float = 13.5
    brake_mu: float = 0.85
    brake_viscous: float = 2.5
    brake_sign: float = 1.0     # +1 = standard resistive brake; ±1 in unlearnable signed field
    divergent_k: float = 48.0   # local stick-slip / rail-bump instability inside zone
    zone_v_scale: float = 1.00
    pre_margin: float = 0.025
    delay_s: float = 0.035
    kp_arm: tuple[float, float] = (24.0, 3.6)
    kd_arm: tuple[float, float] = (3.2, 0.42)
    motor_noise_sigma: float = 0.16
    ou_force_sigma_N: float = 0.75
    seed: int = 0

    @property
    def resolved_dm_kd(self) -> float:
        if self.dm_kd_nm_s_per_rad is not None:
            return float(np.clip(self.dm_kd_nm_s_per_rad, 0.0, 5.0))
        return float(np.clip(0.80 + 0.90 * float(self.kd_esc_nm_s_per_rad), 0.30, 4.50))


class HeadlessMhpCupRig:
    """Reusable finalized PyDrake Diagram for fast batch FPK rollouts."""

    def __init__(self, dt: float = 0.002):
        self.dt = float(dt)
        self.cp, builder = build_mhp_cup_plant(time_step=self.dt, with_scene_graph=False)
        self.diagram = builder.Build()
        self.cfg: CupCartPendulumConfig = self.cp.payload["config"]
        # Pre-cache smooth reference trajectory table on nominal grid if desired
        self._ik_cache: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = {}

    def _ref_traj(self, spec: BrakePassSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Precompute `(y_des(t), q_des(t, 2), dq_des(t, 2))` across the pass."""
        n_steps = int(round(spec.total_duration_s / self.dt))
        ts = np.arange(n_steps, dtype=float) * self.dt
        ys = np.array(
            [
                bump_one_way_y(
                    t,
                    spec.y_start,
                    spec.y_end,
                    spec.move_duration_s,
                    bump_y=spec.bump_y,
                    bump_width=spec.bump_width,
                    y_min=self.cfg.y_min,
                    y_max=self.cfg.y_max,
                    zone_v_scale=spec.zone_v_scale,
                    pre_margin=spec.pre_margin,
                )
                for t in ts
            ],
            dtype=float,
        )
        qs = np.zeros((n_steps, 2), dtype=float)
        q_seed = np.array([-0.20, 1.45], dtype=float)
        for k, y_val in enumerate(ys):
            q_seed, _ = ik_q_for_tip_xy((self.cfg.rail_x, float(y_val)), q_seed=q_seed)
            qs[k] = q_seed
        dqs = np.gradient(qs, self.dt, axis=0)
        return ts, ys, qs, dqs

    def run_pass(
        self,
        spec: BrakePassSpec,
        ff_model: MhpRBFFeedforward | None = None,
        *,
        record_traces: bool = True,
    ) -> dict:
        """Simulate one complete reaching pass with PyDrake MultibodyPlant."""
        cp = self.cp
        plant = cp.plant
        sim = Simulator(self.diagram)
        sim.set_publish_every_time_step(False)
        ctx = sim.get_mutable_context()
        pctx = plant.GetMyMutableContextFromRoot(ctx)

        z_a, z_b = bump_zone_interval(
            spec.bump_y, spec.bump_width, self.cfg.y_min, self.cfg.y_max
        )
        q_init = set_mhp_rail_state(cp, pctx, y_cart=spec.y_start, theta_ball=0.0)
        plant.get_actuation_input_port().FixValue(pctx, np.zeros(plant.num_actuators()))
        plant.get_applied_generalized_force_input_port().FixValue(
            pctx, np.zeros(plant.num_velocities())
        )
        sim.Initialize()

        dm_exo = make_dm_exo_twin(
            spec.dtheta_rad,
            ks_nm_per_rad=spec.ks_dm_nm_per_rad,
            dm_kp=spec.dm_kp,
            dm_kd=spec.resolved_dm_kd,
            use_friction=spec.use_spool_friction,
        )
        dm_exo.reset(float(q_init[1]), t0=0.0)

        delay_buf = DelayedState(delay_s=spec.delay_s, dt=self.dt)
        rng = np.random.default_rng(int(spec.seed))

        ts, ys_des, qs_des, dqs_des = self._ref_traj(spec)
        n_steps = len(ts)

        kp = np.array(spec.kp_arm, dtype=float)
        kd = np.array(spec.kd_arm, dtype=float)
        ov = cp.overlay
        ou_f = 0.0

        # Trace buffers
        t_log = np.zeros(n_steps)
        q1_log = np.zeros(n_steps)
        q2_log = np.zeros(n_steps)
        dq2_log = np.zeros(n_steps)
        q2_des_log = np.zeros(n_steps)
        y_log = np.zeros(n_steps)
        ball_deg_log = np.zeros(n_steps)
        in_zone_log = np.zeros(n_steps)
        tau1_pd_log = np.zeros(n_steps)
        tau2_pd_log = np.zeros(n_steps)
        tau2_ff_log = np.zeros(n_steps)
        tau_exo_log = np.zeros(n_steps)
        tau_ak_esc_log = np.zeros(n_steps)
        tau_assist_log = np.zeros(n_steps)
        t03_log = np.zeros(n_steps)
        t04_log = np.zeros(n_steps)
        slack_any_log = np.zeros(n_steps)
        f_brake_log = np.zeros(n_steps)
        max_dm_tau_nm = 0.0
        max_ak_tau_nm = 0.0

        aborted = False
        k_end = n_steps

        for k in range(n_steps):
            t_now = float(ts[k])
            q_vec = plant.GetPositions(pctx)
            v_vec = plant.GetVelocities(pctx)

            q1 = float(q_vec[cp.q1_idx])
            q2 = float(q_vec[cp.q2_idx])
            y_cart = float(q_vec[cp.y_idx])
            th_ball = float(q_vec[cp.theta_idx])

            dq1 = float(v_vec[cp.v1_idx])
            dq2 = float(v_vec[cp.v2_idx])
            vy_cart = float(v_vec[cp.vy_idx])

            # Delayed voluntary state (transcortical / host loop latency)
            q_del, v_del = delay_buf.push(np.array([q1, q2]), np.array([dq1, dq2]))

            q_d = qs_des[k]
            dq_d = dqs_des[k]

            # Voluntary PD feedback torque
            tau_pd = kp * (q_d - q_del) + kd * (dq_d - v_del)

            # Learned feedforward internal model (fires from state (q2, dq2) WITHOUT
            # any oracle knowledge of where the hidden brake zone is!)
            in_z = cart_in_bump_zone(y_cart, z_a, z_b)
            tau_ff = np.zeros(2, dtype=float)
            if ff_model is not None and (0.182 < y_cart < 0.358):
                tau_ff = ff_model(q2, dq2)

            # Signal-dependent motor noise (S2)
            tau_vol = tau_pd + tau_ff
            if spec.motor_noise_sigma > 0.0:
                tau_vol = tau_vol + spec.motor_noise_sigma * np.abs(tau_vol) * rng.standard_normal(2)

            # Zero-delay Damiao DM03/DM04 unilateral series-spring cables
            tau_exo = dm_exo.step(
                q2,
                dq2,
                self.dt,
                t_now,
                q_cmd=float(q_d[1]),
                dq_cmd=float(dq_d[1]),
            )
            snap = dm_exo.snapshot()
            t03 = float(snap["dm03_tension_nm"])
            t04 = float(snap["dm04_tension_nm"])
            slack_any = 1.0 if (snap["dm03_slack"] > 0.5 or snap["dm04_slack"] > 0.5) else 0.0

            # Rigid AK60 elbow friction (no AK60 spring)
            tau_ak_raw = float(tau_vol[1])
            tau_ak_fric = motor_friction_nm(
                tau_ak_raw,
                dq2,
                tau_c=0.06,
                tau_s=0.08,
                b_visc=ov.b_visc,
                dq_stick=ov.dq_stick,
            )

            # Hardware-implementable damping channels:
            #   1. Physical guide-pulley capstan wrap friction proportional to T03 + T04
            #   2. CubeMars AK60 onboard ESC MIT rate damping kd_esc (--tq-drive-kd, zero USB delay)
            tau_wrap_fric = -float(spec.mu_pulley_wrap) * (t03 + t04) * float(np.tanh(dq2 / 0.05))
            tau_ak_esc = float(spec.kd_esc_nm_s_per_rad) * (float(dq_d[1]) - dq2)
            tau_ak_cmd = float(tau_ak_raw + tau_ak_esc)

            max_dm_tau_nm = max(
                max_dm_tau_nm,
                abs(float(snap["dm03_tau_mit_nm"])),
                abs(float(snap["dm04_tau_mit_nm"])),
            )
            max_ak_tau_nm = max(max_ak_tau_nm, abs(tau_ak_cmd))

            u_act = np.zeros(plant.num_actuators(), dtype=float)
            u_act[cp.act_q1_idx] = float(np.clip(tau_vol[0], -28.0, 28.0))
            u_act[cp.act_q2_idx] = float(
                np.clip(tau_ak_cmd - tau_ak_fric + tau_exo + tau_wrap_fric, -24.0, 24.0)
            )
            plant.get_actuation_input_port().FixValue(pctx, u_act)

            # Solenoid rubber brake + stochastic Ornstein-Uhlenbeck rail micro-gusts
            ou_f = (
                ou_f
                - 8.0 * ou_f * self.dt
                + float(spec.ou_force_sigma_N) * np.sqrt(self.dt) * float(rng.standard_normal())
            )
            f_brk = float(spec.brake_sign) * solenoid_brake_force(
                y_cart,
                vy_cart,
                z_a,
                z_b,
                normal_N=spec.brake_N,
                mu=spec.brake_mu,
                viscous=spec.brake_viscous,
            )
            if in_z and spec.divergent_k != 0.0:
                # Localized rail pad stick-slip / bump gradient inside brake zone
                f_brk += float(spec.divergent_k) * (y_cart - float(spec.bump_y))

            gen_f = np.zeros(plant.num_velocities(), dtype=float)
            gen_f[cp.vy_idx] = float(f_brk + ou_f)
            plant.get_applied_generalized_force_input_port().FixValue(pctx, gen_f)

            # Log instant
            ball_deg = float(np.degrees(th_ball))
            t_log[k] = t_now
            q1_log[k] = q1
            q2_log[k] = q2
            dq2_log[k] = dq2
            q2_des_log[k] = float(q_d[1])
            y_log[k] = y_cart
            ball_deg_log[k] = ball_deg
            in_zone_log[k] = 1.0 if in_z else 0.0
            tau1_pd_log[k] = float(tau_pd[0])
            tau2_pd_log[k] = float(tau_pd[1])
            tau2_ff_log[k] = float(tau_ff[1])
            tau_exo_log[k] = float(tau_exo)
            tau_ak_esc_log[k] = float(tau_ak_esc)
            tau_assist_log[k] = float(tau_exo + tau_ak_esc)
            t03_log[k] = t03
            t04_log[k] = t04
            slack_any_log[k] = slack_any
            f_brake_log[k] = float(f_brk)

            if abs(ball_deg) > THETA_ABORT_DEG:
                aborted = True
                k_end = k + 1
                break

            sim.AdvanceTo(t_now + self.dt)

        sl = slice(0, k_end)
        in_z_mask = in_zone_log[sl] > 0.5
        if np.any(in_z_mask):
            res_rms = float(
                np.sqrt(
                    np.mean(
                        tau1_pd_log[sl][in_z_mask] ** 2 + tau2_pd_log[sl][in_z_mask] ** 2
                    )
                )
            )
            slack_zone_frac = float(np.mean(slack_any_log[sl][in_z_mask]))
        else:
            # If cart got stuck before entering or skipped zone, penalize full tracking RMS
            res_rms = float(np.sqrt(np.mean(tau1_pd_log[sl] ** 2 + tau2_pd_log[sl] ** 2)))
            slack_zone_frac = float(np.mean(slack_any_log[sl]))

        peak_ball_deg = float(np.max(np.abs(ball_deg_log[sl])))
        if aborted:
            peak_ball_deg = max(peak_ball_deg, THETA_ABORT_DEG)
        rms_ball_deg = float(np.sqrt(np.mean(ball_deg_log[sl] ** 2)))
        final_y_err_m = abs(float(y_log[k_end - 1]) - float(spec.y_end))
        spilled = bool(aborted or peak_ball_deg > THETA_RIM_DEG or final_y_err_m > 0.035)
        cable_effort = float(np.sum(t03_log[sl] ** 2 + t04_log[sl] ** 2) * self.dt)
        elbow_err_rms_deg = float(
            np.degrees(np.sqrt(np.mean((q2_log[sl] - q2_des_log[sl]) ** 2)))
        )

        out = {
            "peak_ball_deg": peak_ball_deg,
            "rms_ball_deg": rms_ball_deg,
            "residual_rms_nm": res_rms,
            "elbow_err_rms_deg": elbow_err_rms_deg,
            "final_y_err_m": final_y_err_m,
            "spilled": spilled,
            "aborted": aborted,
            "cable_effort": cable_effort,
            "slack_zone_frac": slack_zone_frac,
            "slack_total_frac": float(np.mean(slack_any_log[sl])),
            "max_dm_tau_nm": float(max_dm_tau_nm),
            "max_ak_tau_nm": float(max_ak_tau_nm),
        }
        if record_traces:
            out.update(
                {
                    "t": t_log[sl],
                    "q1": q1_log[sl],
                    "q2": q2_log[sl],
                    "dq2": dq2_log[sl],
                    "q2_des": q2_des_log[sl],
                    "y": y_log[sl],
                    "y_des": ys_des[sl],
                    "ball_deg": ball_deg_log[sl],
                    "in_zone": in_zone_log[sl],
                    "tau1_pd": tau1_pd_log[sl],
                    "tau2_pd": tau2_pd_log[sl],
                    "tau2_ff": tau2_ff_log[sl],
                    "tau_exo": tau_exo_log[sl],
                    "tau_ak_esc": tau_ak_esc_log[sl],
                    "tau_assist": tau_assist_log[sl],
                    "t03": t03_log[sl],
                    "t04": t04_log[sl],
                    "slack_any": slack_any_log[sl],
                    "f_brake": f_brake_log[sl],
                }
            )
        return out
