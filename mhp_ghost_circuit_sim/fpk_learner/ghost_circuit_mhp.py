"""Particle-FPK Ghost Circuit Learner for MHP Elbow Stiffness & Damping (Algorithm 2).

Implements Formulation 2 of Thrishantha Nanayakkara's Fokker-Planck Ghost Circuit
framework on the nonsmooth unilateral Damiao series-spring MHP + Cup-Ball-Rail twin:

  - Fast Inner Loop (physical time t in [0, T] across K_adapt passes per episode):
      * Morphology parameters theta = (dtheta_rad, bs_cable) are FROZEN.
      * Voluntary delayed PD + RBF Feedback-Error-Learning (FEL) arm controller
        sweeps the cup-and-ball along the Y-rail through the solenoid rubber brake.
      * At the end of the K_adapt passes, an arm-alone probe (exo OFF) measures
        true retained internal-model learning.

  - Observer Cost J(theta) (Thrish's criterion):
      J(theta) = J_stability (ball oscillation + cup-rim spill barrier)
               + J_learning_speed (area under FEL curve + arm-alone probe residual)
               + J_cable_effort (unilateral Damiao spring tension integral)

  - Slow Outer Loop (design generation m = 0, 1, ..., M):
      * Log-box normalization xi in [0, 1]^d (Paper Eqs. 77-78)
      * Common-Random-Number (CRN) central finite-difference gradient over N
        parallel clone episodes sharing identical random seeds (Paper Eqs. 81-82)
      * Projected backtracking line search (Paper Eqs. 24-25 & Algorithm 2)

  - Honest Control Audit (Paper Section X, Eq. 100):
      * Evaluates Untuned theta_0 vs Learned theta* across N_eval unseen episodes in
        BOTH Learnable (Fixed Brake) and Unlearnable (Redrawn Brake pos & sign/amp)
        worlds to compute the Ghost Circuit Learning-Exploitation Score Gamma_B.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np

from cup_rail.rollout import (
    THETA_RIM_DEG,
    BrakePassSpec,
    HeadlessMhpCupRig,
    MhpRBFFeedforward,
)

WorldKind = Literal["learnable", "unlearnable"]


@dataclass(frozen=True)
class MorphologyBounds:
    """Physical bounds for log-box normalization xi in [0, 1]^d (Paper Eqs. 77-78)."""

    dtheta_min_rad: float = float(np.deg2rad(0.30))   # ~0.3 deg (slack/near-zero wrap)
    dtheta_max_rad: float = float(np.deg2rad(13.5))   # 13.5 deg wrap
    kd_esc_min: float = 0.05                          # min AK60 ESC MIT kd [N*m*s/rad]
    kd_esc_max: float = 3.00                          # max AK60 ESC MIT kd (HW reg [0, 5.0])
    tune_damping: bool = True                         # True: 2D (dtheta, kd_esc); False: 1D
    fixed_kd_esc: float = 1.40                        # used when tune_damping=False

    @property
    def dim(self) -> int:
        return 2 if self.tune_damping else 1

    def xi_to_theta(self, xi: np.ndarray) -> np.ndarray:
        """Paper Eq. (78): map unit log-box xi in [0, 1]^d -> physical theta > 0."""
        xi_c = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
        dth = self.dtheta_min_rad * np.exp(
            xi_c[0] * np.log(self.dtheta_max_rad / self.dtheta_min_rad)
        )
        if not self.tune_damping:
            return np.array([float(dth), float(self.fixed_kd_esc)], dtype=float)
        kd_esc = self.kd_esc_min * np.exp(
            xi_c[1] * np.log(self.kd_esc_max / self.kd_esc_min)
        )
        return np.array([float(dth), float(kd_esc)], dtype=float)

    def theta_to_xi(self, theta: np.ndarray | tuple[float, ...]) -> np.ndarray:
        """Paper Eq. (77): map physical theta > 0 -> unit log-box xi in [0, 1]^d."""
        th = np.asarray(theta, dtype=float)
        x0 = np.log(np.clip(th[0], self.dtheta_min_rad, self.dtheta_max_rad) / self.dtheta_min_rad) / np.log(
            self.dtheta_max_rad / self.dtheta_min_rad
        )
        if not self.tune_damping:
            return np.array([float(np.clip(x0, 0.0, 1.0))], dtype=float)
        x1 = np.log(np.clip(th[1], self.kd_esc_min, self.kd_esc_max) / self.kd_esc_min) / np.log(
            self.kd_esc_max / self.kd_esc_min
        )
        return np.clip(np.array([float(x0), float(x1)], dtype=float), 0.0, 1.0)


@dataclass(frozen=True)
class FpkCostWeights:
    """Weights for Thrish's [Stability + Speed-of-Learning + Effort] Observer Cost."""

    w_ball_rms: float = 2.20
    w_spill_hinge: float = 8.00
    w_margin_hinge: float = 3.20   # smooth safety-margin barrier above 20 deg (avoids 32 deg cliff!)
    w_learn_auc: float = 1.80      # area under FEL residual curve (speed of learning)
    w_probe_res: float = 2.40      # arm-alone held-out residual ratio after K passes
    w_probe_spill: float = 4.00    # arm-alone probe ball spill barrier
    w_effort: float = 0.024        # unilateral Damiao cable tension effort penalty
    k_adapt_passes: int = 5        # reaching passes per adaptation episode


# Per-worker cached PyDrake Rig for fast multiprocessing
_PROC_RIG: HeadlessMhpCupRig | None = None
_PROC_REF_PROBE0: dict | None = None


def _get_worker_rig(dt: float = 0.002) -> tuple[HeadlessMhpCupRig, dict]:
    global _PROC_RIG, _PROC_REF_PROBE0
    if _PROC_RIG is None:
        _PROC_RIG = HeadlessMhpCupRig(dt=dt)
        # Baseline zero-feedforward arm-alone probe on nominal brake
        _PROC_REF_PROBE0 = _PROC_RIG.run_pass(
            BrakePassSpec(
                dtheta_rad=0.0,
                kd_esc_nm_s_per_rad=0.0,
                dm_kd_nm_s_per_rad=0.3,
                bump_y=0.27,
                brake_N=13.5,
                brake_sign=1.0,
                divergent_k=48.0,
                motor_noise_sigma=0.0,
                ou_force_sigma_N=0.0,
                seed=99999,
            ),
            ff_model=None,
            record_traces=False,
        )
    return _PROC_RIG, _PROC_REF_PROBE0


def evaluate_single_episode(payload: tuple) -> dict:
    """Simulate one K-pass adaptation episode + arm-alone probe on fixed seed `ep_seed`."""
    if len(payload) == 6:
        dtheta_rad, kd_esc, ep_seed, world, weights, record_last_trace = payload
        mu_wrap, use_spool_fric = 0.045, True
    else:
        (
            dtheta_rad,
            kd_esc,
            ep_seed,
            world,
            weights,
            record_last_trace,
            mu_wrap,
            use_spool_fric,
        ) = payload
    rig, probe0 = _get_worker_rig(dt=0.002)
    rng = np.random.default_rng(int(ep_seed))

    ff = MhpRBFFeedforward(eta=0.55, sig_q2=0.038, sig_dq2=0.45)
    K = int(weights.k_adapt_passes)

    ball_peaks = np.zeros(K)
    ball_rms = np.zeros(K)
    res_rms = np.zeros(K)
    spills = np.zeros(K)
    efforts = np.zeros(K)
    slacks = np.zeros(K)
    el_errs = np.zeros(K)
    pass_traces = []

    # Fixed brake jitter per episode in learnable world vs redrawn per pass in unlearnable
    learn_brake_N = float(np.clip(13.5 + 0.8 * rng.standard_normal(), 11.0, 16.0))
    learn_bump_y = float(np.clip(0.27 + 0.004 * rng.standard_normal(), 0.255, 0.285))
    max_dm_tau = 0.0
    max_ak_tau = 0.0

    for k in range(K):
        if world == "learnable":
            by = learn_bump_y
            bN = learn_brake_N
            bS = 1.0
            dk = 48.0
        else:
            by = float(rng.uniform(0.20, 0.34))
            bN = float(rng.uniform(7.5, 18.5))
            bS = float(rng.choice([-1.0, 1.0]))
            dk = float(rng.choice([-48.0, 48.0]))

        pass_seed = int(ep_seed) * 100 + k + 1
        spec = BrakePassSpec(
            dtheta_rad=float(dtheta_rad),
            kd_esc_nm_s_per_rad=float(kd_esc),
            mu_pulley_wrap=float(mu_wrap),
            use_spool_friction=bool(use_spool_fric),
            bump_y=by,
            brake_N=bN,
            brake_sign=bS,
            divergent_k=dk,
            seed=pass_seed,
        )
        need_trace = True  # needed for FEL update; strip before returning unless requested
        out = rig.run_pass(spec, ff_model=ff, record_traces=need_trace)
        ff.learn_from_pass(out)

        ball_peaks[k] = out["peak_ball_deg"]
        ball_rms[k] = out["rms_ball_deg"]
        res_rms[k] = out["residual_rms_nm"]
        spills[k] = 1.0 if out["spilled"] else 0.0
        efforts[k] = out["cable_effort"]
        slacks[k] = out["slack_zone_frac"]
        el_errs[k] = out["elbow_err_rms_deg"]
        max_dm_tau = max(max_dm_tau, float(out.get("max_dm_tau_nm", 0.0)))
        max_ak_tau = max(max_ak_tau, float(out.get("max_ak_tau_nm", 0.0)))
        if record_last_trace and (k in (0, K - 1)):
            pass_traces.append(
                {
                    "pass_idx": k,
                    "t": out["t"],
                    "q1": out["q1"],
                    "q2": out["q2"],
                    "q2_des": out["q2_des"],
                    "y": out["y"],
                    "y_des": out["y_des"],
                    "ball_deg": out["ball_deg"],
                    "tau2_pd": out["tau2_pd"],
                    "tau2_ff": out["tau2_ff"],
                    "tau_exo": out["tau_exo"],
                    "t03": out["t03"],
                    "t04": out["t04"],
                    "slack_any": out["slack_any"],
                    "f_brake": out["f_brake"],
                }
            )

    # Arm-alone retention probe (exo OFF, zero motor noise) on the episode's target brake
    probe_by = learn_bump_y if world == "learnable" else 0.27
    probe_bN = learn_brake_N if world == "learnable" else 13.5
    probe = rig.run_pass(
        BrakePassSpec(
            dtheta_rad=0.0,
            kd_esc_nm_s_per_rad=0.0,
            dm_kd_nm_s_per_rad=0.3,
            bump_y=probe_by,
            brake_N=probe_bN,
            brake_sign=1.0,
            divergent_k=48.0,
            motor_noise_sigma=0.0,
            ou_force_sigma_N=0.0,
            seed=99999,
        ),
        ff_model=ff,
        record_traces=False,
    )

    res0_ref = max(float(probe0["residual_rms_nm"]), 1e-6)
    rim = float(THETA_RIM_DEG)

    # 1. Smooth Stability Surrogate Cost (Paper Eqs. 17 & 93: smooth RMS + smooth margin barriers,
    #    avoiding zero-gradient indicator step functions while pushing trajectories deep inside B!)
    stab_rms_term = weights.w_ball_rms * float(np.mean((ball_rms / rim) ** 2))
    overshoot_rim = np.maximum(0.0, ball_peaks - rim) / rim
    overshoot_margin = np.maximum(0.0, ball_peaks - 18.0) / rim
    stab_hinge_term = weights.w_spill_hinge * float(np.mean(overshoot_rim**2))
    stab_margin_term = weights.w_margin_hinge * float(np.mean(overshoot_margin**2))
    j_stability = stab_rms_term + stab_hinge_term + stab_margin_term

    # 2. Speed-of-Learning Cost (area under FEL residual curve + arm-alone probe residual & spill)
    # Faster decay of residual across passes k=1..K -> smaller AUC!
    auc_ratio = float(np.mean(res_rms / max(float(res_rms[0]), res0_ref)))
    probe_ratio = float(probe["residual_rms_nm"]) / res0_ref
    probe_overshoot = max(0.0, float(probe["peak_ball_deg"]) - rim) / rim
    j_learning = (
        weights.w_learn_auc * auc_ratio
        + weights.w_probe_res * probe_ratio
        + weights.w_probe_spill * (probe_overshoot**2)
    )

    # 3. Cable Tension Effort Cost
    mean_effort = float(np.mean(efforts))
    j_effort = weights.w_effort * mean_effort

    j_total = j_stability + j_learning + j_effort

    # Meaningful Behaviour Event B (Paper Eq. 15 & Eq. 100):
    #   Zero spills during training AND arm-alone probe reduces brake residual by >= 45%
    #   while keeping probe ball swing safely inside the cup rim (<= 32 deg)!
    probe_learn_drop_pct = 100.0 * (1.0 - probe_ratio)
    meaningful_success = bool(
        (np.sum(spills) == 0)
        and (not probe["spilled"])
        and (probe_learn_drop_pct >= 45.0)
    )
    in_trial_survival = bool(np.sum(spills) == 0)

    return {
        "j_total": float(j_total),
        "j_stability": float(j_stability),
        "j_learning": float(j_learning),
        "j_effort": float(j_effort),
        "mean_peak_ball_deg": float(np.mean(ball_peaks)),
        "pass1_ball_deg": float(ball_peaks[0]),
        "passK_ball_deg": float(ball_peaks[-1]),
        "spill_fraction": float(np.mean(spills)),
        "in_trial_survival": in_trial_survival,
        "probe_ball_deg": float(probe["peak_ball_deg"]),
        "probe_res_nm": float(probe["residual_rms_nm"]),
        "probe_learn_drop_pct": float(probe_learn_drop_pct),
        "meaningful_success": meaningful_success,
        "slack_zone_pct": 100.0 * float(np.mean(slacks)),
        "mean_cable_effort": mean_effort,
        "max_dm_tau_nm": float(max_dm_tau),
        "max_ak_tau_nm": float(max_ak_tau),
        "res_curve": res_rms.tolist(),
        "ball_curve": ball_peaks.tolist(),
        "traces": pass_traces,
    }


class ParticleFpkMhpLearner:
    """Algorithm 2 (Particle-FPK with Common Random Numbers) for MHP Elbow Stiffness."""

    def __init__(
        self,
        bounds: MorphologyBounds | None = None,
        weights: FpkCostWeights | None = None,
        *,
        n_particles: int = 8,
        world: WorldKind = "learnable",
        base_seed: int = 1000,
        n_workers: int | None = None,
    ):
        self.bounds = bounds or MorphologyBounds()
        self.weights = weights or FpkCostWeights()
        self.n_particles = int(n_particles)
        self.world: WorldKind = world
        self.base_seed = int(base_seed)
        self.n_workers = (
            int(n_workers)
            if n_workers is not None
            else min(self.n_particles, max(1, (os.cpu_count() or 4) - 1))
        )

    def evaluate_ensemble(
        self,
        xi: np.ndarray,
        *,
        seeds: list[int] | None = None,
        world: WorldKind | None = None,
        record_first_trace: bool = False,
        executor: ProcessPoolExecutor | None = None,
    ) -> dict:
        """Evaluate empirical FPK objective J_hat_N(xi) across N particle episodes (Paper Eq. 81)."""
        theta = self.bounds.xi_to_theta(xi)
        dtheta_rad, kd_esc = float(theta[0]), float(theta[1])
        dm_kd = float(np.clip(0.80 + 0.90 * kd_esc, 0.30, 4.50))
        w_kind = world or self.world
        ep_seeds = (
            list(seeds)
            if seeds is not None
            else [self.base_seed + r for r in range(self.n_particles)]
        )
        payloads = [
            (
                dtheta_rad,
                kd_esc,
                s,
                w_kind,
                self.weights,
                bool(record_first_trace and idx == 0),
            )
            for idx, s in enumerate(ep_seeds)
        ]

        if self.n_workers <= 1:
            results = [evaluate_single_episode(p) for p in payloads]
        elif executor is not None:
            results = list(executor.map(evaluate_single_episode, payloads))
        else:
            with ProcessPoolExecutor(max_workers=self.n_workers) as ex:
                results = list(ex.map(evaluate_single_episode, payloads))

        def _avg(key: str) -> float:
            return float(np.mean([r[key] for r in results]))

        return {
            "xi": np.clip(np.asarray(xi, dtype=float), 0.0, 1.0).tolist(),
            "theta": [dtheta_rad, kd_esc],
            "dtheta_deg": float(np.degrees(dtheta_rad)),
            "kd_esc": kd_esc,
            "dm_kd": dm_kd,
            "bs_cable": kd_esc,
            "j_total": _avg("j_total"),
            "j_stability": _avg("j_stability"),
            "j_learning": _avg("j_learning"),
            "j_effort": _avg("j_effort"),
            "mean_peak_ball_deg": _avg("mean_peak_ball_deg"),
            "pass1_ball_deg": _avg("pass1_ball_deg"),
            "passK_ball_deg": _avg("passK_ball_deg"),
            "spill_fraction": _avg("spill_fraction"),
            "in_trial_survival_pct": 100.0 * _avg("in_trial_survival"),
            "probe_ball_deg": _avg("probe_ball_deg"),
            "probe_res_nm": _avg("probe_res_nm"),
            "probe_learn_drop_pct": _avg("probe_learn_drop_pct"),
            "meaningful_success_pct": 100.0 * _avg("meaningful_success"),
            "slack_zone_pct": _avg("slack_zone_pct"),
            "mean_cable_effort": _avg("mean_cable_effort"),
            "max_dm_tau_nm": float(np.max([r["max_dm_tau_nm"] for r in results])),
            "max_ak_tau_nm": float(np.max([r["max_ak_tau_nm"] for r in results])),
            "mean_res_curve": np.mean([r["res_curve"] for r in results], axis=0).tolist(),
            "mean_ball_curve": np.mean([r["ball_curve"] for r in results], axis=0).tolist(),
            "sample_traces": results[0]["traces"] if record_first_trace else [],
        }

    def run_outer_loop(
        self,
        theta_init: tuple[float, float] = (float(np.deg2rad(0.55)), 0.08),
        *,
        n_outer_iters: int = 12,
        fd_step_a: float = 0.075,
        step_candidates: tuple[float, ...] = (0.22, 0.12, 0.06, 0.03, 0.015),
        verbose: bool = True,
    ) -> dict:
        """Run Algorithm 2 slow outer-loop morphological optimization m = 0 .. M."""
        xi = self.bounds.theta_to_xi(theta_init)
        d = self.bounds.dim
        train_seeds = [self.base_seed + r for r in range(self.n_particles)]
        history: list[dict] = []

        t_start = time.time()
        with ProcessPoolExecutor(max_workers=max(1, self.n_workers)) as ex:
            cur = self.evaluate_ensemble(xi, seeds=train_seeds, executor=ex)
            cur["iter"] = 0
            cur["grad_norm"] = 0.0
            cur["step_eta"] = 0.0
            history.append(cur)
            if verbose:
                print(
                    f"[m=00] dtheta={cur['dtheta_deg']:5.2f} deg, kd_esc={cur['kd_esc']:4.2f} (dm_kd={cur['dm_kd']:4.2f}) | "
                    f"J={cur['j_total']:6.3f} (stab={cur['j_stability']:5.2f}, "
                    f"learn={cur['j_learning']:5.2f}, eff={cur['j_effort']:4.2f}) | "
                    f"surv={cur['in_trial_survival_pct']:5.1f}%, learn_drop={cur['probe_learn_drop_pct']:+5.1f}%, "
                    f"slack={cur['slack_zone_pct']:5.1f}%"
                )

            for m in range(1, int(n_outer_iters) + 1):
                # Paper Eq. (82): Common-Random-Number central finite differences on SAME seeds!
                grad = np.zeros(d, dtype=float)
                for i in range(d):
                    ei = np.zeros(d, dtype=float)
                    ei[i] = 1.0
                    xi_plus = np.clip(xi + fd_step_a * ei, 0.0, 1.0)
                    xi_minus = np.clip(xi - fd_step_a * ei, 0.0, 1.0)
                    denom = float(xi_plus[i] - xi_minus[i])
                    if denom < 1e-6:
                        continue
                    j_plus = self.evaluate_ensemble(
                        xi_plus, seeds=train_seeds, executor=ex
                    )["j_total"]
                    j_minus = self.evaluate_ensemble(
                        xi_minus, seeds=train_seeds, executor=ex
                    )["j_total"]
                    grad[i] = (j_plus - j_minus) / denom

                gnorm = float(np.linalg.norm(grad))
                if gnorm < 1e-6:
                    rec = dict(cur)
                    rec["iter"] = m
                    rec["grad_norm"] = gnorm
                    rec["step_eta"] = 0.0
                    history.append(rec)
                    continue

                # Normalized descent direction + projected line search (Paper Eq. 25 & Alg. 2)
                direction = grad / gnorm
                accepted = False
                best_cand = cur
                used_eta = 0.0
                for eta in step_candidates:
                    xi_try = np.clip(xi - float(eta) * direction, 0.0, 1.0)
                    if float(np.linalg.norm(xi_try - xi)) < 1e-6:
                        continue
                    cand = self.evaluate_ensemble(xi_try, seeds=train_seeds, executor=ex)
                    if cand["j_total"] < best_cand["j_total"] - 1e-4:
                        best_cand = cand
                        xi = xi_try
                        used_eta = float(eta)
                        accepted = True
                        break

                if not accepted:
                    # Shrink FD nudge slightly near local minimum
                    fd_step_a = max(0.03, 0.85 * fd_step_a)

                cur = dict(best_cand)
                cur["iter"] = m
                cur["grad"] = grad.tolist()
                cur["grad_norm"] = gnorm
                cur["step_eta"] = used_eta
                history.append(cur)

                if verbose:
                    print(
                        f"[m={m:02d}] dtheta={cur['dtheta_deg']:5.2f} deg, kd_esc={cur['kd_esc']:4.2f} (dm_kd={cur['dm_kd']:4.2f}) | "
                        f"J={cur['j_total']:6.3f} (stab={cur['j_stability']:5.2f}, "
                        f"learn={cur['j_learning']:5.2f}, eff={cur['j_effort']:4.2f}) | "
                        f"surv={cur['in_trial_survival_pct']:5.1f}%, learn_drop={cur['probe_learn_drop_pct']:+5.1f}%, "
                        f"slack={cur['slack_zone_pct']:5.1f}%  [eta={used_eta:.2f}]"
                    )

        return {
            "world_trained": self.world,
            "n_particles": self.n_particles,
            "n_outer_iters": n_outer_iters,
            "elapsed_s": float(time.time() - t_start),
            "theta_init": list(theta_init),
            "theta_learned": history[-1]["theta"],
            "dtheta_init_deg": history[0]["dtheta_deg"],
            "dtheta_learned_deg": history[-1]["dtheta_deg"],
            "kd_esc_init": history[0]["kd_esc"],
            "kd_esc_learned": history[-1]["kd_esc"],
            "dm_kd_init": history[0]["dm_kd"],
            "dm_kd_learned": history[-1]["dm_kd"],
            "bs_init": history[0]["kd_esc"],
            "bs_learned": history[-1]["kd_esc"],
            "history": history,
        }

    def run_ghost_circuit_audit(
        self,
        theta_baseline: tuple[float, float],
        theta_learned: tuple[float, float],
        *,
        n_eval_seeds: int = 24,
        eval_base_seed: int = 5000,
    ) -> dict:
        """Paper Section X (Eq. 100): Coherent (Learnable) vs Scrambled (Unlearnable) Audit."""
        eval_seeds = [eval_base_seed + r for r in range(int(n_eval_seeds))]
        xi_base = self.bounds.theta_to_xi(theta_baseline)
        xi_star = self.bounds.theta_to_xi(theta_learned)

        with ProcessPoolExecutor(max_workers=max(1, self.n_workers)) as ex:
            base_learn = self.evaluate_ensemble(
                xi_base,
                seeds=eval_seeds,
                world="learnable",
                record_first_trace=True,
                executor=ex,
            )
            base_unlearn = self.evaluate_ensemble(
                xi_base,
                seeds=eval_seeds,
                world="unlearnable",
                record_first_trace=True,
                executor=ex,
            )
            star_learn = self.evaluate_ensemble(
                xi_star,
                seeds=eval_seeds,
                world="learnable",
                record_first_trace=True,
                executor=ex,
            )
            star_unlearn = self.evaluate_ensemble(
                xi_star,
                seeds=eval_seeds,
                world="unlearnable",
                record_first_trace=True,
                executor=ex,
            )

        # Paper Eq. (100): Ghost Circuit environmental-structure exploitation score
        gamma_base = 0.01 * (
            base_learn["meaningful_success_pct"] - base_unlearn["meaningful_success_pct"]
        )
        gamma_star = 0.01 * (
            star_learn["meaningful_success_pct"] - star_unlearn["meaningful_success_pct"]
        )

        return {
            "n_eval_seeds": int(n_eval_seeds),
            "baseline_learnable": base_learn,
            "baseline_unlearnable": base_unlearn,
            "learned_learnable": star_learn,
            "learned_unlearnable": star_unlearn,
            "gamma_B_baseline": float(gamma_base),
            "gamma_B_learned": float(gamma_star),
        }
