#!/usr/bin/env python3
"""End-to-End Fokker-Planck Ghost Circuit Experiment on Latest MHP + Cup-Rail Brake.

Runs:
  1. 2D Particle-FPK Outer-Loop Synthesis (m = 0..14, N = 8 shared-seed episodes):
     Co-adapts Damiao cable pretension Delta-theta and unilateral cable damping b_s
     from an initially slack, underdamped elbow (0.55 deg, 0.25 N*m*s/rad).
  2. 1D Pretension Landscape Sweep (Delta-theta in [0, 13.5] deg, damped vs undamped b_s=0)
     to verify unilateral slack threshold, constant-stiffness saturation, and effort cost.
  3. Honest Section-10 Control Audit (24 unseen episodes = 120 passes per condition):
     Compares Untuned theta_0 vs Learned theta* in Learnable (Fixed Brake) vs
     Unlearnable (Redrawn Brake pos & sign/amplitude) worlds to compute Gamma_B.
  4. Exports 3 publication-quality PNG figures, 2 standalone 3D PyDrake Meshcat HTML
     scenes (`meshcat_untuned_3d.html`, `meshcat_learned_3d.html`), JSON metrics, and
     the interactive Web HTTP Dashboard (`outputs/dashboard/index.html`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pydrake.all import StartMeshcat

from cup_rail.rollout import THETA_RIM_DEG
from fpk_learner.ghost_circuit_mhp import (
    FpkCostWeights,
    MorphologyBounds,
    ParticleFpkMhpLearner,
    evaluate_single_episode,
)
from viz.dashboard_builder import build_web_dashboard
from viz.meshcat_3d import run_meshcat_episode


def _json_clean(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_clean(v) for v in obj]
    return obj


def sweep_pretension_landscape(
    kd_esc_learned: float,
    weights: FpkCostWeights,
    *,
    n_seeds: int = 10,
    n_workers: int = 6,
) -> dict:
    """Compare hardware MIT software damping (kd_esc*), bench friction only (kd_esc=0), and zero-friction."""
    dth_grid_deg = [0.0, 0.75, 1.5, 2.5, 3.75, 5.0, 6.5, 8.5, 11.0, 13.5]
    seeds = [3000 + r for r in range(n_seeds)]
    damped_rows = []
    friction_only_rows = []
    zero_damp_rows = []

    with ProcessPoolExecutor(max_workers=max(1, n_workers)) as ex:
        for deg in dth_grid_deg:
            rad = float(np.deg2rad(deg))
            p_d = [(rad, float(kd_esc_learned), s, "learnable", weights, False, 0.045, True) for s in seeds]
            p_f = [(rad, 0.0, s, "learnable", weights, False, 0.045, True) for s in seeds]
            p_z = [(rad, 0.0, s, "learnable", weights, False, 0.0, False) for s in seeds]
            res_d = list(ex.map(evaluate_single_episode, p_d))
            res_f = list(ex.map(evaluate_single_episode, p_f))
            res_z = list(ex.map(evaluate_single_episode, p_z))

            def _pack(rs, d_deg, kd_v):
                return {
                    "dtheta_deg": d_deg,
                    "kd_esc": kd_v,
                    "j_total": float(np.mean([r["j_total"] for r in rs])),
                    "j_stability": float(np.mean([r["j_stability"] for r in rs])),
                    "j_learning": float(np.mean([r["j_learning"] for r in rs])),
                    "j_effort": float(np.mean([r["j_effort"] for r in rs])),
                    "pass1_ball_deg": float(np.mean([r["pass1_ball_deg"] for r in rs])),
                    "probe_learn_drop_pct": float(
                        np.mean([r["probe_learn_drop_pct"] for r in rs])
                    ),
                    "in_trial_survival_pct": 100.0
                    * float(np.mean([r["in_trial_survival"] for r in rs])),
                    "slack_zone_pct": float(np.mean([r["slack_zone_pct"] for r in rs])),
                    "mean_cable_effort": float(np.mean([r["mean_cable_effort"] for r in rs])),
                }

            damped_rows.append(_pack(res_d, deg, float(kd_esc_learned)))
            friction_only_rows.append(_pack(res_f, deg, 0.0))
            zero_damp_rows.append(_pack(res_z, deg, 0.0))

    return {
        "damped": damped_rows,
        "friction_only": friction_only_rows,
        "zero_damping": zero_damp_rows,
    }


def plot_fig1_convergence(train_res: dict, audit_res: dict, out_path: Path) -> None:
    hist = train_res["history"]
    ms = [h["iter"] for h in hist]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))
    fig.suptitle(
        "MHP-Exo + Cup-Ball-Rail Brake: Particle-FPK Ghost Circuit Synthesis (Algorithm 2)",
        fontsize=13,
        fontweight="bold",
    )

    # (a) Cost breakdown
    ax = axes[0, 0]
    ax.plot(ms, [h["j_total"] for h in hist], "o-", color="#1e3a8a", lw=2.3, label="Total FPK Cost J(θ_m)")
    ax.plot(ms, [h["j_learning"] for h in hist], "s--", color="#0f766e", lw=1.7, label="Speed-of-Learning Cost")
    ax.plot(ms, [h["j_stability"] for h in hist], "^--", color="#d97706", lw=1.7, label="Stability + Spill Cost")
    ax.plot(ms, [h["j_effort"] for h in hist], "d:", color="#64748b", lw=1.6, label="Cable Tension Effort")
    ax.set_title("(a) Outer-Loop FPK Objective Decomposition")
    ax.set_xlabel("Slow Morphological Update m")
    ax.set_ylabel("Dimensionless Cost")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # (b) Evolved physical knobs
    ax = axes[0, 1]
    ax2 = ax.twinx()
    l1 = ax.plot(
        ms,
        [h["dtheta_deg"] for h in hist],
        "o-",
        color="#2563eb",
        lw=2.2,
        label="DM Pretension Δθ_m [deg]",
    )
    l2 = ax2.plot(
        ms,
        [h["kd_esc"] for h in hist],
        "s-",
        color="#dc2626",
        lw=2.0,
        label="Onboard ESC MIT Damping kd_esc [N·m·s/rad]",
    )
    ax.set_title("(b) Co-Adapted DM Pretension & Onboard MIT Damping")
    ax.set_xlabel("Slow Morphological Update m")
    ax.set_ylabel("Pretension Wrap Δθ [deg]", color="#2563eb")
    ax2.set_ylabel("Onboard ESC MIT kd_esc [N·m·s/rad]", color="#dc2626")
    ax.grid(True, alpha=0.3)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5)

    # (c) Slack elimination & cup survival
    ax = axes[1, 0]
    ax.plot(
        ms,
        [h["slack_zone_pct"] for h in hist],
        "o-",
        color="#7c3aed",
        lw=2.2,
        label="Brake-Zone Cable Slack [%]",
    )
    ax.plot(
        ms,
        [h["in_trial_survival_pct"] for h in hist],
        "s-",
        color="#16a34a",
        lw=2.2,
        label="In-Trial Cup Survival (No Ball Spill) [%]",
    )
    ax.plot(
        ms,
        [h["probe_learn_drop_pct"] for h in hist],
        "^-.",
        color="#0284c7",
        lw=1.9,
        label="Arm-Alone Probe Residual Drop [%]",
    )
    ax.set_title("(c) Unilateral Slack Elimination Unlocks Survival & Fast Learning")
    ax.set_xlabel("Slow Morphological Update m")
    ax.set_ylabel("Percentage [%]")
    ax.set_ylim(-5, 106)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # (d) Within-episode FEL residual curves (unseen audit)
    ax = axes[1, 1]
    bl = audit_res["baseline_learnable"]
    sl = audit_res["learned_learnable"]
    su = audit_res["learned_unlearnable"]
    passes = np.arange(1, len(sl["mean_res_curve"]) + 1)
    ax.plot(passes, bl["mean_res_curve"], "o--", color="#ef4444", lw=2.0, label=f"Untuned θ_0 (Learnable, Δθ={bl['dtheta_deg']:.1f}°)")
    ax.plot(passes, sl["mean_res_curve"], "o-", color="#16a34a", lw=2.4, label=f"FPK Learned θ* (Learnable, Δθ*={sl['dtheta_deg']:.1f}°)")
    ax.plot(passes, su["mean_res_curve"], "s:", color="#64748b", lw=2.0, label="FPK Learned θ* (Unlearnable Redrawn Brake)")
    ax.set_title("(d) Within-Episode FEL Brake Learning Curve (24 Unseen Episodes)")
    ax.set_xlabel("Fast Reaching Pass k Through Solenoid Brake")
    ax.set_ylabel("In-Zone Voluntary PD Residual RMS [N·m]")
    ax.set_xticks(passes)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_fig2_landscape(sweep: dict, dtheta_star_deg: float, out_path: Path) -> None:
    d_rows = sweep["damped"]
    f_rows = sweep["friction_only"]
    z_rows = sweep["zero_damping"]
    xs = [r["dtheta_deg"] for r in d_rows]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6))
    fig.suptitle(
        "Hardware Mechanism: Pure Steel Springs + Rig Friction + Onboard MIT Software Damping",
        fontsize=12.5,
        fontweight="bold",
    )

    # (a) Total FPK cost: software MIT damping vs friction-only vs undamped/frictionless
    ax = axes[0]
    ax.plot(xs, [r["j_total"] for r in d_rows], "o-", color="#1d4ed8", lw=2.3, label="Hardware SW Damping (kd_esc* + Rig Friction)")
    ax.plot(xs, [r["j_total"] for r in f_rows], "^-.", color="#d97706", lw=1.9, label="Bench Rig Friction Only (kd_esc = 0)")
    ax.plot(xs, [r["j_total"] for r in z_rows], "s--", color="#dc2626", lw=1.8, label="Zero Friction & Zero Damping")
    ax.axvline(dtheta_star_deg, color="#16a34a", ls=":", lw=1.9, label=f"FPK Learned Δθ* = {dtheta_star_deg:.1f}°")
    ax.set_title("(a) FPK Cost J(Δθ): MIT Software Damping vs. Friction-Only")
    ax.set_xlabel("DM Antagonistic Pretension Δθ [deg]")
    ax.set_ylabel("Total Cost J(Δθ)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8)

    # (b) Slack % & Pass-1 Ball Angle
    ax = axes[1]
    ax2 = ax.twinx()
    l1 = ax.plot(xs, [r["slack_zone_pct"] for r in d_rows], "o-", color="#7c3aed", lw=2.2, label="Brake-Zone Slack [%]")
    l2 = ax2.plot(xs, [r["pass1_ball_deg"] for r in d_rows], "s-", color="#ea580c", lw=2.2, label="Pass-1 Peak Ball Angle [deg]")
    l3 = ax2.axhline(THETA_RIM_DEG, color="#dc2626", ls=":", lw=1.5, label=f"Cup Spill Rim ({THETA_RIM_DEG:.0f}°)")
    ax.axvline(dtheta_star_deg, color="#16a34a", ls="-.", lw=1.6)
    ax.set_title("(b) Slack Cutoff & Stiffness Saturation Above Δθ_crit")
    ax.set_xlabel("DM Antagonistic Pretension Δθ [deg]")
    ax.set_ylabel("Unilateral Cable Slack [%]", color="#7c3aed")
    ax2.set_ylabel("Peak Pendulum Angle [deg]", color="#ea580c")
    ax.grid(True, alpha=0.3)
    lines = l1 + l2 + [l3]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8.0)

    # (c) Learning Drop vs Cable Tension Effort
    ax = axes[2]
    ax2 = ax.twinx()
    l1 = ax.plot(xs, [r["probe_learn_drop_pct"] for r in d_rows], "o-", color="#0f766e", lw=2.2, label="Arm-Alone FEL Learning Drop [%]")
    l2 = ax2.plot(xs, [r["mean_cable_effort"] for r in d_rows], "^--", color="#475569", lw=2.0, label="Cable Tension Effort ∫(T03²+T04²)dt")
    ax.axvline(dtheta_star_deg, color="#16a34a", ls="-.", lw=1.6, label=f"Sweet-Spot Δθ* = {dtheta_star_deg:.1f}°")
    ax.set_title("(c) Learning Speed Plateaus While Effort Grows ~ Δθ²")
    ax.set_xlabel("DM Antagonistic Pretension Δθ [deg]")
    ax.set_ylabel("Retained Learning Error Drop [%]", color="#0f766e")
    ax2.set_ylabel("Cable Tension Effort [N²·m²·s]", color="#475569")
    ax.grid(True, alpha=0.3)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.0)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_fig3_audit(audit_res: dict, out_path: Path) -> None:
    bl = audit_res["baseline_learnable"]
    bu = audit_res["baseline_unlearnable"]
    sl = audit_res["learned_learnable"]
    su = audit_res["learned_unlearnable"]

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7))
    fig.suptitle(
        "Section-10 Honest Ghost Circuit Control Test: Fixed Brake (Learnable) vs. Redrawn Brake (Unlearnable)",
        fontsize=12.2,
        fontweight="bold",
    )

    # (a) Grouped bar chart: Survival vs Retained Learning Drop
    ax = axes[0]
    labels = ["Untuned θ_0\n(Learnable)", "Untuned θ_0\n(Unlearnable)", "Learned θ*\n(Learnable)", "Learned θ*\n(Unlearnable)"]
    surv = [bl["in_trial_survival_pct"], bu["in_trial_survival_pct"], sl["in_trial_survival_pct"], su["in_trial_survival_pct"]]
    ldrop = [bl["probe_learn_drop_pct"], bu["probe_learn_drop_pct"], sl["probe_learn_drop_pct"], su["probe_learn_drop_pct"]]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, surv, w, color="#2563eb", label="In-Trial Cup Survival [%]")
    ax.bar(x + w / 2, ldrop, w, color="#14b8a6", label="Arm-Alone Learning Drop [%]")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Percentage [%]")
    ax.set_ylim(0, 108)
    ax.set_title("(a) Stability vs. True Retained Learning")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.2)

    # (b) Meaningful Success Pr(B) & Ghost Circuit Score Gamma_B
    ax = axes[1]
    pr_vals = [
        bl["meaningful_success_pct"],
        bu["meaningful_success_pct"],
        sl["meaningful_success_pct"],
        su["meaningful_success_pct"],
    ]
    cols = ["#f87171", "#fca5a5", "#16a34a", "#94a3b8"]
    bars = ax.bar(x, pr_vals, width=0.55, color=cols, edgecolor="#1e293b")
    for b, v in zip(bars, pr_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Meaningful Success Pr(B) [%]")
    ax.set_title(
        f"(b) Ghost Circuit Score Γ_B: {audit_res['gamma_B_baseline']:+.2f} → {audit_res['gamma_B_learned']:+.2f}"
    )
    ax.grid(True, axis="y", alpha=0.3)

    # (c) Sample unseen time traces (Ball angle Pass 1 & Pass 5)
    ax = axes[2]
    tr_b = bl["sample_traces"]
    tr_s = sl["sample_traces"]
    if tr_b and tr_s:
        ax.plot(tr_b[0]["t"], tr_b[0]["ball_deg"], "--", color="#ef4444", lw=1.6, label="Untuned θ_0 (Pass 1 — Spills!)")
        ax.plot(tr_s[0]["t"], tr_s[0]["ball_deg"], "-", color="#2563eb", lw=2.0, label="Learned θ* (Pass 1)")
        ax.plot(tr_s[-1]["t"], tr_s[-1]["ball_deg"], "-", color="#16a34a", lw=2.1, label="Learned θ* (Pass 5 after FEL)")
    ax.axhline(THETA_RIM_DEG, color="#dc2626", ls=":", lw=1.3, label=f"±{THETA_RIM_DEG:.0f}° Cup Spill Rim")
    ax.axhline(-THETA_RIM_DEG, color="#dc2626", ls=":", lw=1.3)
    ax.set_title("(c) Unseen Cup-Ball Angle Trace θ_ball(t)")
    ax.set_xlabel("Time Within Reaching Pass t [s]")
    ax.set_ylabel("Ball Pendulum Angle [deg]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--particles", type=int, default=8, help="CRN episodes N per FPK step.")
    p.add_argument("--iters", type=int, default=12, help="Outer FPK design iterations M.")
    p.add_argument("--eval-seeds", type=int, default=24, help="Unseen validation episodes.")
    p.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 1)))
    p.add_argument("--skip-meshcat-html", action="store_true")
    args = p.parse_args()

    out_dir = PKG_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    bounds = MorphologyBounds(tune_damping=True)
    weights = FpkCostWeights()
    learner = ParticleFpkMhpLearner(
        bounds=bounds,
        weights=weights,
        n_particles=args.particles,
        world="learnable",
        base_seed=1000,
        n_workers=args.workers,
    )

    theta_init = (float(np.deg2rad(0.55)), 0.08)
    print("=== Stage 1: Running 2D Particle-FPK Outer-Loop Synthesis (Pure Hardware Springs + ESC/DM MIT Damping) ===")
    train_2d = learner.run_outer_loop(
        theta_init=theta_init,
        n_outer_iters=args.iters,
        verbose=True,
    )

    theta_learned = tuple(train_2d["theta_learned"])
    print("\n=== Stage 2: Running Section-10 Honest Control Audit (24 Unseen Episodes x 4 Conditions) ===")
    audit_2d = learner.run_ghost_circuit_audit(
        theta_baseline=theta_init,
        theta_learned=theta_learned,
        n_eval_seeds=args.eval_seeds,
        eval_base_seed=5000,
    )
    print(
        f"  Untuned  (Learnable vs Unlearnable): Pr(B) = "
        f"{audit_2d['baseline_learnable']['meaningful_success_pct']:.1f}% vs "
        f"{audit_2d['baseline_unlearnable']['meaningful_success_pct']:.1f}% "
        f"-> Gamma_B = {audit_2d['gamma_B_baseline']:+.3f}"
    )
    print(
        f"  Learned* (Learnable vs Unlearnable): Pr(B) = "
        f"{audit_2d['learned_learnable']['meaningful_success_pct']:.1f}% vs "
        f"{audit_2d['learned_unlearnable']['meaningful_success_pct']:.1f}% "
        f"-> Gamma_B = {audit_2d['gamma_B_learned']:+.3f}"
    )
    print(
        f"  Hardware torque check (24-ep Learned*): "
        f"max |DM MIT| = {audit_2d['learned_learnable']['max_dm_tau_nm']:.2f} N·m (limit 7.0), "
        f"max |AK60| = {audit_2d['learned_learnable']['max_ak_tau_nm']:.2f} N·m (limit 9.0/24.0)"
    )

    print("\n=== Stage 3: Sweeping 1D Pretension Landscape (MIT Damping vs Friction-Only vs Zero-Damping) ===")
    sweep = sweep_pretension_landscape(
        kd_esc_learned=float(theta_learned[1]),
        weights=weights,
        n_seeds=10,
        n_workers=args.workers,
    )

    # Also train an unlearnable-world control learner (1D pretension at bs*) to show what
    # FPK chooses when the brake is unlearnable vs learnable!
    print("\n=== Stage 4: Generating Publication Figures & 3D PyDrake Meshcat HTML Exports ===")
    fig1 = out_dir / "fig1_fpk_outer_loop_convergence.png"
    fig2 = out_dir / "fig2_pretension_landscape_and_slack.png"
    fig3 = out_dir / "fig3_learnable_vs_unlearnable_audit.png"
    plot_fig1_convergence(train_2d, audit_2d, fig1)
    plot_fig2_landscape(sweep, float(train_2d["dtheta_learned_deg"]), fig2)
    plot_fig3_audit(audit_2d, fig3)
    print(f"  Saved {fig1.name}, {fig2.name}, {fig3.name}")

    if not args.skip_meshcat_html:
        mc_learned = StartMeshcat()
        run_meshcat_episode(
            mc_learned,
            dtheta_rad=float(theta_learned[0]),
            kd_esc=float(theta_learned[1]),
            n_passes=3,
            world="learnable",
            seed=5000,
            realtime_rate=0.0,
            draw_cables=True,
            save_static_html=out_dir / "meshcat_learned_3d.html",
        )
        mc_untuned = StartMeshcat()
        run_meshcat_episode(
            mc_untuned,
            dtheta_rad=float(theta_init[0]),
            kd_esc=float(theta_init[1]),
            n_passes=3,
            world="learnable",
            seed=5000,
            realtime_rate=0.0,
            draw_cables=True,
            save_static_html=out_dir / "meshcat_untuned_3d.html",
        )
        print("  Saved meshcat_learned_3d.html & meshcat_untuned_3d.html")

    full_results = _json_clean(
        {
            "train_2d": train_2d,
            "audit_2d": audit_2d,
            "pretension_sweep": sweep,
        }
    )
    res_json = out_dir / "fpk_mhp_results.json"
    res_json.write_text(json.dumps(full_results, indent=2), encoding="utf-8")
    dash_index = build_web_dashboard(res_json, out_dir / "dashboard")
    print(f"  Built interactive Web HTTP Dashboard -> {dash_index}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
