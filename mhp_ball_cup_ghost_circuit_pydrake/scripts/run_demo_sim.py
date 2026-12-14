#!/usr/bin/env python3
"""Run CAD-to-PyDrake cable audit + Untuned vs Tuned closed-loop ball-cup demo."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pydrake.all import StartMeshcat

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from ball_cup_plant import build_mhp_ball_cup_plant, set_closed_loop_state
from ball_cup_plant.demo_rollout import (
    DemoPassSpec,
    DemoRolloutRunner,
    MhpRBFFeedforward,
)
from mhp_cable import (
    build_lower_cable_config,
    build_upper_cable_config,
    cad_aligned_kinematics,
    compute_both_exo_cables,
)
from cable.path_mhp import compute_cable_path
from viz import record_meshcat_demo


def audit_3d_cables_against_cad() -> dict:
    """Verify live PyDrake URDF pulleys/spools match `cad_aligned_kinematics` (< 0.5 mm)."""
    cp, builder = build_mhp_ball_cup_plant(time_step=0.001, with_scene_graph=False)
    diagram = builder.Build()
    ctx = diagram.CreateDefaultContext()
    pctx = cp.plant.GetMyContextFromRoot(ctx)

    upper_arm = cp.plant.GetBodyByName("upper_arm", cp.arm_model)
    lower_arm = cp.plant.GetBodyByName("lower_arm", cp.arm_model)
    gantry = cp.plant.GetBodyByName("cup_gantry", cp.arm_model)

    lo_cfg = build_lower_cable_config()
    up_cfg = build_upper_cable_config()

    # Exact local coordinates in URDF body frames (+0.0235 m upper_arm, -0.0209 m lower_arm)
    # derived directly from `mhp_ball_cup_rail_obj.urdf` visual meshes.
    rp_local_urdf = np.array([0.0883, 0.0179, 0.0864 + 0.0141 + 0.0235], dtype=float)
    lp_local_urdf = np.array([-0.0859, 0.0179, 0.0757 + 0.0141 + 0.0235], dtype=float)
    ds_local_urdf = lo_cfg.physical[1].pos_in_link + np.array([0.0, 0.0, 0.0235], dtype=float)
    es_local_urdf = np.array([0.0, 0.0, 0.0864 - 0.0209], dtype=float)
    er_local_urdf = up_cfg.physical[5].pos_in_link + np.array([0.0, 0.0, -0.0209], dtype=float)

    records = []
    max_cable_err_mm = 0.0
    max_wrist_err_mm = 0.0

    for y_s in (0.02, 0.18, 0.36):
        q_arm = set_closed_loop_state(cp, pctx, y_slider=y_s)
        X_WU = cp.plant.EvalBodyPoseInWorld(pctx, upper_arm)
        X_WL = cp.plant.EvalBodyPoseInWorld(pctx, lower_arm)
        X_WG = cp.plant.EvalBodyPoseInWorld(pctx, gantry)

        kin = cad_aligned_kinematics(q_arm[0], q_arm[1])
        yel, blu = compute_both_exo_cables(kin)
        lo_path = compute_cable_path(lo_cfg, kin, "lower")
        up_path = compute_cable_path(up_cfg, kin, "upper")

        e_rp = float(np.linalg.norm((X_WU @ rp_local_urdf) - yel.pulley_center_w)) * 1000.0
        e_lp = float(np.linalg.norm((X_WU @ lp_local_urdf) - blu.pulley_center_w)) * 1000.0
        e_ds = float(np.linalg.norm((X_WU @ ds_local_urdf) - lo_path.phys_w[1])) * 1000.0
        e_es = float(np.linalg.norm((X_WL @ es_local_urdf) - yel.spool_center_w)) * 1000.0
        e_er = float(np.linalg.norm((X_WL @ er_local_urdf) - up_path.phys_w[5])) * 1000.0
        e_wr = float(np.linalg.norm((X_WL @ cp.p_L_wrist) - (X_WG @ cp.p_G_wrist))) * 1000.0

        max_cable_err_mm = max(max_cable_err_mm, e_rp, e_lp, e_ds, e_es, e_er)
        max_wrist_err_mm = max(max_wrist_err_mm, e_wr)
        records.append({
            "y_slider_m": y_s,
            "drive_spool_err_mm": e_ds,
            "right_pulley_err_mm": e_rp,
            "left_pulley_err_mm": e_lp,
            "exo_spool_err_mm": e_es,
            "elbow_roller_err_mm": e_er,
            "wrist_closure_err_mm": e_wr,
            "ak60_lower_len_mm": float(lo_path.length_m * 1000.0),
            "ak60_upper_len_mm": float(up_path.length_m * 1000.0),
            "dm03_yellow_len_mm": float(yel.length_m * 1000.0),
            "dm04_blue_len_mm": float(blu.length_m * 1000.0),
        })

    assert max_cable_err_mm < 0.5, f"Cable alignment error too large: {max_cable_err_mm:.4f} mm"
    assert max_wrist_err_mm < 1e-4, f"Wrist closure error too large: {max_wrist_err_mm:.4f} mm"
    return {
        "max_cable_alignment_err_mm": max_cable_err_mm,
        "max_wrist_closure_err_mm": max_wrist_err_mm,
        "poses": records,
    }


def make_comparison_figure(untuned_passes: list[dict], tuned_passes: list[dict], out_png: Path) -> None:
    """Create 4-panel scientific comparison figure (Pass 3 traces + Pass 1->3 FEL trend)."""
    u3, t3 = untuned_passes[-1], tuned_passes[-1]
    t_arr = u3["t"]
    in_z = u3["in_zone"] > 0.5
    t_za = float(t_arr[in_z][0]) if np.any(in_z) else 1.2
    t_zb = float(t_arr[in_z][-1]) if np.any(in_z) else 1.7

    fig, axs = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=160)
    plt.subplots_adjust(hspace=0.34, wspace=0.26)

    # Panel 1: +Y rail travel + passive wrist yaw sweep
    ax = axs[0, 0]
    ax.axvspan(t_za, t_zb, color="#f97316", alpha=0.14, label="Solenoid brake zone")
    ax.plot(t_arr, u3["y_des"] * 1000.0, "k--", lw=1.4, label="Ref +Y rail [mm]")
    ax.plot(t_arr, u3["y_slider"] * 1000.0, color="#ef4444", lw=1.8, label="Untuned y_slider")
    ax.plot(t_arr, t3["y_slider"] * 1000.0, color="#0ea5e9", lw=2.0, label="Tuned y_slider")
    ax.set_title("A. +Y Cup-Rail Motion & Passive Wrist Yaw Sweep", fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Rail Slider y [mm]")
    ax_r = ax.twinx()
    ax_r.plot(t_arr, t3["wrist_yaw_deg"], color="#10b981", lw=1.5, ls="-.", label="Wrist yaw [deg]")
    ax_r.set_ylabel("Passive Wrist Yaw [deg]", color="#059669")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)

    # Panel 2: Hanging ball pendulum slosh angle theta_ball(t)
    ax = axs[0, 1]
    ax.axvspan(t_za, t_zb, color="#f97316", alpha=0.14, label="Solenoid brake zone")
    ax.plot(t_arr, u3["ball_deg"], color="#ef4444", lw=1.7, alpha=0.9, label=f"Untuned (peak {u3['peak_ball_deg']:.1f}°)")
    ax.plot(t_arr, t3["ball_deg"], color="#0ea5e9", lw=2.0, label=f"Tuned (peak {t3['peak_ball_deg']:.1f}°)")
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.5)
    ax.set_title("B. Cup-Ball Pendulum Oscillation (Pass 3 after FEL)", fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Ball Angle θ_ball [deg]")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)

    # Panel 3: Damiao DM03 & DM04 Unilateral Coil Spring Tensions
    ax = axs[1, 0]
    ax.axvspan(t_za, t_zb, color="#f97316", alpha=0.14, label="Brake zone")
    ax.plot(t_arr, u3["t03_nm"], color="#dc2626", ls="--", lw=1.4, label="Untuned DM03 (slack drop)")
    ax.plot(t_arr, u3["t04_nm"], color="#fb923c", ls=":", lw=1.4, label="Untuned DM04")
    ax.plot(t_arr, t3["t03_nm"], color="#eab308", lw=2.0, label="Tuned DM03 (yellow coil)")
    ax.plot(t_arr, t3["t04_nm"], color="#2563eb", lw=2.0, label="Tuned DM04 (blue coil)")
    ax.axhline(0.0, color="#64748b", lw=0.9)
    ax.set_title("C. Unilateral Damiao Coil Spring Tensions (0 = Slack)", fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Spring Tension [N·m eq.]")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax.grid(alpha=0.25)

    # Panel 4: Pass 1 -> Pass 3 FEL convergence
    ax = axs[1, 1]
    ps = np.arange(1, len(untuned_passes) + 1)
    u_peaks = [p["peak_ball_deg"] for p in untuned_passes]
    t_peaks = [p["peak_ball_deg"] for p in tuned_passes]
    u_rmses = [p["zone_track_rmse_mm"] for p in untuned_passes]
    t_rmses = [p["zone_track_rmse_mm"] for p in tuned_passes]
    w = 0.34
    ax.bar(ps - w / 2, u_peaks, width=w, color="#f87171", label="Untuned Peak θ_ball [deg]")
    ax.bar(ps + w / 2, t_peaks, width=w, color="#38bdf8", label="Tuned Peak θ_ball [deg]")
    ax2 = ax.twinx()
    ax2.plot(ps, u_rmses, "o--", color="#b91c1c", lw=1.6, label="Untuned Zone RMSE [mm]")
    ax2.plot(ps, t_rmses, "s-", color="#0369a1", lw=1.8, label="Tuned Zone RMSE [mm]")
    ax.set_xticks(ps)
    ax.set_xticklabels([f"Pass {i}" for i in ps])
    ax.set_title("D. FEL Multi-Pass Progress (Slosh & Brake Tracking)", fontweight="bold")
    ax.set_ylabel("Peak Ball Slosh [deg]")
    ax2.set_ylabel("Brake-Zone Error RMSE [mm]")
    ax.legend(loc="upper left", fontsize=8.0)
    ax2.legend(loc="upper right", fontsize=8.0)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "SolidCraft Open-Tree URDF + PyDrake Passive-Wrist Closed-Loop Cup-Ball Demo",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def write_dashboard_html(metrics: dict, out_html: Path) -> None:
    _ = metrics
    ui_src = PKG_ROOT / "viz" / "studio_ui.html"
    if ui_src.is_file():
        shutil.copyfile(ui_src, out_html)
        return
    raise FileNotFoundError(f"Missing studio frontend: {ui_src}")


def main() -> int:
    out_dir = PKG_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/4 Running 3D CAD-to-PyDrake Cable & Wrist Alignment Audit...")
    cable_audit = audit_3d_cables_against_cad()
    print(
        f"    PASS: max cable/pulley error = {cable_audit['max_cable_alignment_err_mm']:.4f} mm, "
        f"max wrist closure error = {cable_audit['max_wrist_closure_err_mm']:.2e} mm"
    )
    for row in cable_audit["poses"]:
        print(
            f"      y={row['y_slider_m']:.2f}m | exo_spool_err={row['exo_spool_err_mm']:.4f}mm | "
            f"right_pul_err={row['right_pulley_err_mm']:.4f}mm | dm03_L={row['dm03_yellow_len_mm']:.1f}mm"
        )

    runner = DemoRolloutRunner(dt=0.002)

    def run_3pass(label: str, dtheta_deg: float, kd_esc: float, dm_kd: float) -> list[dict]:
        ff = MhpRBFFeedforward()
        passes = []
        for p in range(3):
            spec = DemoPassSpec(
                dtheta_rad=float(np.deg2rad(dtheta_deg)),
                kd_esc_nm_s_per_rad=float(kd_esc),
                dm_kd_nm_s_per_rad=float(dm_kd),
                seed=100 + p,
            )
            log = runner.run_pass(spec, ff_model=ff)
            ff.learn_from_pass(log)
            passes.append(log)
            print(
                f"    [{label} Pass {p+1}] peak_ball={log['peak_ball_deg']:.2f} deg | "
                f"zone_slack={log['zone_slack_frac']*100:.1f}% | "
                f"zone_rmse={log['zone_track_rmse_mm']:.2f} mm | "
                f"wrist_err={log['max_wrist_err_mm']:.2e} mm | "
                f"peak_DM={log['max_dm_tau_nm']:.2f} Nm | peak_AK={log['max_ak_tau_nm']:.2f} Nm"
            )
        return passes

    print("2/4 Simulating Untuned vs Tuned 3-Pass Closed-Loop Rollouts...")
    untuned_passes = run_3pass("Untuned", dtheta_deg=0.55, kd_esc=0.08, dm_kd=0.20)
    tuned_passes = run_3pass("Tuned  ", dtheta_deg=4.50, kd_esc=0.80, dm_kd=1.50)

    make_comparison_figure(untuned_passes, tuned_passes, out_dir / "demo_comparison.png")

    print("3/4 Recording Interactive 3D Meshcat Visualizations...")
    mc_u = StartMeshcat()
    u_spec = DemoPassSpec(dtheta_rad=float(np.deg2rad(0.55)), kd_esc_nm_s_per_rad=0.08, dm_kd_nm_s_per_rad=0.20, seed=100)
    record_meshcat_demo(mc_u, u_spec, n_passes=3, save_static_html=out_dir / "demo_untuned_3d.html")

    mc_t = StartMeshcat()
    t_spec = DemoPassSpec(dtheta_rad=float(np.deg2rad(4.50)), kd_esc_nm_s_per_rad=0.80, dm_kd_nm_s_per_rad=1.50, seed=100)
    record_meshcat_demo(mc_t, t_spec, n_passes=3, save_static_html=out_dir / "demo_tuned_3d.html")

    metrics = {
        "cable_audit": cable_audit,
        "wrist_yaw_sweep_deg": float(np.ptp(tuned_passes[-1]["wrist_yaw_deg"])),
        "untuned": {
            "dtheta_deg": 0.55,
            "kd_esc": 0.08,
            "dm_kd": 0.20,
            "max_wrist_err_mm": max(p["max_wrist_err_mm"] for p in untuned_passes),
            "passes": [
                {
                    "pass": i + 1,
                    "peak_ball_deg": p["peak_ball_deg"],
                    "zone_slack_frac": p["zone_slack_frac"],
                    "zone_track_rmse_mm": p["zone_track_rmse_mm"],
                    "max_dm_tau_nm": p["max_dm_tau_nm"],
                    "max_ak_tau_nm": p["max_ak_tau_nm"],
                }
                for i, p in enumerate(untuned_passes)
            ],
        },
        "tuned": {
            "dtheta_deg": 4.50,
            "kd_esc": 0.80,
            "dm_kd": 1.50,
            "max_wrist_err_mm": max(p["max_wrist_err_mm"] for p in tuned_passes),
            "passes": [
                {
                    "pass": i + 1,
                    "peak_ball_deg": p["peak_ball_deg"],
                    "zone_slack_frac": p["zone_slack_frac"],
                    "zone_track_rmse_mm": p["zone_track_rmse_mm"],
                    "max_dm_tau_nm": p["max_dm_tau_nm"],
                    "max_ak_tau_nm": p["max_ak_tau_nm"],
                }
                for i, p in enumerate(tuned_passes)
            ],
        },
    }
    (out_dir / "demo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_dashboard_html(metrics, out_dir / "index.html")
    print(f"4/4 Saved all outputs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
