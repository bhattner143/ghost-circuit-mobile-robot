#!/usr/bin/env python3
"""Live 3D PyDrake Meshcat Web HTTP Visualizer for MHP-Exo + Cup-Ball-Rail Brake.

Starts a live Meshcat HTTP server (prints URL, e.g. http://127.0.0.1:7000) and
animates the latest SolidCraft v3 MHP manipulator with:
  - Unilateral Damiao DM03/DM04 series-spring cables (steel-blue slack -> gold/red taut)
  - Rigid AK60 elbow drive cables (NO spring in the AK60 elbow)
  - Translucent golden 3D cup (`cup.obj`), swinging red ball, and solenoid rubber brake.

Usage:
  /opt/anaconda3/envs/pydrake_sfil/bin/python scripts/viz_meshcat_3d.py --preset learned
  /opt/anaconda3/envs/pydrake_sfil/bin/python scripts/viz_meshcat_3d.py --preset untuned
  /opt/anaconda3/envs/pydrake_sfil/bin/python scripts/viz_meshcat_3d.py --dtheta-deg 5.5 --bs 2.0 --export-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import numpy as np
from pydrake.all import Meshcat, MeshcatParams, StartMeshcat

from viz.meshcat_3d import run_meshcat_episode


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--preset",
        choices=["learned", "untuned", "custom"],
        default="learned",
        help="Load learned theta* or untuned theta_0 from outputs/fpk_mhp_results.json.",
    )
    p.add_argument("--dtheta-deg", type=float, default=5.4, help="DM pretension [deg].")
    p.add_argument(
        "--kd-esc",
        "--bs",
        dest="kd_esc",
        type=float,
        default=1.4,
        help="AK60 onboard ESC MIT damping kd_esc [N*m*s/rad] (also pairs DM MIT kd).",
    )
    p.add_argument("--world", choices=["learnable", "unlearnable"], default="learnable")
    p.add_argument("--passes", type=int, default=5)
    p.add_argument("--seed", type=int, default=5000)
    p.add_argument("--port", type=int, default=None, help="Optional fixed HTTP port (e.g. 7007).")
    p.add_argument("--realtime", type=float, default=1.0, help="Playback speed (0 = max speed).")
    p.add_argument("--no-cables", action="store_true")
    p.add_argument("--save-html", type=str, default=None, help="Optional output static 3D HTML path.")
    p.add_argument(
        "--hold-server",
        action="store_true",
        help="Keep live Meshcat HTTP server open after animation finishes.",
    )
    args = p.parse_args()

    dth_deg = float(args.dtheta_deg)
    kd_esc_val = float(args.kd_esc)
    res_json = PKG_ROOT / "outputs" / "fpk_mhp_results.json"
    if args.preset in ("learned", "untuned") and res_json.is_file():
        res = json.loads(res_json.read_text(encoding="utf-8"))
        tr = res["train_2d"]
        if args.preset == "learned":
            dth_deg = float(tr["dtheta_learned_deg"])
            kd_esc_val = float(tr.get("kd_esc_learned", tr["bs_learned"]))
        else:
            dth_deg = float(tr["dtheta_init_deg"])
            kd_esc_val = float(tr.get("kd_esc_init", tr["bs_init"]))

    if args.port is not None:
        meshcat = Meshcat(MeshcatParams(port=int(args.port)))
    else:
        meshcat = StartMeshcat()

    print(f"Meshcat 3D HTTP URL: {meshcat.web_url()}")
    print(
        f"Running preset={args.preset} | dtheta={dth_deg:.2f} deg, kd_esc={kd_esc_val:.2f} N*m*s/rad | "
        f"world={args.world} | passes={args.passes}"
    )

    html_out = Path(args.save_html) if args.save_html else None
    rt = 0.0 if (html_out is not None and not args.hold_server) else float(args.realtime)
    summaries = run_meshcat_episode(
        meshcat,
        dtheta_rad=float(np.deg2rad(dth_deg)),
        kd_esc=kd_esc_val,
        n_passes=args.passes,
        world=args.world,
        seed=args.seed,
        realtime_rate=rt,
        draw_cables=not args.no_cables,
        save_static_html=html_out,
    )
    for s in summaries:
        print(
            f"  Pass {s['pass']}: peak_ball={s['peak_ball_deg']:5.1f} deg | "
            f"slack={s['slack_pct']:5.1f}% | FEL_updated={s['fel_updated']}"
        )
    if html_out is not None:
        print(f"Saved standalone 3D Meshcat HTML -> {html_out}")

    if args.hold_server:
        print(f"\nLive Meshcat HTTP server active at {meshcat.web_url()} (Ctrl+C to stop)")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
