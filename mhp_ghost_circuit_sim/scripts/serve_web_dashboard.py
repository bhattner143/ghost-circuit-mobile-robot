#!/usr/bin/env python3
"""Serve the interactive MHP Fokker-Planck Ghost Circuit Web HTTP Dashboard.

Serves `outputs/dashboard/` over HTTP (default http://127.0.0.1:8080) including:
  - Interactive 2D MHP + Cup-Ball-Rail canvas replay
  - Embedded 3D PyDrake Meshcat CAD interactive recordings (Untuned vs Learned)
  - All FPK outer-loop convergence plots and Learnable-vs-Unlearnable audit tables.

Usage:
  /opt/anaconda3/envs/pydrake_sfil/bin/python scripts/serve_web_dashboard.py --port 8080
"""

from __future__ import annotations

import argparse
import functools
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from viz.dashboard_builder import build_web_dashboard


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild outputs/dashboard/index.html from outputs/fpk_mhp_results.json first.",
    )
    args = p.parse_args()

    res_json = PKG_ROOT / "outputs" / "fpk_mhp_results.json"
    dash_dir = PKG_ROOT / "outputs" / "dashboard"
    if args.rebuild or not (dash_dir / "index.html").is_file():
        if not res_json.is_file():
            print(
                f"Error: {res_json} not found. Run scripts/run_fpk_mhp_experiment.py first.",
                file=sys.stderr,
            )
            return 1
        build_web_dashboard(res_json, dash_dir)

    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(dash_dir))
    server = ThreadingHTTPServer((args.host, int(args.port)), handler)
    url = f"http://{args.host}:{args.port}/index.html"
    print(f"Serving MHP Ghost Circuit Web Dashboard at: {url}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down HTTP server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
