#!/usr/bin/env python3
"""Live Interactive 3D Robotics Studio HTTP + PyDrake/Meshcat Server."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from viz.interactive_studio import InteractiveStudioEngine


def make_handler(studio: InteractiveStudioEngine, ui_html: Path, out_dir: Path):
    class StudioHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(out_dir), **kwargs)

        def log_message(self, format: str, *args) -> None:
            pass

        def _send_json(self, code: int, data: Any) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path).path
            if parsed in ("/", "/index.html"):
                body = ui_html.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed == "/api/state":
                self._send_json(200, studio.get_state())
                return
            super().do_GET()

        def do_POST(self) -> None:
            parsed = urlparse(self.path).path
            if parsed != "/api/control":
                self._send_json(404, {"error": f"Unknown endpoint {parsed}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Payload must be a JSON object")
                state = studio.enqueue_command(payload)
                self._send_json(200, state)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    return StudioHandler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--meshcat-port", type=int, default=7091)
    args = ap.parse_args()

    out_dir = PKG_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    ui_html = PKG_ROOT / "viz" / "studio_ui.html"
    shutil.copyfile(ui_html, out_dir / "index.html")

    studio = InteractiveStudioEngine(meshcat_port=args.meshcat_port)
    handler = make_handler(studio, ui_html, out_dir)
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((args.host, int(args.port)), handler)
    http_thread = threading.Thread(
        target=server.serve_forever, name="studio-http-server", daemon=True
    )
    http_thread.start()

    print(
        f"Serving MHP Interactive 3D Robotics Studio at http://{args.host}:{args.port}/index.html "
        f"(Meshcat at {studio.meshcat_url})",
        flush=True,
    )
    try:
        # Drake Meshcat requires all calls on the thread that created Meshcat (main thread)
        studio.run_forever()
    except KeyboardInterrupt:
        pass
    finally:
        studio.stop()
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
