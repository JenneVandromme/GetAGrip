"""Lightweight stdlib HTTP MJPEG Camera HUD Streamer (works offline in any browser / projector).

Streams live frames from `--camera sim`, `--camera zed`, or `--camera 0` with an optional IPC bus
overlay (current task phase, prompt, and detected object count) on `http://127.0.0.1:8770/stream.mjpg`.

Run:
    uv run python scripts/perception_mjpeg.py --camera sim --port 8770
    uv run python scripts/perception_mjpeg.py --camera 0 --port 8770
"""

from __future__ import annotations

try:
    import _common  # noqa: F401
except ImportError:
    from scripts import _common  # noqa: F401

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from typing import Any

import cv2
import numpy as np

from vision.camera import open_camera
from vision.overlay import detections_to_segments, draw_segments

INDEX_HTML = b"""<!doctype html><html><head><meta charset="utf-8"><title>GetAGrip Camera HUD</title>
<style>body{margin:0;background:#020b12;color:#cdefff;font-family:monospace;display:grid;place-items:center;height:100vh}
img{max-width:98vw;max-height:94vh;border:1px solid #00e5ff;box-shadow:0 0 24px rgba(0,229,255,.35)}</style></head>
<body><img src="/stream.mjpg" alt="GetAGrip HUD Stream"></body></html>"""


class FrameHub:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jpeg: bytes | None = None
        self._seq = 0

    def update(self, bgr: np.ndarray, *, quality: int = 80) -> None:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._seq += 1
            self._cond.notify_all()

    def get_latest(self) -> bytes | None:
        with self._lock:
            return self._jpeg

    def wait_next(self, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes | None]:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._seq, self._jpeg


def draw_bus_overlay(bgr: np.ndarray, state: dict[str, Any]) -> np.ndarray:
    vis = bgr.copy()
    h, w = vis.shape[:2]
    cv2.rectangle(vis, (0, 0), (w, 38), (6, 18, 28), -1)
    phase = str(state.get("phase") or "standby").upper()
    prompt = str(state.get("prompt") or "")
    label = f"GETAGRIP HUD  |  PHASE: {phase}" + (f"  |  {prompt}" if prompt else "")
    cv2.putText(vis, label[:95], (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 229, 255), 2, cv2.LINE_AA)
    return vis


def make_handler(hub: FrameHub):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(INDEX_HTML)))
                self.end_headers()
                self.wfile.write(INDEX_HTML)
                return
            if self.path == "/snapshot.jpg":
                jpg = hub.get_latest()
                if jpg is None:
                    self.send_error(503, "no frame yet")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return
            if self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = 0
                try:
                    while True:
                        seq, jpg = hub.wait_next(seq, timeout=1.0)
                        if jpg is None:
                            continue
                        header = (
                            b"--frame\r\nContent-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode()
                        )
                        self.wfile.write(header + jpg + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            self.send_error(404)

    return _Handler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="sim", help="camera spec ('sim', 'zed', '0', ...)")
    p.add_argument("--port", type=int, default=8770, help="HTTP port (default 8770)")
    p.add_argument("--fps", type=float, default=15.0, help="target capture FPS (default 15)")
    p.add_argument("--quality", type=int, default=80, help="JPEG quality 1..100 (default 80)")
    p.add_argument("--bus", default=None, help="optional IPC bus address for phase/prompt overlay")
    p.add_argument("--seg", choices=("auto", "on", "off"), default="auto",
                   help="draw segmentation masks/labels like zed_live (auto: only for the cheap sim camera)")
    args = p.parse_args()

    hub = FrameHub()
    bus_state: dict[str, Any] = {"phase": "standby", "prompt": f"cam={args.camera}"}
    stop_ev = threading.Event()

    bus = None
    try:
        from ipc.bus import connect_bus

        bus = connect_bus(args.bus, name="mjpeg-hud", auto_start=False, connect_timeout=0.3)
        bus.subscribe("task/state", lambda d: bus_state.update({"phase": d.get("phase", "")}) if isinstance(d, dict) else None)
        bus.subscribe("task/prompt", lambda d: bus_state.update({"prompt": d.get("prompt", "")}) if isinstance(d, dict) else None)
    except Exception:
        bus = None

    cam = open_camera(args.camera)
    live = None
    if args.seg == "on" or (args.seg == "auto" and getattr(cam, "is_fairino_sim", False)):
        try:
            from vision.live import open_live_detector

            live = open_live_detector(cam)
        except Exception as exc:
            print(f"[mjpeg] detection overlay off: {exc}")

    def _capture_loop():
        period = 1.0 / max(args.fps, 1.0)
        while not stop_ev.is_set():
            t0 = time.monotonic()
            try:
                bgr = cam.read()
                if live is not None:
                    depth = cam.read_depth() if hasattr(cam, "read_depth") else None
                    bgr = draw_segments(bgr, detections_to_segments(live.update(bgr, depth, cam.K), bgr.shape[:2]), depth)
                hub.update(draw_bus_overlay(bgr, bus_state), quality=args.quality)
            except Exception:
                time.sleep(0.1)
                continue
            dt = time.monotonic() - t0
            if dt < period:
                stop_ev.wait(period - dt)

    threading.Thread(target=_capture_loop, daemon=True, name="mjpeg-capture").start()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(hub))
    srv.daemon_threads = True
    print(f"[mjpeg] Streaming {args.camera!r} at http://127.0.0.1:{args.port}/stream.mjpg (Ctrl+C to stop)")
    try:
        srv.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\n[mjpeg] Stopping...")
    finally:
        stop_ev.set()
        srv.server_close()
        cam.close()
        if bus is not None:
            bus.close()


if __name__ == "__main__":
    main()
