"""ZED camera node: grabs left image + depth with pyzed and serves the newest frame over HTTP.

GET /frame.npz -> np.load-able archive: color (H,W,3 BGR uint8), depth (H,W uint16, millimetres, 0 = invalid),
                  K (3x3 left-camera intrinsics), ts (capture time, unix seconds).
Client: vision.camera.ZedCamera ("--camera zed:<host>").
"""

import io
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pyzed.sl as sl

PORT = int(os.environ.get("ZED_PORT", "8554"))
RES = getattr(sl.RESOLUTION, os.environ.get("ZED_RES", "HD720"))
DEPTH = getattr(sl.DEPTH_MODE, os.environ.get("ZED_DEPTH", "NEURAL"))

latest = None  # bytes of the newest .npz
lock = threading.Lock()


def grab_loop():
    global latest
    zed = sl.Camera()
    params = sl.InitParameters(camera_resolution=RES, depth_mode=DEPTH, coordinate_units=sl.UNIT.MILLIMETER)
    err = zed.open(params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"ZED open failed: {err}", flush=True)
        os._exit(1)  # SystemExit in a thread would leave the HTTP server up with no frames
    c = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
    K = np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1]])
    img, depth = sl.Mat(), sl.Mat()
    while True:
        if zed.grab() != sl.ERROR_CODE.SUCCESS:
            continue
        zed.retrieve_image(img, sl.VIEW.LEFT)
        zed.retrieve_measure(depth, sl.MEASURE.DEPTH)
        d = np.nan_to_num(depth.get_data(), nan=0.0, posinf=0.0, neginf=0.0)
        buf = io.BytesIO()
        np.savez(buf, color=img.get_data()[:, :, :3], depth=np.clip(d, 0, 65535).astype(np.uint16), K=K, ts=time.time())
        with lock:
            latest = buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        with lock:
            data = latest
        if self.path != "/frame.npz" or data is None:
            self.send_error(404 if self.path != "/frame.npz" else 503)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


threading.Thread(target=grab_loop, daemon=True).start()
print(f"serving /frame.npz on :{PORT}")
ThreadingHTTPServer(("", PORT), Handler).serve_forever()
