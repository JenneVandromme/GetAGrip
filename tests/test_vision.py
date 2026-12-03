"""Vision: colour detection, ArUco calibration (sheet + sim render), detection accuracy in sim."""

import json

import cv2
import numpy as np
import pytest


def test_color_detector_on_synthetic_image():
    from vision.detect import ColorDetector

    img = np.full((480, 640, 3), 200, np.uint8)
    box = cv2.boxPoints(((320, 240), (120, 60), 30)).astype(np.int32)
    cv2.fillPoly(img, [box], (30, 30, 220))  # red in BGR
    dets = ColorDetector("red").detect(img)
    assert len(dets) == 1
    d = dets[0]
    assert abs(d.center_px[0] - 320) < 2 and abs(d.center_px[1] - 240) < 2
    assert abs(d.size_px[0] - 120) < 4 and abs(d.size_px[1] - 60) < 4
    assert ColorDetector("green").detect(img) == []


def _render_clear(env):
    import mujoco

    q = env.data.qpos[env.arm_qadr].copy()
    q[0] = np.pi / 2  # arm out of the overhead camera view
    env.data.qpos[env.arm_qadr] = q
    mujoco.mj_forward(env.model, env.data)
    try:
        return env.render("overhead", 1280, 960)[:, :, ::-1].copy()
    except Exception as e:  # no OpenGL (e.g. headless Linux without MUJOCO_GL=egl)
        pytest.skip(f"rendering unavailable: {e}")


def test_sheet_calibration_and_detection_in_sim(tmp_path):
    from sim.env import SimEnv
    from sim.objects import get_object
    from sim.scene import SceneConfig
    from vision.aruco_markers import make_marker_sheet
    from vision.calibration import TableCalibration, calibrate, markers_from_sheet
    from vision.detect import ColorDetector, to_table

    sheet = make_marker_sheet(tmp_path / "sheet.pdf")
    layout = json.loads(sheet.with_suffix(".json").read_text())
    refs = markers_from_sheet(layout, (0.5, 0.0), np.radians(-90))  # sheet top edge away from robot
    cube = get_object("cube")
    cfg = SceneConfig(
        objects=[(cube, (0.62, -0.18, None), 0.4)],
        aruco_markers=[(k, v.center, layout["marker_size_m"]) for k, v in refs.items()],
    )
    env = SimEnv(cfg)
    img = _render_clear(env)
    cal = calibrate(img, refs, use_corners=True, camera_xy=(0.5, 0.0), camera_height=1.0)
    assert cal.n_points == 16 and cal.rms_error_mm < 1.5
    cal.save(tmp_path / "cal.json")
    cal = TableCalibration.load(tmp_path / "cal.json")

    dets = ColorDetector("red").detect(img)
    assert dets, "cube not detected"
    d = to_table(dets[0], cal, height=cube.height)
    true_xy = env.object_pose("obj_cube")[0][:2]
    assert np.linalg.norm(np.array(d.xy) - true_xy) < 0.008
    assert abs(d.width - cube.grasp_width) < 0.006
    env.close()


def test_logger_roundtrip(tmp_path):
    from experiments.logger import ExperimentLogger, load_trials

    log = ExperimentLogger(tmp_path / "t.csv")
    log.log(backend="sim", fingertip="a", object="cube", success=True, params={"force": 20})
    log.log(backend="real", fingertip="b", object="cube", success=False, new_column=3)
    df = load_trials(tmp_path / "t.csv")
    assert list(df["success"]) == [True, False]
    assert df["p_force"].iloc[0] == 20 and "new_column" in df


def test_zed_camera_reads_frame_from_node():
    import io
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from vision.camera import open_camera

    buf = io.BytesIO()
    depth = np.array([[0, 1500]], dtype=np.uint16)
    np.savez(buf, color=np.zeros((1, 2, 3), np.uint8), depth=depth, K=np.eye(3), ts=0.0)
    body = buf.getvalue()

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with open_camera(f"zed:127.0.0.1:{srv.server_port}") as cam:
            assert cam.read().shape == (1, 2, 3)
            d = cam.read_depth()
            assert np.isnan(d[0, 0]) and d[0, 1] == 1.5
            assert cam.K.shape == (3, 3)
    finally:
        srv.shutdown()
