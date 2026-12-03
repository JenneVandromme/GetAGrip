"""scripts/calibrate_touch.py end to end: a static camera renders the ChArUco board at known poses, a stub robot
"touches" the corner named in each prompt (1.5 mm noise per axis, ~2.6 mm in 3D, like a hand placing a tip), the camera pose must come out."""

import contextlib
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision.calibration import TableCalibration, board_corners_page, charuco_board, fit_rigid

K = np.array([[700.0, 0, 640], [0, 700, 360], [0, 0, 1]])
SIZE = (1280, 720)
PPM, PAD = 1500, 30


def T_of(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def look_at(eye, target):
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross([0, 0, -1.0], z)
    x /= np.linalg.norm(x)
    return T_of(np.stack([x, np.cross(z, x), z], 1), eye)


def test_fit_rigid_recovers_transform():
    rng = np.random.default_rng(0)
    R = cv2.Rodrigues(np.array([0.2, -0.5, 0.9]))[0]
    P = rng.normal(size=(6, 3))
    T, rms = fit_rigid(P, P @ R.T + [0.1, 0.2, 0.3])
    assert rms < 1e-9 and np.allclose(T[:3, :3], R) and np.allclose(T[:3, 3], [0.1, 0.2, 0.3])


def render(T_cam_page):
    """Board seen by the camera. OpenCV board image pixel (u, v) <-> board (x, y) = (u, v) / PPM <-> page (0.10 - y, 0.14 - x)."""
    img = cv2.copyMakeBorder(charuco_board().generateImage((int(0.28 * PPM), int(0.20 * PPM)), marginSize=0),
                             *[PAD] * 4, cv2.BORDER_CONSTANT, value=255)
    hh, ww = img.shape
    src = np.array([[0, 0], [ww, 0], [ww, hh], [0, hh]], np.float32)
    xy = (src - PAD) / PPM
    page = np.c_[0.10 - xy[:, 1], 0.14 - xy[:, 0], np.zeros(4)]
    pc = page @ T_cam_page[:3, :3].T + T_cam_page[:3, 3]
    dst = ((pc @ K.T)[:, :2] / pc[:, 2:]).astype(np.float32)
    out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), SIZE, borderValue=160)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("positions", [1, 2])
def test_touch_calibration_recovers_camera_pose(positions, tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import builtins

    import calibrate_touch as ct

    rng = np.random.default_rng(3)
    T_base_cam = look_at(np.array([0.45, -0.55, 0.55]), np.array([0.45, 0.0, 0.0]))
    boards = [T_of(cv2.Rodrigues(np.array([0, 0, a]))[0], [x, y, 0.004])  # flat on the table, T_base_page
              for a, x, y in [(0.3, 0.40, 0.05), (-0.6, 0.62, -0.12)][:positions]]

    class Cam:
        K, pos = K, 0

        def read(self):
            return render(np.linalg.inv(T_base_cam) @ boards[self.pos])

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    class Robot:
        robot = None
        tcp = np.eye(4)

        def get_tcp_pose(self):
            return self.tcp

    cam, robot = Cam(), Robot()

    def fake_input(prompt=""):
        if "Move the board" in prompt:
            cam.pos += 1
        elif m := re.search(r"on corner (\d+) ", prompt):
            p = np.r_[board_corners_page()[int(m.group(1))], 0.0]
            robot.tcp = T_of(np.eye(3), boards[cam.pos][:3, :3] @ p + boards[cam.pos][:3, 3] + rng.normal(0, 0.0015, 3))
        return ""

    @contextlib.contextmanager
    def fake_connect(*a, **kw):
        yield robot

    monkeypatch.setattr(builtins, "input", fake_input)
    monkeypatch.setattr(ct, "connect", fake_connect)
    monkeypatch.setattr(ct, "open_camera", lambda spec: cam)
    out = tmp_path / "table.json"
    monkeypatch.setattr(sys, "argv", ["calibrate_touch.py", "--positions", str(positions), "--frames", "1", "--out", str(out)])
    ct.main()

    cal = TableCalibration.load(out)
    T = np.array(cal.T_base_cam)
    # what matters: table points seen at a pixel must land where they really are (camera position itself is
    # amplified by its 0.8 m lever arm, so it is not the metric)
    centre = np.mean([b[:2, 3] for b in boards], axis=0)
    spread = 0.15 if positions == 1 else 0.30
    pts = np.c_[centre + rng.uniform(-spread, spread, (200, 2)), np.full(200, 0.004)]  # on the board surface
    pc = (pts - T_base_cam[:3, 3]) @ T_base_cam[:3, :3]
    px = (pc @ K.T)[:, :2] / pc[:, 2:]
    err_mm = np.linalg.norm(cal.pixel_to_table(px) - pts[:, :2], axis=1) * 1000
    print(f"positions={positions}: table error within +-{spread} m of the board(s): mean {err_mm.mean():.1f} mm, "
          f"max {err_mm.max():.1f} mm; camera position off by {np.linalg.norm(T[:3, 3] - T_base_cam[:3, 3]) * 1000:.1f} mm")
    assert err_mm.mean() < 3.0 and err_mm.max() < 6.0
    assert abs(cal.table_z - 0.004) < 0.004
