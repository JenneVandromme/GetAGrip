"""vision/hands.py: detector runs on CPU and draws; the ZED-as-USB camera splits side-by-side frames."""

import numpy as np
import pytest

from vision.hands import CONNECTIONS, MODEL_FILE, Hand, draw_hands


def test_draw_hands_marks_the_image():
    img = np.zeros((200, 200, 3), np.uint8)
    pts = np.stack([np.linspace(40, 160, 21), np.linspace(40, 160, 21)], axis=1).astype(np.float32)
    vis = draw_hands(img, [Hand(pts, np.zeros(21), "Left", 0.9, None)])
    assert vis.any() and not img.any()  # draws on a copy
    assert len(CONNECTIONS) == 21


def test_hand_3d_depth_helpers():
    from vision.hands import hand_camera_xyz, pixel_to_camera_3d, sample_depth_m

    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    depth = np.full((480, 640), np.nan, dtype=np.float32)
    depth[238:243, 318:323] = 0.80
    depth[240, 320] = np.nan  # single-pixel hole covered by median patch
    assert abs(sample_depth_m(depth, (320, 240)) - 0.80) < 1e-6
    xyz = pixel_to_camera_3d((420.0, 240.0), np.full((480, 640), 1.0, np.float32), K)
    assert np.allclose(xyz, [0.2, 0.0, 1.0], atol=1e-6)
    pts = np.full((21, 2), 320.0, dtype=np.float32)
    pts[:, 1] = 240.0
    hand = Hand(pts, np.zeros(21, np.float32), "Right", 0.9, None)
    assert np.allclose(hand_camera_xyz(hand, depth, K), [0.0, 0.0, 0.8], atol=1e-5)
    vis = draw_hands(np.zeros((480, 640, 3), np.uint8), [hand], depth=depth, K=K)
    assert vis.any()


def test_detector_on_empty_image_finds_no_hands():
    pytest.importorskip("mediapipe")
    if not MODEL_FILE.exists():
        pytest.skip("hand model not fetched (scripts/fetch_assets.py)")
    from vision.hands import HandDetector

    with HandDetector() as det:
        assert det(np.zeros((480, 640, 3), np.uint8)) == []


def test_zed_uvc_splits_side_by_side(monkeypatch):
    import vision.camera as cam_mod

    frame = np.zeros((720, 2560, 3), np.uint8)
    frame[:, 1280:] = 255  # right half white

    class FakeCap:
        def __init__(self, i):
            self.i = i

        def isOpened(self):
            return True

        def set(self, *a):
            return True

        def read(self):
            return True, frame

        def release(self):
            pass

    monkeypatch.setattr(cam_mod.cv2, "VideoCapture", FakeCap)
    cam = cam_mod.open_camera("zed-uvc")
    left, right = cam.read_pair()
    assert left.shape == right.shape == (720, 1280, 3)
    assert left.max() == 0 and right.min() == 255
    assert cam.read().shape == (720, 1280, 3)
