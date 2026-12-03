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
