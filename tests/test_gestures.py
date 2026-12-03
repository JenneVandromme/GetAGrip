"""Synthetic landmark tracks -> GestureRecognizer (no camera, no MediaPipe)."""

import numpy as np

from vision.gestures import GestureRecognizer
from vision.hands import Hand

W, FPS = 640, 30


def hand(cx, cy, side="Right", size=60.0):
    pts = np.zeros((21, 2), np.float32)
    pts[:] = (cx, cy)
    pts[0] = (cx, cy + size / 2)  # wrist
    pts[9] = (cx, cy - size / 2)  # middle knuckle -> hand size = size
    pts[8] = (cx, cy - size)  # index tip
    return Hand(pts, np.zeros(21, np.float32), side, 1.0, None)


def run(frames):
    rec, out = GestureRecognizer(), []
    for i, hands in enumerate(frames):
        out += rec.update(hands, i / FPS, W)
    return out


def test_clap():
    frames = [[hand(320 - d, 240, "Left"), hand(320 + d, 240)] for d in [150] * 5 + list(range(150, 10, -20)) + [10] * 5]
    assert run(frames) == ["clap"]


def test_triple_tap():
    ys = [240] * 5 + [240, 255, 270, 255, 240] * 3 + [240] * 5
    assert run([[hand(320, y)] for y in ys]) == ["triple_tap"]


def test_double_tap_is_nothing():
    ys = [240] * 5 + [240, 255, 270, 255, 240] * 2 + [240] * 40
    assert run([[hand(320, y)] for y in ys]) == []


def test_wave_left_to_right():
    xs = list(np.linspace(100, 500, 15)) + [500] * 5
    assert run([[hand(x, 240)] for x in xs]) == ["wave_left_to_right"]
