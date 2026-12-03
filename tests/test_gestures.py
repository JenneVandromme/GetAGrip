"""Synthetic hands -> pose classifier, hold filter and gesture dialogue (no camera, no MediaPipe)."""

import numpy as np

from tasks.gesture_flow import GestureFlow
from vision.gestures import PoseHold, classify_pose
from vision.hands import Hand

MCP = {5: (-0.3, -1.0), 9: (0.0, -1.0), 13: (0.25, -0.95), 17: (0.45, -0.85)}


def make_hand(ext=(), thumb="out", rot_deg=0.0, at=(320, 240), scale=80.0):
    """Canonical upright hand (wrist at origin, fingers up = -y), unit palm; ext = extended fingers by mcp id."""
    p = np.zeros((21, 2))
    for m, (x, y) in MCP.items():
        base = np.array([x, y])
        steps = [(0, -0.4), (0, -0.65), (0, -0.85)] if m in ext else [(0, -0.3), (0, -0.15), (0, 0.15)]
        p[m] = base
        for k, s in enumerate(steps, 1):
            p[m + k] = base + s
    p[1], p[2] = (-0.35, -0.25), (-0.6, -0.45)
    p[3], p[4] = ((-0.85, -0.55), (-1.1, -0.6)) if thumb == "out" else ((-0.4, -0.6), (-0.1, -0.7))
    a = np.radians(rot_deg)  # rotate in the image (positive = clockwise on screen)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = (p @ R.T) * scale + at
    return Hand(pts.astype(np.float32), np.zeros(21, np.float32), "Right", 1.0, None)


def test_poses():
    assert classify_pose(make_hand(ext=(5, 9, 13, 17))) == "open_palm"
    assert classify_pose(make_hand(ext=(5,), thumb="in")) == "point"
    assert classify_pose(make_hand(rot_deg=90)) == "thumbs_up"  # thumb (pointing -x) turned to -y
    assert classify_pose(make_hand(rot_deg=-90)) == "thumbs_down"
    assert classify_pose(make_hand(thumb="in")) is None  # fist
    assert classify_pose(make_hand(ext=(5, 9))) is None  # peace sign


def held(hold, hand, t0, secs, fps=30):
    evs = [hold.update([hand] if hand else [], t0 + i / fps) for i in range(int(secs * fps))]
    return [e.pose for e in evs if e]


def test_hold_needs_time_and_fires_once():
    h = PoseHold()
    up = make_hand(rot_deg=90)
    assert held(h, up, 0.0, 0.5) == []
    assert held(h, up, 0.5, 2.0) == ["thumbs_up"]
    assert held(h, None, 2.5, 0.5) == []
    assert held(h, up, 3.0, 1.0) == ["thumbs_up"]


def test_dialogue_move_item():
    f, h, t = GestureFlow(), PoseHold(), 0.0
    out = []
    for hand, secs in [(make_hand(ext=(5, 9, 13, 17)), 1), (None, 0.5),
                       (make_hand(ext=(5,), thumb="in", at=(100, 300)), 1),
                       (make_hand(ext=(5,), thumb="in", at=(500, 300)), 1), (None, 0.5),
                       (make_hand(rot_deg=90), 1)]:
        for i in range(int(secs * 30)):
            t += 1 / 30
            out += [a[0] for a in f.update(h.update([hand] if hand else [], t), t)]
    assert out == ["nod", "hover", "hover", "move"]
    assert f.state == "busy"


def test_thumbs_up_ignored_when_idle():
    f, h = GestureFlow(), PoseHold()
    acts = [f.update(h.update([make_hand(rot_deg=90)], i / 30), i / 30) for i in range(60)]
    assert not any(acts) and f.state == "idle"


def test_pose_hold_smooths_pointing_tip():
    h = PoseHold(hold_time=0.2)
    dxs = [0.0, 4.0, -2.0, 1.0, 50.0, 2.0]  # 6 frames at 0.04 s -> fires at t=0.20
    ev = None
    base_tip = make_hand(ext=(5,), thumb="in", at=(100, 300)).points[8].copy()
    for i, dx in enumerate(dxs):
        hand = make_hand(ext=(5,), thumb="in", at=(100, 300))
        hand.points[8, 0] = base_tip[0] + dx
        ev = h.update([hand], i * 0.04) or ev
    assert ev is not None
    # Median of last 5 dx values [4, -2, 1, 50, 2] = 2.0, ignoring the 50 px outlier
    assert np.allclose(ev.tip, [base_tip[0] + 2.0, base_tip[1]])
