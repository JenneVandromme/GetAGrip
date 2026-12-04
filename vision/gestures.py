"""Static hand poses from MediaPipe landmarks (vision/hands.py), held still for a moment = one gesture.

Poses: "open_palm" (upright stop sign), "point" (index only), "thumbs_up", "thumbs_down".

    hold = PoseHold()
    for each frame:
        hands = det(img)
        ev = hold.update(hands, t)          # GestureEvent once the pose was held HOLD_TIME s, else None
        hold.pose, hold.progress, hold.hand  # for drawing a progress ring

Finger extension uses MediaPipe's 3D world landmarks when present (robust to hand rotation);
thumb/finger DIRECTION (up/down) uses the image, so the camera must be roughly upright.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOLD_TIME = 0.8  # s the pose must be held ...
MAX_MOVE = 0.6  # ... with the palm moving less than this (hand sizes); moving restarts the hold
DROPOUT = 0.2  # s without the pose that still counts as "held" (detector flicker)
UPRIGHT_DEG = 50  # max angle from image-vertical for "up"/"down"

FINGERS = {"index": (5, 6, 8), "middle": (9, 10, 12), "ring": (13, 14, 16), "pinky": (17, 18, 20)}  # mcp, pip, tip


def _d(p, a, b) -> float:
    return float(np.linalg.norm(p[a] - p[b]))


def finger_states(hand) -> dict[str, str]:
    """'ext' / 'curl' / '?' per finger (+ 'thumb': 'out' / 'in')."""
    p = hand.world if hand.world is not None else hand.points
    out = {}
    for name, (mcp, pip, tip) in FINGERS.items():
        r = _d(p, 0, tip) / max(_d(p, 0, mcp), 1e-6)  # wrist->tip vs wrist->knuckle
        straight = _d(p, 0, tip) > _d(p, 0, pip)
        out[name] = "ext" if r > 1.5 and straight else "curl" if r < 1.25 else "?"
    palm = max(_d(p, 0, 9), 1e-6)
    out["thumb"] = "out" if _d(p, 4, 5) > 0.55 * palm and _d(p, 4, 17) > _d(p, 3, 17) else "in"
    return out


def _angle_from_up(v) -> float:
    """Image-space angle (deg) between vector v and 'up' (image y points down)."""
    n = np.linalg.norm(v)
    return 180.0 if n < 1e-6 else float(np.degrees(np.arccos(np.clip(-v[1] / n, -1, 1))))


def classify_pose(hand, *, extended: bool = False) -> str | None:
    """Classify a single hand landmark set into a static pose.

    Base poses (always enabled): `"open_palm"`, `"thumbs_up"`, `"thumbs_down"`, `"point"`.
    When `extended=True`, also recognizes `"peace"` (index+middle extended) and `"fist"`
    (all four fingers curled, thumb tucked).
    """
    f = finger_states(hand)
    four = [f[k] for k in FINGERS]
    if all(s == "ext" for s in four) and f["thumb"] == "out":
        if _angle_from_up(hand.points[12] - hand.points[9]) < UPRIGHT_DEG:
            return "open_palm"
        return None
    if all(s == "curl" for s in four) and f["thumb"] == "out":
        a = _angle_from_up(hand.points[4] - hand.points[2])
        if a < UPRIGHT_DEG:
            return "thumbs_up"
        if a > 180 - UPRIGHT_DEG:
            return "thumbs_down"
        return None
    if f["index"] == "ext" and all(f[k] == "curl" for k in ("middle", "ring", "pinky")):
        return "point"
    if extended:
        if f["index"] == "ext" and f["middle"] == "ext" and f["ring"] == "curl" and f["pinky"] == "curl":
            if _angle_from_up(hand.points[12] - hand.points[9]) < UPRIGHT_DEG:
                return "peace"
            return None
        if all(s == "curl" for s in four) and f["thumb"] == "in":
            return "fist"
    return None


@dataclass
class GestureEvent:
    pose: str
    t: float
    tip: np.ndarray  # index fingertip, pixels (where a "point" points)
    hand: object


def _palm(points):
    return points[[0, 5, 9, 13, 17]].mean(axis=0)


class PoseHold:
    """Turns per-frame poses into events: same pose, hand still, for HOLD_TIME s -> one event.
    The same pose fires again only after it was released or the hand moved (e.g. pointing elsewhere)."""

    def __init__(self, hold_time: float = HOLD_TIME, dropout: float = DROPOUT, *, extended: bool = False):
        self.hold_time = hold_time
        self.dropout = dropout
        self.extended = bool(extended)
        self.pose: str | None = None
        self.hand = None
        self.progress = 0.0
        self._t0 = self._t_seen = 0.0
        self._start = None
        self._tips: list[np.ndarray] = []
        self._fired = False

    def update(self, hands, t: float) -> GestureEvent | None:
        found = [(classify_pose(h, extended=self.extended), h) for h in hands]
        found = [(p, h) for p, h in found if p]
        poses = {p for p, _ in found}
        if len(poses) != 1:  # nothing, or two hands disagreeing
            if self.pose and t - self._t_seen > self.dropout:
                self.pose, self.hand, self.progress, self._tips = None, None, 0.0, []
            return None
        pose, hand = found[0]
        size = max(float(np.linalg.norm(hand.points[0] - hand.points[9])), 1.0)
        c = _palm(hand.points)
        if pose != self.pose or np.linalg.norm(c - self._start) > MAX_MOVE * size:
            self.pose, self._t0, self._start, self._tips, self._fired = pose, t, c, [], False
        self.hand, self._t_seen = hand, t
        self._tips.append(np.asarray(hand.points[8], dtype=np.float32))
        self.progress = 1.0 if self._fired else min((t - self._t0) / self.hold_time, 1.0)
        if not self._fired and t - self._t0 >= self.hold_time:
            self._fired = True
            tip = np.median(np.stack(self._tips[-5:]), axis=0).astype(np.float32)
            return GestureEvent(pose, t, tip, hand)
        return None
