"""Hand gestures from MediaPipe landmarks (vision/hands.py): clap, triple tap, wave left->right / right->left.

    rec = GestureRecognizer()
    for each frame:
        hands = det(img)
        for g in rec.update(hands, time.perf_counter(), img.shape[1]):
            print(g)            # "clap" | "triple_tap" | "wave_left_to_right" | "wave_right_to_left"

Pure 2D heuristics on landmark motion, distances normalised by the hand size (wrist -> middle knuckle),
so it works at any distance from the camera. "Left/right" is in IMAGE coordinates: feed a mirrored
(selfie) image if the camera faces you, then image left->right = your left->right.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field

import numpy as np

# --- tuning -----------------------------------------------------------------------------------------
CLAP_OPEN = 2.0  # hands this far apart (in hand sizes) ...
CLAP_CLOSE = 1.0  # ... then this close within CLAP_WINDOW s = clap
CLAP_WINDOW = 0.8
TWO_HAND_HOLDOFF = 0.5  # s after two hands were visible: no tap/wave (clapping hands move a lot)
TAP_AMPLITUDE = 0.2  # down+up movement of the index tip, in hand sizes
TAP_MAX_TIME = 0.8  # s: down + rebound must be quicker than this
TAP_GAP = 0.8  # s: max time between taps of one triple tap
WAVE_DIST = 0.30  # fraction of the image width the palm must travel ...
WAVE_TIME = 0.9  # ... within this many seconds
WAVE_COOLDOWN = 0.8  # s after a wave (ignores the return swing)


def hand_size(points: np.ndarray) -> float:
    return max(float(np.linalg.norm(points[0] - points[9])), 1.0)


def palm(points: np.ndarray) -> np.ndarray:
    return points[[0, 5, 9, 13, 17]].mean(axis=0)


@dataclass
class _TapState:
    phase: str = "up"  # "up": waiting for a downward stroke; "down": in it, waiting for the rebound
    lo: float = np.inf  # highest point (smallest y) since the last bottom
    bottom: float = -np.inf
    t_down: float = 0.0
    x_down: float = 0.0
    taps: list[float] = field(default_factory=list)


class GestureRecognizer:
    def __init__(self):
        self._dist = collections.deque()  # (t, hand distance in hand sizes) while 2 hands are seen
        self._clap_armed = True
        self._t_two = -np.inf  # last time two hands were visible
        self._taps: dict[str, _TapState] = {}
        self._track: dict[str, collections.deque] = {}  # side -> (t, x/W, y px, size px)
        self._t_wave = -np.inf
        self.debug = ""

    def update(self, hands, t: float, width: int) -> list[str]:
        events = []
        if len(hands) >= 2:
            events += self._clap(hands[:2], t)
        else:
            # Overlapping palms often make MediaPipe drop one hand: treat "were close, now one hand" as touching.
            if self._dist and t - self._dist[-1][0] < 0.2 and self._dist[-1][1] < 1.6:
                events += self._clap_dist(0.0, t)
            if t - self._t_two > CLAP_WINDOW:
                self._dist.clear()
        if len(hands) == 1 and t - self._t_two > TWO_HAND_HOLDOFF:
            h = hands[0]
            events += self._tap(h, t)
            events += self._wave(h, t, width)
        else:
            self._track.clear()
        seen = {h.side for h in hands}
        for side in list(self._taps):
            if side not in seen:
                del self._taps[side]
        return events

    # --- clap ----------------------------------------------------------------------------------------
    def _clap(self, hands, t):
        self._t_two = t
        a, b = hands
        d = float(np.linalg.norm(palm(a.points) - palm(b.points))) / (0.5 * (hand_size(a.points) + hand_size(b.points)))
        self.debug = f"hands {d:.1f} apart"
        return self._clap_dist(d, t)

    def _clap_dist(self, d, t):
        self._dist.append((t, d))
        while self._dist and t - self._dist[0][0] > CLAP_WINDOW:
            self._dist.popleft()
        if d > CLAP_OPEN:
            self._clap_armed = True
        if d < CLAP_CLOSE and self._clap_armed and max(x for _, x in self._dist) > CLAP_OPEN:
            self._clap_armed = False
            return ["clap"]
        return []

    # --- triple tap ----------------------------------------------------------------------------------
    def _tap(self, h, t):
        s = self._taps.setdefault(h.side, _TapState())
        size = hand_size(h.points)
        x, y = h.points[8]  # index fingertip (image y grows downwards)
        amp = TAP_AMPLITUDE * size
        out = []
        if s.phase == "up":
            s.lo = min(s.lo, y)
            if y > s.lo + amp:
                s.phase, s.bottom, s.t_down, s.x_down = "down", y, t, x
        else:
            s.bottom = max(s.bottom, y)
            if y < s.bottom - amp:  # rebound after the lowest point = one tap
                vertical = s.bottom - min(s.lo, y)
                if t - s.t_down < TAP_MAX_TIME and abs(x - s.x_down) < 1.5 * vertical:
                    if s.taps and t - s.taps[-1] > TAP_GAP:
                        s.taps.clear()
                    s.taps.append(t)
                    if len(s.taps) >= 3:
                        s.taps.clear()
                        out.append("triple_tap")
                s.phase, s.lo = "up", y
        if s.taps and t - s.taps[-1] > TAP_GAP:
            s.taps.clear()
        self.debug = f"taps {len(s.taps)}"
        return out

    # --- wave ----------------------------------------------------------------------------------------
    def _wave(self, h, t, width):
        tr = self._track.setdefault(h.side, collections.deque())
        p = palm(h.points)
        tr.append((t, p[0] / width, p[1], hand_size(h.points)))
        while tr and t - tr[0][0] > WAVE_TIME:
            tr.popleft()
        if t - self._t_wave < WAVE_COOLDOWN:
            return []
        _, x1, y1, _ = tr[-1]
        for _, x0, y0, _ in tr:
            dx = x1 - x0
            if abs(dx) >= WAVE_DIST and abs(y1 - y0) < 0.5 * abs(dx) * width:
                self._t_wave = t
                tr.clear()
                return ["wave_left_to_right" if dx > 0 else "wave_right_to_left"]
        return []
