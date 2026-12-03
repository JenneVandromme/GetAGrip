"""Handshake detection from the arm's own TCP position while it is in drag mode (no camera needed).

    det = ShakeDetector(offer_tcp_xyz)
    every ~30 ms:  state = det.update(t, tcp_xyz)   # "waiting" | "touched" | "shaking" | "done"

touched : the TCP moved > TOUCH_MM from where it was offered (someone took the hand)
shaking : >= SHAKE_STROKES up/down strokes of >= SHAKE_AMP_MM each, within SHAKE_WINDOW s
done    : after shaking, the TCP stood still (< STILL_MM) for STILL_TIME s = they let go
"""

from __future__ import annotations

import collections

import numpy as np

TOUCH_MM = 8.0
SHAKE_AMP_MM = 12.0  # one stroke (up or down) must be at least this big
SHAKE_STROKES = 3  # up-down-up = a handshake
SHAKE_WINDOW = 4.0  # s
STILL_MM = 5.0
STILL_TIME = 1.5  # s


class ShakeDetector:
    def __init__(self, xyz_ref):
        self.ref = np.asarray(xyz_ref, float)
        self.state = "waiting"
        self.stroke_times: list[float] = []
        self._dir = 0  # direction of the current stroke: +1 up, -1 down, 0 none yet
        self._ext = None  # z (mm) where the current stroke turned / its extreme so far
        self._hist = collections.deque()  # (t, xyz) of the last STILL_TIME s

    @property
    def strokes(self) -> int:
        return len(self.stroke_times)

    def update(self, t: float, xyz) -> str:
        p = np.asarray(xyz, float)
        z = p[2] * 1000.0
        if self.state == "waiting" and np.linalg.norm(p - self.ref) * 1000.0 > TOUCH_MM:
            self.state = "touched"

        if self._ext is None:
            self._ext = z
        if self._dir != 0 and (z - self._ext) * self._dir > 0:
            self._ext = z  # still going the same way: follow the extreme
        elif self._dir == 0 and abs(z - self._ext) >= SHAKE_AMP_MM:
            self._dir, self._ext = (1 if z > self._ext else -1), z  # first stroke
            self.stroke_times.append(t)
        elif self._dir != 0 and (self._ext - z) * self._dir >= SHAKE_AMP_MM:
            self._dir, self._ext = -self._dir, z  # turned around: a new stroke
            self.stroke_times.append(t)
        self.stroke_times = [s for s in self.stroke_times if t - s <= SHAKE_WINDOW]
        if self.state in ("waiting", "touched") and self.strokes >= SHAKE_STROKES:
            self.state = "shaking"

        self._hist.append((t, p))
        while t - self._hist[0][0] > STILL_TIME:
            self._hist.popleft()
        if self.state == "shaking" and t - self._hist[0][0] >= 0.9 * STILL_TIME:
            spread_mm = np.ptp(np.array([q for _, q in self._hist]), axis=0).max() * 1000.0
            if spread_mm < STILL_MM:
                self.state = "done"
        return self.state
