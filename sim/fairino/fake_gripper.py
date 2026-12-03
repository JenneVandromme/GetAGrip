"""Simulated Halberd gripper with the same API as robot.halberd_gripper.HalberdFingers (for --sim).

Fingers move linearly toward their target at set_speed %/s (firmware behaviour), left/right report the
current position, and the positions are streamed to the UI (ui/telemetry.py) while they move.
"""

from __future__ import annotations

import threading
import time

from sim.fairino.sim_objects import set_sim_fingers
from ui.telemetry import send


class FakeHalberdFingers:
    def __init__(self, name: str = "MEGAGRIPPER", timeout: float = 10.0):
        self.name, self.timeout = name, timeout
        self._pos = {0: 0.0, 1: 0.0}
        self._target = dict(self._pos)
        self._speed = {0: 100.0, 1: 100.0}
        self._t = time.monotonic()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        set_sim_fingers(0.0, 0.0)
        threading.Thread(target=self._publish, daemon=True).start()

    @classmethod
    def connect(cls, name: str = "MEGAGRIPPER", address: str | None = None, timeout: float = 10.0):
        print(f"[SIM] gripper {name}: simulated (no Bluetooth)")
        return cls(name, timeout)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.disconnect()

    # ------------------------------------------------------------------ motion model
    def _update(self):
        with self._lock:
            now = time.monotonic()
            dt, self._t = now - self._t, now
            for k in self._pos:
                d = self._target[k] - self._pos[k]
                step = self._speed[k] * dt
                self._pos[k] = self._target[k] if abs(d) <= step else self._pos[k] + step * (1 if d > 0 else -1)
            l_pct, r_pct = self._pos[0], self._pos[1]
        set_sim_fingers(l_pct, r_pct)

    def _publish(self):
        last = None
        while not self._stop.wait(1 / 30):
            self._update()
            cur = (round(self._pos[0], 1), round(self._pos[1], 1))
            if cur != last:
                send({"fingers": {"left": cur[0], "right": cur[1]}})
                last = cur

    def _move(self, targets: dict[int, float], wait: bool) -> None:
        self._update()
        with self._lock:
            for k, v in targets.items():
                if not 0.0 <= v <= 100.0:
                    raise ValueError(f"finger position must be 0..100 %, got {v}")
                self._target[k] = float(v)
        if wait:
            deadline = time.monotonic() + self.timeout
            while self.is_moving():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Fingers did not reach {targets} within {self.timeout} s")
                time.sleep(0.01)

    # ------------------------------------------------------------------ HalberdFingers API
    def open_left(self, wait: bool = True): self._move({0: 0.0}, wait)
    def close_left(self, wait: bool = True): self._move({0: 100.0}, wait)
    def open_right(self, wait: bool = True): self._move({1: 0.0}, wait)
    def close_right(self, wait: bool = True): self._move({1: 100.0}, wait)
    def open(self, wait: bool = True): self._move({0: 0.0, 1: 0.0}, wait)
    def close(self, wait: bool = True): self._move({0: 100.0, 1: 100.0}, wait)
    def set_left(self, percent: float, wait: bool = True): self._move({0: percent}, wait)
    def set_right(self, percent: float, wait: bool = True): self._move({1: percent}, wait)
    def set_both(self, left: float, right: float, wait: bool = True): self._move({0: left, 1: right}, wait)

    def grab_cup(self, wait: bool = True):
        self.open(wait=True)
        self.set_both(50.0, 50.0, wait)

    def set_speed(self, percent_per_s: float, finger: int | None = None) -> None:
        if percent_per_s <= 0:
            raise ValueError("speed must be > 0")
        for k in ([finger] if finger is not None else [0, 1]):
            self._speed[k] = float(percent_per_s)

    @property
    def left(self) -> float:
        self._update()
        return self._pos[0]

    @property
    def right(self) -> float:
        self._update()
        return self._pos[1]

    def is_moving(self) -> bool:
        self._update()
        return any(abs(self._pos[k] - self._target[k]) > 1e-6 for k in self._pos)

    def stop(self) -> None:
        self._update()
        with self._lock:
            self._target = dict(self._pos)

    def identify(self) -> None:
        print("[SIM] gripper LED blinks")

    def disconnect(self) -> None:
        self._stop.set()
