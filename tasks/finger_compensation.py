"""Move the arm so the parallelogram gripper's fingertips don't push into the table while a finger moves.

Gripper: official Dwengo / Grip-IT parallelogram gripper. Each finger hangs from a parallelogram whose
top link (length L) turns from phi_open (154.2 deg) to phi_closed (65.4 deg), angle measured from the
closing direction (values from Dwengo's ``parallel_gripper_servo`` example; together they give its
79 mm max opening). The finger itself only translates, so its tip follows the link end on a circle:

    out(phi)  = L (cos phi_closed - cos phi)   tip's distance outward from its closed position (= half the opening)
    down(phi) = L (sin phi - sin phi_closed)   how much further the tip reaches (toward the table) than when closed

For one finger closing from open to closed while the other is held closed:
starts 14.2 mm *above* the closed tip, dips 2.7 mm *below* it at phi = 90 deg (link vertical),
ends level. Without compensation that 2.7 mm goes into the table (or into the arm).

Inverse kinematics here: given the two finger positions (0 = open, 100 = closed, linear in time
like the firmware ramps them, linear in phi), compute the TCP pose that keeps the *lowest*
fingertip at the height it had at t = 0 (normally: the closed finger resting on the table).
The arm only translates along the table normal; orientation and x/y stay as at t = 0.

    from tasks.finger_compensation import FingerCompensation

    comp = FingerCompensation(T_start, left=(0, 100), right=(100, 100), speed=50)  # left closes in 2 s
    comp.duration            # s
    comp.pose_at(0.7)        # 4x4 TCP pose in the base frame (metres) for t = 0.7 s after the finger starts
    comp.waypoints(dt=0.02)  # [Waypoint(t, left, right, lift, tcp_pose), ...] for an executor to stream

T_start is the TCP pose (e.g. airo ``get_tcp_pose()``) at the moment the fingers start moving.
Start the finger move (``HalberdFingers.set_left(100, wait=False)`` at the same speed) and the arm
stream at the same moment. This module never moves anything.

Check the geometry on the real gripper before trusting the numbers: with the gripper pointing down,
an open finger's tip should be ~14 mm higher than a closed one's, and ~2.7 mm lower at mid-travel
(``python -m tasks.finger_compensation`` prints the profile). If not, adjust ``ParallelogramFinger``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ParallelogramFinger:
    """Kinematics of one finger. % is the firmware's position: 0 = fully open, 100 = fully closed."""

    link_length: float = 0.030  # m
    phi_open_deg: float = 154.2  # top link angle at 0 %
    phi_closed_deg: float = 65.4  # top link angle at 100 %

    def phi(self, pct) -> np.ndarray:
        """Link angle (rad). Servo angle is linear in % (firmware) and the link is geared to the servo."""
        pct = np.asarray(pct, float)
        return np.radians(self.phi_open_deg + (self.phi_closed_deg - self.phi_open_deg) * pct / 100.0)

    def tip(self, pct) -> tuple[np.ndarray, np.ndarray]:
        """(out, down) of the fingertip relative to its fully closed position, metres."""
        phi, phc = self.phi(pct), np.radians(self.phi_closed_deg)
        out = self.link_length * (np.cos(phc) - np.cos(phi))
        down = self.link_length * (np.sin(phi) - np.sin(phc))
        return out, down


def finger_pct(start: float, end: float, speed: float, t) -> np.ndarray:
    """Finger position at time t: the firmware ramps linearly at `speed` %/s, then stays at `end`."""
    t = np.clip(np.asarray(t, float), 0.0, None)
    step = np.minimum(speed * t, abs(end - start))
    return start + np.sign(end - start) * step


@dataclass
class Waypoint:
    t: float  # s since the finger move started
    left: float  # %
    right: float  # %
    lift: float  # m, arm offset along the table normal (+ = away from the table)
    tcp_pose: np.ndarray  # 4x4, robot base frame, metres


@dataclass
class FingerCompensation:
    """TCP poses that keep the lowest fingertip at its start height while the fingers move.

    left / right: (start %, end %) per finger. speed: finger speed in %/s (``HalberdFingers.set_speed``).
    closing_axis: unit vector in the TCP frame pointing from the left finger to the right finger.
    approach_axis: unit vector in the TCP frame pointing from the flange toward the fingertips.
    table_normal: table "up" in the base frame. Both TCP axes only matter if the gripper is tilted;
    pointing straight down, the lift is the same whatever they are.
    """

    T_start: np.ndarray
    left: tuple[float, float] = (0.0, 100.0)
    right: tuple[float, float] = (100.0, 100.0)
    speed: float = 100.0
    finger: ParallelogramFinger = field(default_factory=ParallelogramFinger)
    closing_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    approach_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    table_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        self.T_start = np.asarray(self.T_start, float)
        for a, b in (self.left, self.right):
            if not (0 <= a <= 100 and 0 <= b <= 100):
                raise ValueError("finger positions must be 0..100 %")
        if self.speed <= 0:
            raise ValueError("speed must be > 0 %/s")
        unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)  # noqa: E731
        R = self.T_start[:3, :3]
        self._n = unit(self.table_normal)
        # Per finger, how much one metre of `out` / `down` lowers the tip in the world (along -normal).
        c, a = R @ unit(self.closing_axis), R @ unit(self.approach_axis)
        self._drop_out = {"left": float(c @ self._n), "right": float(-c @ self._n)}  # left moves out along -c
        self._drop_down = float(-a @ self._n)
        self._lowest0 = self._lowest_drop(0.0)

    @property
    def duration(self) -> float:
        return max(abs(b - a) for a, b in (self.left, self.right)) / self.speed

    def fingers_at(self, t) -> tuple[np.ndarray, np.ndarray]:
        return finger_pct(*self.left, self.speed, t), finger_pct(*self.right, self.speed, t)

    def _lowest_drop(self, t) -> np.ndarray:
        drops = []
        for name, pct in zip(("left", "right"), self.fingers_at(t)):
            out, down = self.finger.tip(pct)
            drops.append(out * self._drop_out[name] + down * self._drop_down)
        return np.maximum(*drops)

    def lift_at(self, t) -> np.ndarray:
        """Arm offset along the table normal (m) at time t (scalar or array)."""
        return self._lowest_drop(t) - self._lowest0

    def pose_at(self, t: float) -> np.ndarray:
        T = self.T_start.copy()
        T[:3, 3] += float(self.lift_at(t)) * self._n
        return T

    def waypoints(self, dt: float = 0.02) -> list[Waypoint]:
        """Samples every dt seconds from 0 to duration (both included)."""
        ts = np.append(np.arange(0.0, self.duration, dt), self.duration)
        left, right = self.fingers_at(ts)
        return [
            Waypoint(float(t), float(l), float(r), float(self.lift_at(t)), self.pose_at(t))
            for t, l, r in zip(ts, left, right)
        ]


if __name__ == "__main__":
    # Profile for: left closes 0 -> 100 % at 50 %/s, right held closed, gripper pointing straight down.
    T0 = np.eye(4)
    T0[:3, :3] = np.diag([1.0, -1.0, -1.0])  # TCP z down
    T0[:3, 3] = [0.4, 0.0, 0.1]
    comp = FingerCompensation(T0, left=(0, 100), right=(100, 100), speed=50)
    out, down = comp.finger.tip(np.array([0.0, 100.0]))
    print(f"open tip: {out[0] * 1e3:.1f} mm out, {-down[0] * 1e3:.1f} mm higher than closed")
    print(f"{'t s':>5} {'left %':>7} {'phi deg':>8} {'lift mm':>8} {'tcp z mm':>9}")
    for w in comp.waypoints(dt=0.1):
        phi = np.degrees(comp.finger.phi(w.left))
        print(f"{w.t:5.2f} {w.left:7.1f} {phi:8.1f} {w.lift * 1e3:8.2f} {w.tcp_pose[2, 3] * 1e3:9.2f}")
