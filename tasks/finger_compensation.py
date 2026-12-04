"""Close both parallelogram fingers mirrored while the arm keeps ONE fingertip fixed in the world.

Gripper: official Dwengo / Grip-IT parallelogram gripper. Each finger hangs from a parallelogram whose
top link (length L) turns from phi_open (154.2 deg) to phi_closed (65.4 deg), angle measured from the
closing direction (values from Dwengo's ``parallel_gripper_servo`` example; together they give its
79 mm max opening). The finger itself only translates, so its tip follows the link end on a circle:

    out(phi)  = L (cos phi_closed - cos phi)   tip's distance outward from its closed position (= half the opening)
    down(phi) = L (sin phi - sin phi_closed)   how much further the tip reaches (toward the table) than when closed

Both fingers move mirrored (same %), so both tips are always at the same height. The arm translates
by minus the fixed tip's motion: that tip stays at exactly the same world point, and the other tip
then scrapes along the table at that same height. The arm never rotates: it keeps the orientation of
T_start (the script makes that exactly perpendicular to the table). Full close (0 -> 100 %): the arm
moves 39.5 mm sideways toward the fixed finger's side, rises ~17 mm (open tips are 14.2 mm higher than
closed, mid-travel tips 2.7 mm lower), comes back down and ends 14.2 mm above where it started.

    from tasks.finger_compensation import FingerCompensation

    comp = FingerCompensation(T_start, start=0, end=100, speed=50, fixed="right")  # 2 s close
    comp.pose_at(0.7)        # 4x4 TCP pose, base frame, metres, 0.7 s after the fingers start
    comp.waypoints(dt=0.02)  # [Waypoint(t, pct, offset, tcp_pose), ...] for an executor to stream

T_start: TCP pose when the fingers are at `start` % and the fixed tip touches the table.
closing_axis: TCP-frame unit vector pointing from the left finger to the right finger. It sets the
direction of the sideways move, so verify it on the robot (a wrong sign drags the fixed tip 79 mm).
This module never moves anything; see scripts/fairino_finger_close.py.

Check the geometry on the real gripper before trusting the numbers: with the gripper pointing down,
open tips should be ~14 mm higher than closed ones and ~2.7 mm lower at mid-travel
(``python -m tasks.finger_compensation`` prints the profile). If not, adjust ``ParallelogramFinger``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CALIBRATION_H = Path(__file__).resolve().parents[1] / "firmware/halberd/include/fingers_calibration.h"
# Link degrees per servo degree: Dwengo's 88.8 deg link travel (154.2 -> 65.4) over our first calibration's
# 0 -> 144/145 deg servo travel (2026-12-03). Used to turn the firmware's servo range into link angles.
LINK_PER_SERVO_DEG = 88.8 / 144.5
PHI_CLOSED_DEG = 65.4  # fully closed = tips touching (Dwengo geometry, 0 mm opening)


def firmware_servo_span_deg(path: Path = CALIBRATION_H) -> float:
    """Servo travel open -> closed (deg) in the firmware calibration, mean of both fingers."""
    text = path.read_text()
    v = {k: float(x) for k, x in re.findall(r"const float (\w+_DEG)\s*=\s*([-\d.]+)f?;", text)}
    return (abs(v["LEFT_CLOSED_DEG"] - v["LEFT_OPEN_DEG"]) + abs(v["RIGHT_CLOSED_DEG"] - v["RIGHT_OPEN_DEG"])) / 2


def phi_open_from_firmware(path: Path = CALIBRATION_H) -> float:
    """Link angle at 0 %: 100 % = tips touching (65.4 deg), 0 % lies the firmware's servo span further open."""
    return PHI_CLOSED_DEG + LINK_PER_SERVO_DEG * firmware_servo_span_deg(path)


@dataclass(frozen=True)
class ParallelogramFinger:
    """Kinematics of one finger. % is the firmware's position: 0 = fully open, 100 = fully closed."""

    link_length: float = 0.030  # m
    phi_open_deg: float = field(default_factory=phi_open_from_firmware)  # top link angle at 0 % (154.2 at 144.5 deg span)
    phi_closed_deg: float = PHI_CLOSED_DEG  # top link angle at 100 %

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


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


@dataclass
class Waypoint:
    t: float  # s since the finger move started
    pct: float  # both fingers, %
    offset: np.ndarray  # (3,) m, TCP translation from T_start, base frame
    tcp_pose: np.ndarray  # 4x4, base frame, metres


@dataclass
class FingerCompensation:
    """TCP poses (pure translations of T_start) that keep the `fixed` fingertip at one world point."""

    T_start: np.ndarray
    start: float = 0.0  # % of both fingers at t = 0
    end: float = 100.0  # % of both fingers at the end
    speed: float = 50.0  # %/s (HalberdFingers.set_speed)
    fixed: str = "right"  # which fingertip stays in place
    finger: ParallelogramFinger = field(default_factory=ParallelogramFinger)
    closing_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)  # TCP frame, left finger -> right finger
    approach_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)  # TCP frame, flange -> fingertips
    z_preload_m: float = 0.0  # optional downward scrape preload [m] along +approach_axis (ramped in over first 25% close)

    def __post_init__(self) -> None:
        self.T_start = np.asarray(self.T_start, float)
        if not (0 <= self.start <= 100 and 0 <= self.end <= 100):
            raise ValueError("finger positions must be 0..100 %")
        if self.speed <= 0:
            raise ValueError("speed must be > 0 %/s")
        if self.fixed not in ("left", "right"):
            raise ValueError("fixed must be 'left' or 'right'")
        R = self.T_start[:3, :3]
        side = 1.0 if self.fixed == "right" else -1.0  # the right tip moves out along +closing_axis
        self._out_dir = side * (R @ _unit(self.closing_axis))  # base frame
        self._down_dir = R @ _unit(self.approach_axis)
        self._p0 = self._fixed_tip(self.start)

    @property
    def duration(self) -> float:
        return abs(self.end - self.start) / self.speed

    @property
    def sideways_dir(self) -> np.ndarray:
        """Base-frame direction the arm moves sideways while closing (toward the fixed finger's side)."""
        return self._out_dir.copy()

    def pct_at(self, t) -> np.ndarray:
        return finger_pct(self.start, self.end, self.speed, t)

    def _fixed_tip(self, pct) -> np.ndarray:
        """Fixed tip relative to its fully closed position, base frame; shape (..., 3)."""
        out, down = self.finger.tip(pct)
        return np.multiply.outer(out, self._out_dir) + np.multiply.outer(down, self._down_dir)

    def offset_at(self, t) -> np.ndarray:
        """TCP translation from T_start (base frame, m) that cancels the fixed tip's motion; shape (..., 3)."""
        pct = self.pct_at(t)
        off = self._p0 - self._fixed_tip(pct)
        if self.z_preload_m:
            # Gradually seat the scraping claw downward over the first 25% of finger travel so T_start stays exact at t=0.
            span = abs(self.end - self.start)
            u = np.clip(np.abs(pct - self.start) / span, 0.0, 1.0) if span > 1e-9 else np.ones_like(pct, dtype=float)
            ramp = np.minimum(1.0, u / 0.25)
            off = off + np.multiply.outer(self.z_preload_m * ramp, self._down_dir)
        return off

    def pose_at(self, t: float) -> np.ndarray:
        T = self.T_start.copy()
        T[:3, 3] += self.offset_at(float(t))
        return T

    def waypoints(self, dt: float = 0.02) -> list[Waypoint]:
        """Samples every dt seconds from 0 to duration (both included)."""
        ts = np.append(np.arange(0.0, self.duration, dt), self.duration)
        return [Waypoint(float(t), float(self.pct_at(t)), self.offset_at(t), self.pose_at(t)) for t in ts]


def perpendicular(T: np.ndarray, table_normal=(0.0, 0.0, 1.0), approach_axis=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Same pose, rotated as little as possible so the approach axis points exactly into the table."""
    T = np.asarray(T, float).copy()
    a_now, a_want = T[:3, :3] @ _unit(approach_axis), -_unit(table_normal)
    axis, c = np.cross(a_now, a_want), float(a_now @ a_want)
    s = np.linalg.norm(axis)
    if s > 1e-12:
        k = axis / s
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        T[:3, :3] = (np.eye(3) + s * K + (1 - c) * K @ K) @ T[:3, :3]  # Rodrigues
    return T


if __name__ == "__main__":
    # Profile for: both fingers 0 -> 100 % at 50 %/s, right tip fixed, gripper pointing straight down.
    T0 = np.eye(4)
    T0[:3, :3] = np.diag([1.0, -1.0, -1.0])  # TCP z down, TCP y = base -y
    T0[:3, 3] = [0.4, 0.0, 0.1]
    comp = FingerCompensation(T0)
    print(f"arm moves sideways along base {np.round(comp.sideways_dir, 2)}")
    print(f"{'t s':>5} {'pct':>6} {'phi deg':>8} {'side mm':>8} {'up mm':>7}")
    for w in comp.waypoints(dt=0.1):
        phi = np.degrees(comp.finger.phi(w.pct))
        print(f"{w.t:5.2f} {w.pct:6.1f} {phi:8.1f} {w.offset @ comp.sideways_dir * 1e3:8.2f} {w.offset[2] * 1e3:7.2f}")
