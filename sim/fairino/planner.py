"""Joint-space motion profile that mimics the Fairino controller's MoveJ.

Model: all joints move synchronously (start and stop together) along a straight line in joint space,
with a trapezoidal velocity profile on the joint with the largest move:

    s        = vel% / 100 * global_speed% / 100        (airo sends vel%, SetSpeed sets the global %)
    v_max    = max_joint_vel_deg_s * s
    a_max    = max_joint_acc_deg_s2 * s ** acc_speed_exponent

``max_joint_vel_deg_s``, ``max_joint_acc_deg_s2`` and ``acc_speed_exponent`` live in
``calibration.json`` ("movej") and are fitted from real logs with ``fairino_compare.py traj --fit``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MoveJPlan:
    q0: np.ndarray  # deg
    q1: np.ndarray  # deg
    t_acc: float
    duration: float
    v_peak: float  # deg/s on the leading joint
    a: float  # deg/s^2 on the leading joint
    dist: float  # deg on the leading joint

    def progress(self, t: float) -> tuple[float, float]:
        """Normalised path position p in [0,1] and its rate dp/dt at time t."""
        if self.dist <= 0 or t >= self.duration:
            return 1.0, 0.0
        if t <= 0:
            return 0.0, 0.0
        ta, T, a, v = self.t_acc, self.duration, self.a, self.v_peak
        if t < ta:
            d, dv = 0.5 * a * t * t, a * t
        elif t < T - ta:
            d, dv = 0.5 * a * ta * ta + v * (t - ta), v
        else:
            r = T - t
            d, dv = self.dist - 0.5 * a * r * r, a * r
        return d / self.dist, dv / self.dist

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Joint position [deg] and velocity [deg/s] at time t."""
        p, dp = self.progress(t)
        dq = self.q1 - self.q0
        return self.q0 + dq * p, dq * dp


def plan_movej(q0_deg, q1_deg, vel_pct: float, global_speed_pct: float, movej_cal: dict) -> MoveJPlan:
    q0 = np.asarray(q0_deg, float)
    q1 = np.asarray(q1_deg, float)
    s = max(1e-3, (vel_pct / 100.0) * (global_speed_pct / 100.0))
    vmax = movej_cal["max_joint_vel_deg_s"] * s
    amax = movej_cal["max_joint_acc_deg_s2"] * s ** movej_cal.get("acc_speed_exponent", 1.0)
    dist = float(np.abs(q1 - q0).max())
    if dist <= 1e-9:
        return MoveJPlan(q0, q1, 0.0, movej_cal.get("settle_s", 0.0), 0.0, amax, 0.0)
    if dist <= vmax * vmax / amax:  # triangular: never reaches v_max
        ta = float(np.sqrt(dist / amax))
        return MoveJPlan(q0, q1, ta, 2 * ta, amax * ta, amax, dist)
    ta = vmax / amax
    return MoveJPlan(q0, q1, ta, dist / vmax + ta, vmax, amax, dist)
