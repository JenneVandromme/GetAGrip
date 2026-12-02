"""Smooth joint trajectories shared by the sim and real backends.

* ``JointTrajectory``: a cubic spline through joint waypoints, time-scaled with
  a minimum-jerk profile (zero velocity and acceleration at the start and end).
  The duration is chosen automatically from ``speed_factor`` x the FR3
  velocity/acceleration limits.
* ``cartesian_line_waypoints``: straight-line TCP motion via IK at many points.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from robot.kinematics import FR3_MAX_JOINT_ACC, FR3_MAX_JOINT_VEL, IKError, Kinematics
from robot.transforms import quat_to_rot, rot_to_quat


def min_jerk(s: np.ndarray | float):
    """Position, velocity and acceleration of the min-jerk profile on [0, 1]."""
    s = np.clip(s, 0.0, 1.0)
    p = 10 * s**3 - 15 * s**4 + 6 * s**5
    v = 30 * s**2 - 60 * s**3 + 30 * s**4
    a = 60 * s - 180 * s**2 + 120 * s**3
    return p, v, a


class JointTrajectory:
    def __init__(
        self,
        waypoints: np.ndarray,
        speed_factor: float = 0.2,
        min_duration: float = 0.5,
        duration: float | None = None,
    ):
        wp = np.atleast_2d(np.asarray(waypoints, float))
        if wp.shape[0] == 1:
            wp = np.vstack([wp, wp])
        # Drop duplicate consecutive points (spline needs strictly increasing knots).
        keep = [0] + [i for i in range(1, len(wp)) if np.linalg.norm(wp[i] - wp[i - 1]) > 1e-9]
        wp = wp[keep] if len(keep) > 1 else np.vstack([wp[0], wp[0]])
        self.start, self.goal = wp[0].copy(), wp[-1].copy()

        seg = np.linalg.norm(np.diff(wp, axis=0), axis=1)
        total = seg.sum()
        if total < 1e-9:
            self._spline = None
            self.duration = 0.0
            return
        knots = np.concatenate([[0.0], np.cumsum(seg) / total])
        self._spline = CubicSpline(knots, wp, bc_type="natural") if len(wp) > 2 else None
        self._wp = wp

        # Pick the duration from velocity and acceleration limits.
        ss = np.linspace(0, 1, 200)
        dq_ds = np.abs(self._path_deriv(ss)).max(axis=0)  # per joint
        vmax = FR3_MAX_JOINT_VEL * speed_factor
        amax = FR3_MAX_JOINT_ACC * speed_factor
        t_vel = (1.875 * dq_ds / vmax).max()
        t_acc = np.sqrt(5.774 * dq_ds / amax).max() * 1.2  # 20% margin for path curvature
        self.duration = duration if duration is not None else max(min_duration, t_vel, t_acc)

    def _path(self, s):
        if self._spline is not None:
            return self._spline(s)
        return self._wp[0] + np.multiply.outer(s, self._wp[-1] - self._wp[0])

    def _path_deriv(self, s):
        if self._spline is not None:
            return self._spline(s, 1)
        return np.broadcast_to(self._wp[-1] - self._wp[0], (np.size(s), 7))

    def __call__(self, t: float) -> np.ndarray:
        """Joint positions at time ``t`` seconds (clamped to [0, duration])."""
        if self.duration <= 0:
            return self.goal.copy()
        s, _, _ = min_jerk(t / self.duration)
        return np.asarray(self._path(s), float)

    def velocity(self, t: float) -> np.ndarray:
        if self.duration <= 0:
            return np.zeros(7)
        s, ds, _ = min_jerk(t / self.duration)
        return self._path_deriv(s).reshape(-1)[:7] * ds / self.duration


def cartesian_line_waypoints(
    kin: Kinematics,
    q_start,
    pos_goal,
    quat_goal,
    step: float = 0.005,
    max_joint_jump: float = 0.25,
) -> np.ndarray:
    """IK along a straight TCP line from FK(q_start) to the goal pose. Returns (N, 7) waypoints."""
    p0, q0 = kin.fk(q_start)
    pos_goal = np.asarray(pos_goal, float)
    dist = np.linalg.norm(pos_goal - p0)
    ang = Kinematics.rotation_distance(q0, quat_goal)
    n = int(max(2, np.ceil(max(dist / step, ang / np.radians(3))) + 1))
    slerp = Slerp([0, 1], R.concatenate([quat_to_rot(q0), quat_to_rot(quat_goal)]))

    wps = [np.asarray(q_start, float)]
    for s in np.linspace(0, 1, n)[1:]:
        p = p0 + s * (pos_goal - p0)
        qq = rot_to_quat(slerp([s])[0])
        q = kin.ik(p, qq, q_seed=wps[-1], posture_q=wps[-1])
        if np.abs(q - wps[-1]).max() > max_joint_jump:
            raise IKError("Cartesian line would need a large joint jump (near a singularity or joint limit).")
        wps.append(q)
    return np.array(wps)
