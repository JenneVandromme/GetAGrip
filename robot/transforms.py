"""Small pose helpers. Quaternions are MuJoCo-style (w, x, y, z) everywhere in this repo."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R


def quat_to_rot(q_wxyz) -> R:
    w, x, y, z = q_wxyz
    return R.from_quat([x, y, z, w])


def rot_to_quat(rot: R) -> np.ndarray:
    x, y, z, w = rot.as_quat()
    return np.array([w, x, y, z])


def top_down_quat(yaw: float) -> np.ndarray:
    """TCP orientation pointing straight down, with the fingers closing along world angle ``yaw``.

    ``yaw`` = direction of the finger-closing axis (TCP y axis) in the table
    plane, measured from the robot's +x axis. yaw=0 -> fingers close along x.
    """
    # Rx(pi) flips z down (and y -> -y); then rotate about world z so TCP y points along yaw.
    rot = R.from_euler("z", yaw + np.pi / 2) * R.from_euler("x", np.pi)
    return rot_to_quat(rot)


def yaw_of_quat(q_wxyz) -> float:
    """Inverse of ``top_down_quat`` (direction of the TCP y axis projected on the table)."""
    y_axis = quat_to_rot(q_wxyz).as_matrix()[:, 1]
    return float(np.arctan2(y_axis[1], y_axis[0]))


def wrap_half_turn(yaw: float) -> float:
    """A parallel gripper is symmetric: map yaw to [-pi/2, pi/2)."""
    return (yaw + np.pi / 2) % np.pi - np.pi / 2


def pose_matrix(pos, q_wxyz) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(q_wxyz).as_matrix()
    T[:3, 3] = pos
    return T


def column_major_to_matrix(values) -> np.ndarray:
    """libfranka O_T_EE etc. are 16 floats, column-major."""
    return np.asarray(values, dtype=float).reshape(4, 4).T
