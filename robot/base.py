"""The one ``Robot`` interface used by all demos, for sim and real.

Backends implement a handful of primitives (``_execute``, ``_read_q`` and the
gripper calls). Planning (IK, trajectories, safety checks) lives here, so
the sim and the real robot run exactly the same planning code.

Units: metres, radians, seconds, newtons. Quaternions are (w, x, y, z).
Poses are the TCP (Franka Hand TCP) in the robot base frame.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from robot.kinematics import Kinematics
from robot.trajectory import JointTrajectory, cartesian_line_waypoints

GRIPPER_MAX_WIDTH = 0.08


@dataclass
class SafetyLimits:
    """Workspace box for the TCP, checked before EVERY motion (also in sim).

    TODO(venue): measure your table height and free workspace in the robot
    base frame and adjust these. ``z_min`` keeps the TCP above the table; the
    stock fingertips reach ~9 mm below the TCP.
    """

    x: tuple[float, float] = (-0.2, 0.85)
    y: tuple[float, float] = (-0.6, 0.6)
    z_min: float = 0.005
    z_max: float = 0.9
    max_grasp_force: float = 70.0  # N. Franka Hand: 70 N continuous (140 N max for short time)
    max_gripper_speed: float = 0.1  # m/s

    def check_pos(self, pos) -> None:
        x, y, z = pos
        ok = self.x[0] <= x <= self.x[1] and self.y[0] <= y <= self.y[1] and self.z_min <= z <= self.z_max
        if not ok:
            raise SafetyError(
                f"Target TCP position {np.round(pos, 3)} is outside the safety box "
                f"x={self.x} y={self.y} z=[{self.z_min}, {self.z_max}]. Edit SafetyLimits if this is intended."
            )


class SafetyError(RuntimeError):
    pass


@dataclass
class RobotState:
    q: np.ndarray
    tcp_pos: np.ndarray
    tcp_quat: np.ndarray
    gripper_width: float
    gripper_is_grasped: bool
    time: float
    backend: str
    extra: dict = field(default_factory=dict)


class Robot(ABC):
    """Common robot API. Use as a context manager so the robot is always released."""

    name = "base"
    # How far the fingertips reach below the TCP [m]. Stock Franka fingertips: ~9 mm.
    # SimBackend measures it from the model; on the real robot set it per fingertip design
    # (TODO(verify): measure with calipers, flange-to-tip minus 0.1034 m).
    fingertip_below_tcp: float = 0.009

    def __init__(self, speed_factor: float = 0.2, limits: SafetyLimits | None = None, kin: Kinematics | None = None):
        self.speed_factor = speed_factor
        self.limits = limits or SafetyLimits()
        self.kin = kin or Kinematics()

    # ------------------------------------------------------------ backend primitives
    @abstractmethod
    def _read_q(self) -> np.ndarray: ...

    @abstractmethod
    def _execute(self, traj: JointTrajectory) -> None:
        """Run a joint trajectory to completion (blocking)."""

    @abstractmethod
    def gripper_move(self, width: float, speed: float = 0.05) -> bool:
        """Move fingers to ``width`` [m] at ``speed`` [m/s] without force control."""

    @abstractmethod
    def gripper_grasp(
        self,
        width: float,
        speed: float = 0.05,
        force: float = 20.0,
        epsilon_inner: float = 0.005,
        epsilon_outer: float = 0.005,
    ) -> bool:
        """Close on an object of expected ``width``. True if the final width is within
        [width - epsilon_inner, width + epsilon_outer] (libfranka semantics)."""

    @abstractmethod
    def _gripper_state(self) -> tuple[float, bool]:
        """(width [m], is_grasped)."""

    def gripper_homing(self) -> bool:
        return True

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)

    # ------------------------------------------------------------ common API
    def get_state(self) -> RobotState:
        q = self._read_q()
        pos, quat = self.kin.fk(q)
        width, grasped = self._gripper_state()
        return RobotState(q, pos, quat, width, grasped, time.time(), self.name)

    def gripper_open(self, speed: float = 0.05) -> bool:
        return self.gripper_move(GRIPPER_MAX_WIDTH, speed)

    def move_joints(self, q, speed_factor: float | None = None) -> None:
        """Joint-space motion to the 7 joint angles ``q`` (smooth, min-jerk)."""
        q = np.asarray(q, float)
        if not self.kin.within_limits(q):
            raise SafetyError(f"Joint target outside FR3 limits: {np.round(q, 3)}")
        self.limits.check_pos(self.kin.fk(q)[0])
        traj = JointTrajectory([self._read_q(), q], speed_factor or self.speed_factor)
        if traj.duration > 0:
            self._execute(traj)

    def move_home(self, speed_factor: float | None = None) -> None:
        self.move_joints(self.kin.home, speed_factor)

    def move_to_pose(
        self,
        pos,
        quat_wxyz=None,
        speed_factor: float | None = None,
        linear: bool = False,
    ) -> None:
        """Move the TCP to ``pos`` (and ``quat_wxyz``; ``None`` keeps the current orientation).

        ``linear=True`` moves the TCP in a straight line (use for approach / lift / insert).
        Otherwise the path is smooth in joint space (faster, but the TCP path curves).
        """
        pos = np.asarray(pos, float)
        self.limits.check_pos(pos)
        q_now = self._read_q()
        if quat_wxyz is None:
            quat_wxyz = self.kin.fk(q_now)[1]
        if linear:
            wps = cartesian_line_waypoints(self.kin, q_now, pos, quat_wxyz)
        else:
            wps = np.array([q_now, self.kin.ik(pos, quat_wxyz, q_seed=q_now, posture_q=q_now)])
        traj = JointTrajectory(wps, speed_factor or self.speed_factor)
        if traj.duration > 0:
            self._execute(traj)

    def plan_pose(self, pos, quat_wxyz, q_seed=None) -> np.ndarray:
        """IK only (no motion): useful to test reachability."""
        return self.kin.ik(pos, quat_wxyz, q_seed=self._read_q() if q_seed is None else q_seed)

    # ------------------------------------------------------------ context manager
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.stop()
        finally:
            self.close()
        return False
