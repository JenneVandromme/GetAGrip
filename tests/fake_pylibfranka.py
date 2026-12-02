"""A minimal stand-in for pylibfranka (same names/signatures as the 0.21.3 stubs) for tests.

It integrates joint position commands and raises ControlException on
discontinuous commands (like libfranka's motion generator checks).
"""

from __future__ import annotations

import enum

import numpy as np

__version__ = "fake-0.21.3"


class FrankaException(Exception): ...
class CommandException(RuntimeError): ...
class ControlException(RuntimeError): ...
class NetworkException(RuntimeError): ...
class InvalidOperationException(RuntimeError): ...
class RealtimeException(RuntimeError): ...


class RealtimeConfig(enum.IntEnum):
    kEnforce = 0
    kIgnore = 1


class ControllerMode(enum.IntEnum):
    JointImpedance = 0
    CartesianImpedance = 1


class RobotMode(enum.IntEnum):
    Other = 0
    Idle = 1
    Move = 2
    Guiding = 3
    Reflex = 4
    UserStopped = 5
    AutomaticErrorRecovery = 6


class Duration:
    def __init__(self, s: float):
        self._s = s

    def to_sec(self) -> float:
        return self._s


class JointPositions:
    def __init__(self, q):
        assert len(q) == 7
        self.q = list(q)
        self.motion_finished = False


class RobotState:
    def __init__(self, q, O_T_EE, mode):
        self.q = np.array(q)
        self.q_d = np.array(q)
        self.O_T_EE = O_T_EE
        self.robot_mode = mode
        self.last_motion_errors = "[]"


class _ActiveControl:
    def __init__(self, robot: "Robot"):
        self.robot = robot
        self.first = True
        self.prev_vel = np.zeros(7)

    def readOnce(self):
        d = 0.0 if self.first else 0.001
        self.first = False
        return self.robot.read_once(), Duration(d)

    def writeOnce(self, cmd: JointPositions):
        r = self.robot
        q_new = np.array(cmd.q)
        vel = (q_new - r.q) / 0.001
        acc = (vel - self.prev_vel) / 0.001
        if np.abs(vel).max() > 2.7 or np.abs(acc).max() > 15 or r.fail_next:
            r.fail_next = False
            r.mode = RobotMode.Reflex
            r.active = None
            raise ControlException("joint_motion_generator_velocity_discontinuity (fake)")
        self.prev_vel = vel
        r.q = q_new
        r.commands += 1
        if cmd.motion_finished:
            r.active = None


class Robot:
    fk = None  # set by the test: callable q -> 4x4 matrix

    def __init__(self, ip: str, realtime_config=RealtimeConfig.kEnforce):
        self.ip = ip
        self.q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
        self.mode = RobotMode.Idle
        self.active = None
        self.commands = 0
        self.fail_next = False
        self.recoveries = 0

    def read_once(self) -> RobotState:
        T = Robot.fk(self.q) if Robot.fk else np.eye(4)
        return RobotState(self.q, list(np.asarray(T).T.reshape(-1)), self.mode)

    def set_collision_behavior(self, a, b, c, d):
        assert len(a) == len(b) == 7 and len(c) == len(d) == 6

    def start_joint_position_control(self, mode):
        if self.active is not None:
            raise InvalidOperationException("control already running")
        if self.mode == RobotMode.Reflex:
            raise ControlException("robot in reflex")
        self.active = _ActiveControl(self)
        return self.active

    def automatic_error_recovery(self):
        self.mode = RobotMode.Idle
        self.recoveries += 1

    def stop(self):
        self.active = None


class GripperState:
    def __init__(self, width, grasped):
        self.width = width
        self.max_width = 0.08
        self.is_grasped = grasped
        self.temperature = 30


class Gripper:
    def __init__(self, ip: str):
        self.width = 0.08
        self.grasped = False

    def homing(self) -> bool:
        self.width = 0.08
        return True

    def move(self, width, speed) -> bool:
        self.width, self.grasped = width, False
        return True

    def grasp(self, width, speed, force, epsilon_inner=0.005, epsilon_outer=0.005) -> bool:
        self.width, self.grasped = width, True
        return True

    def read_once(self) -> GripperState:
        return GripperState(self.width, self.grasped)

    def stop(self) -> bool:
        return True
