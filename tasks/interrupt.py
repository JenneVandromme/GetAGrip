"""Stop the arm NOW from another thread (OPEN PALM) and make sure it stays stopped.

A Fairino move that is stopped with ``StopMotion`` reports itself as done, so the task code would simply send the
next move. ``InterruptibleRobot`` wraps the airo robot: ``stop_now()`` sends ``StopMotion`` and sets a flag; while
the flag is set every move (and every ``ServoCart`` stream step) raises ``MotionInterrupted``, also a move that was
already waiting. ``release()`` clears the flag (THUMBS UP = retry, THUMBS DOWN = abort, both need moves again).
"""

from __future__ import annotations

import threading

_MOVES = ("move_to_joint_configuration", "move_linear_to_tcp_pose", "move_to_tcp_pose", "move_to_pose",
          "servo_to_joint_configuration", "servo_to_tcp_pose")


class MotionInterrupted(Exception):
    """The arm was stopped by a gesture. Deliberately NOT a RuntimeError (those mean 'skip this object')."""


class _Action:
    def __init__(self, action, owner: "InterruptibleRobot"):
        self._a, self._owner = action, owner

    def wait(self, *a, **kw):
        status = self._a.wait(*a, **kw) if self._a is not None else None
        self._owner.check()
        return status

    def __getattr__(self, name):
        return getattr(self._a, name)


class _Sdk:
    def __init__(self, sdk, owner: "InterruptibleRobot"):
        self._sdk, self._owner = sdk, owner

    def ServoCart(self, *a, **kw):  # noqa: N802 (Fairino SDK name)
        self._owner.check()
        return self._sdk.ServoCart(*a, **kw)

    def __getattr__(self, name):
        return getattr(self._sdk, name)


class InterruptibleRobot:
    def __init__(self, robot):
        self._r = robot
        self._stopped = threading.Event()
        self.robot = _Sdk(robot.robot, self) if getattr(robot, "robot", None) is not None else None

    def check(self) -> None:
        if self._stopped.is_set():
            raise MotionInterrupted("arm stopped by OPEN PALM")

    def stop_now(self) -> None:
        self._stopped.set()
        sdk = getattr(self._r, "robot", None)
        if sdk is not None:
            try:
                sdk.StopMotion()
            except Exception as exc:  # noqa: BLE001
                print(f"  [Safety] StopMotion failed: {exc}")

    def release(self) -> None:
        self._stopped.clear()

    def __getattr__(self, name):
        attr = getattr(self._r, name)
        if name in _MOVES:
            def move(*a, **kw):
                self.check()
                return _Action(attr(*a, **kw), self)
            return move
        return attr
