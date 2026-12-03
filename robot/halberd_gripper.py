"""Two-finger Halberd gripper (MEGAGRIPPER) over Bluetooth LE: per-finger helpers.

    from robot.halberd_gripper import HalberdFingers

    with HalberdFingers.connect("MEGAGRIPPER") as g:
        g.close_left()            # waits until the finger arrives
        g.open_right()
        g.set_left(40)            # 0 = fully open, 100 = fully closed
        g.set_both(70, 70)        # both fingers at once
        g.set_speed(50)           # % of full travel per second (both fingers)
        print(g.left, g.right)    # current positions in %

What "fully open" / "fully closed" means for each finger (servo angles) is calibrated in the
firmware, firmware/halberd/include/fingers_calibration.h; find the angles with
scripts/halberd_calibrate.py. Axis 0 = left finger (SERVO_1), axis 1 = right finger (SERVO_2).
"""

from __future__ import annotations

import time

from airo_robots.grippers import GenericHalberdGripper
from airo_robots.grippers.hardware.halberd_ble.client import CommandStatus, HalberdConnectionError

DEFAULT_NAME = "MEGAGRIPPER"
LEFT, RIGHT = 0, 1
OPEN, CLOSED = 0.0, 100.0


class HalberdFingers:
    """Open/close each finger, or set it to 0-100 % (0 = open, 100 = closed).

    Every move waits until the finger(s) arrive (``wait=True``, default). With ``wait=False``
    it returns immediately; a newer command then replaces the older one's completion
    tracking, but both fingers still go to their last targets.
    """

    def __init__(self, gripper: GenericHalberdGripper, timeout: float = 10.0) -> None:
        self._g = gripper
        self.timeout = timeout
        axes = {a.axis_id: (a.min_value, a.max_value) for a in gripper.axes}
        if axes.get(LEFT) != (OPEN, CLOSED) or axes.get(RIGHT) != (OPEN, CLOSED):
            raise HalberdConnectionError(
                f"This gripper's firmware does not expose two 0-100 % finger axes (got {axes}). "
                "Flash the two-finger firmware: uv run pio run -d firmware/halberd -t upload"
            )

    @classmethod
    def connect(cls, name: str = DEFAULT_NAME, address: str | None = None, timeout: float = 10.0) -> "HalberdFingers":
        """Scan (~5 s) and connect to the gripper with this firmware name (GRIPPER_NAME)."""
        return cls(GenericHalberdGripper.connect(name=name, address=address), timeout=timeout)

    # -- context manager: `with HalberdFingers.connect() as g:` disconnects at the end ----------
    def __enter__(self) -> "HalberdFingers":
        return self

    def __exit__(self, *exc) -> None:
        self.disconnect()

    # -- per-finger open / close -----------------------------------------------------------
    def open_left(self, wait: bool = True) -> None:
        self.set_left(OPEN, wait)

    def close_left(self, wait: bool = True) -> None:
        self.set_left(CLOSED, wait)

    def open_right(self, wait: bool = True) -> None:
        self.set_right(OPEN, wait)

    def close_right(self, wait: bool = True) -> None:
        self.set_right(CLOSED, wait)

    # -- both fingers ----------------------------------------------------------------------
    def open(self, wait: bool = True) -> None:
        self.set_both(OPEN, OPEN, wait)

    def close(self, wait: bool = True) -> None:
        self.set_both(CLOSED, CLOSED, wait)

    def grab_cup(self, wait: bool = True) -> None:
        """Fully open both fingers, then close both to 50 % around a cup."""
        self.open(wait=True)
        self.set_both(50, 50, wait)

    def move_pose(self, pose_name: str, wait: bool = True) -> None:
        """Execute a firmware-declared named pose (e.g. 'open', 'cup', 'release_wiggle', 'grasp_gentle')."""
        client = self._g.client
        seq = client.move_pose(pose_name)
        self._wait_command(seq, f"pose {pose_name!r}", wait)
        self._emit_telemetry()

    def release_wiggle(self, wait: bool = True) -> None:
        """Anti-stick release for napkins/doilies/lids (uses firmware pose if available, else software flick)."""
        if "release_wiggle" in self.poses:
            self.move_pose("release_wiggle", wait=wait)
            return
        self.set_speed(400)
        self.set_right(10.0, wait=True)
        self.set_both(0.0, 0.0, wait=True)
        self.set_right(45.0, wait=True)
        self.set_right(0.0, wait=wait)

    def grasp_gentle(self, effort_pct: float = 40.0, wait: bool = True) -> None:
        """Force-regulated gentle close (uses firmware pressure control if present, else smooth 50 % close)."""
        _check(effort_pct)
        if "grasp_gentle" in self.poses:
            self.set_effort(effort_pct)
            self.move_pose("grasp_gentle", wait=wait)
            return
        self.set_speed(60)
        self.set_both(50.0, 50.0, wait=wait)

    def handshake_grip(self, wait: bool = True) -> None:
        """Soft 35 % handshake grip (uses firmware pose if declared)."""
        if "handshake" in self.poses:
            self.move_pose("handshake", wait=wait)
            return
        self.set_speed(80)
        self.set_both(35.0, 35.0, wait=wait)

    def set_effort(self, percent: float, finger: int | None = None) -> None:
        """Target grasp effort in 0..100 % for force-regulated firmware modes."""
        val = _check(percent)
        if not hasattr(self._g, "set_effort"):
            return
        for axis in (LEFT, RIGHT) if finger is None else (finger,):
            self._g.set_effort(axis, val)

    # -- 0..100 % ---------------------------------------------------------------------------
    def set_left(self, percent: float, wait: bool = True) -> None:
        """Left finger to `percent` (0 = fully open, 100 = fully closed)."""
        self._move({LEFT: _check(percent)}, wait)

    def set_right(self, percent: float, wait: bool = True) -> None:
        """Right finger to `percent` (0 = fully open, 100 = fully closed)."""
        self._move({RIGHT: _check(percent)}, wait)

    def set_both(self, left: float, right: float, wait: bool = True) -> None:
        """Move both fingers at the same time."""
        self._move({LEFT: _check(left), RIGHT: _check(right)}, wait)

    def set_speed(self, percent_per_s: float, finger: int | None = None) -> None:
        """Finger speed in % of full travel per second (firmware caps it). Default: both fingers."""
        if percent_per_s <= 0:
            raise ValueError("speed must be > 0")
        for axis in (LEFT, RIGHT) if finger is None else (finger,):
            self._g.set_speed(axis, float(percent_per_s))

    # -- state ------------------------------------------------------------------------------
    @property
    def poses(self) -> tuple[str, ...]:
        """Named poses declared by the connected firmware."""
        return tuple(getattr(self._g, "poses", ()) or ())

    @property
    def sensors(self) -> dict[str, float]:
        """Latest sensor readings keyed by descriptor name (e.g. {'tof': 42.0, 'pressure': 2.81})."""
        descs = getattr(self._g, "sensors", ()) or ()
        if not descs:
            return {}
        try:
            vals = self._g.sensor_values
        except Exception:
            return {}
        return {d.name: float(v) for d, v in zip(descs, vals)}

    @property
    def tof_mm(self) -> float | None:
        """Latest VL53L4CD time-of-flight distance [mm], or None if no ToF sensor is attached."""
        val = self.sensors.get("tof")
        return None if (val is None or val < 0.0) else float(val)

    @property
    def pressure_v(self) -> float | None:
        """Latest pressure sensor voltage [V], or None if not exposed."""
        val = self.sensors.get("pressure")
        return None if val is None else float(val)

    def is_grasped(self) -> bool:
        """True when firmware sensor fusion reports an object is grasped."""
        fn = getattr(self._g, "is_an_object_grasped", None)
        return bool(fn()) if callable(fn) else False

    @property
    def is_connected(self) -> bool:
        return bool(getattr(self._g.client, "is_connected", True))

    @property
    def left(self) -> float:
        """Current left finger position in % (0 = open, 100 = closed)."""
        return self._g.positions[LEFT]

    @property
    def right(self) -> float:
        """Current right finger position in % (0 = open, 100 = closed)."""
        return self._g.positions[RIGHT]

    def is_moving(self) -> bool:
        return self._g.is_moving()

    def stop(self) -> None:
        """Freeze both fingers where they are."""
        self._g.stop()

    def identify(self) -> None:
        """Blink the board LED (~2 s) to see which gripper you are talking to."""
        self._g.identify()

    def disconnect(self) -> None:
        self._g.disconnect()

    # -- internals --------------------------------------------------------------------------
    def _emit_telemetry(self, targets: dict[int, float] | None = None) -> None:
        from ui.telemetry import send  # no-op unless started from the UI (launch.py)

        if targets is not None:
            f = {("left" if k == 0 else "right"): float(v) for k, v in targets.items()}
        else:
            f = {"left": float(self.left), "right": float(self.right)}
        payload: dict = {"fingers": f}
        s = self.sensors
        if s:
            payload["gripper_sensors"] = s
            payload["grasped"] = self.is_grasped()
        send(payload)

    def _wait_command(self, seq: int, label: str, wait: bool) -> None:
        if not wait:
            return
        client = self._g.client
        deadline = time.monotonic() + self.timeout
        while not client.is_command_terminal(seq):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Gripper {label} did not finish within {self.timeout} s")
            time.sleep(0.01)
        if client.command_status(seq) != CommandStatus.DONE:
            if not client.is_connected:
                raise HalberdConnectionError("Lost the BLE connection to the gripper during the move")
            raise RuntimeError(f"Gripper {label} did not complete ({client.command_status(seq).name})")

    def _move(self, targets: dict[int, float], wait: bool) -> None:
        client = self._g.client
        seq = client.move_axes(targets)
        self._emit_telemetry(targets)
        self._wait_command(seq, f"move {targets}", wait)


def _check(percent: float) -> float:
    if not 0.0 <= percent <= 100.0:
        raise ValueError(f"finger position must be 0..100 % (0 = open, 100 = closed), got {percent}")
    return float(percent)
