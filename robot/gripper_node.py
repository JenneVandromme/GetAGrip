"""Persistent Halberd BLE gripper node + drop-in `BusGripperClient` proxy.

Why this exists:
  - Only one BLE client can connect to `MEGAGRIPPER` at a time, and each BLE scan takes ~5 s.
  - Running `gripper_node` keeps the BLE connection alive in the background and exposes
    `gripper/cmd` (RPC) and `gripper/state` (Pub/Sub topic) on the IPC bus.
  - Task scripts use `BusGripperClient` (or `connect_gripper()`), which has the exact same
    methods as `HalberdFingers` (`set_both`, `open`, `close`, `set_speed`, `.left`, `.right`)
    and connects in < 2 ms without rescanning BLE.
"""

from __future__ import annotations

import argparse
import threading
import time
from typing import Any, Callable

from ipc.bus import Bus, connect_bus
from robot.halberd_gripper import CLOSED, DEFAULT_NAME, OPEN, HalberdFingers, _check

TOPIC_GRIPPER_STATE = "gripper/state"
SERVICE_GRIPPER_CMD = "gripper/cmd"


class SimGripperBackend:
    """In-memory two-finger gripper backend for `--sim` testing of `gripper_node`."""

    def __init__(self, name: str = "SIM_MEGAGRIPPER") -> None:
        self.name = name
        self._left = OPEN
        self._right = OPEN
        self.speed = 150.0
        self.effort = 40.0
        self._sim_tof_mm: float = 180.0
        self._sim_pressure_v: float = 2.80
        self._grasped = False
        self.is_connected = True

    @property
    def left(self) -> float:
        return self._left

    @property
    def right(self) -> float:
        return self._right

    def set_left(self, percent: float, wait: bool = True) -> None:
        self._left = _check(percent)
        self._emit_telemetry()

    def set_right(self, percent: float, wait: bool = True) -> None:
        self._right = _check(percent)
        self._emit_telemetry()

    def set_both(self, left: float, right: float, wait: bool = True) -> None:
        self._left = _check(left)
        self._right = _check(right)
        self._emit_telemetry()

    def open_left(self, wait: bool = True) -> None:
        self.set_left(OPEN, wait)

    def close_left(self, wait: bool = True) -> None:
        self.set_left(CLOSED, wait)

    def open_right(self, wait: bool = True) -> None:
        self.set_right(OPEN, wait)

    def close_right(self, wait: bool = True) -> None:
        self.set_right(CLOSED, wait)

    def open(self, wait: bool = True) -> None:
        self.set_both(OPEN, OPEN, wait)

    def close(self, wait: bool = True) -> None:
        self.set_both(CLOSED, CLOSED, wait)

    def grab_cup(self, wait: bool = True) -> None:
        self.open(wait=True)
        self.set_both(50.0, 50.0, wait)

    def move_pose(self, pose_name: str, wait: bool = True) -> None:
        presets = {
            "open": (0.0, 0.0),
            "closed": (100.0, 100.0),
            "cup": (50.0, 50.0),
            "lid": (52.0, 52.0),
            "handshake": (35.0, 35.0),
            "release_wiggle": (0.0, 0.0),
            "grasp_gentle": (50.0, 50.0),
        }
        if pose_name not in presets:
            raise ValueError(f"Unknown simulated pose {pose_name!r}")
        l, r = presets[pose_name]
        self._grasped = pose_name in ("cup", "lid", "closed", "grasp_gentle", "handshake")
        self._sim_pressure_v = 2.10 if self._grasped else 2.80
        self._sim_tof_mm = 32.0 if self._grasped else 180.0
        self.set_both(l, r, wait=wait)

    def release_wiggle(self, wait: bool = True) -> None:
        self._grasped = False
        self._sim_pressure_v = 2.80
        self._sim_tof_mm = 180.0
        self.set_both(0.0, 0.0, wait=wait)

    def grasp_gentle(self, effort_pct: float = 40.0, wait: bool = True) -> None:
        self.effort = _check(effort_pct)
        self._grasped = True
        self._sim_pressure_v = max(0.5, 2.80 - 0.015 * self.effort)
        self._sim_tof_mm = 28.0
        self.set_both(50.0, 50.0, wait=wait)

    def handshake_grip(self, wait: bool = True) -> None:
        self.move_pose("handshake", wait=wait)

    def set_effort(self, percent: float, finger: int | None = None) -> None:
        self.effort = _check(percent)

    @property
    def sensors(self) -> dict[str, float]:
        return {"tof": self._sim_tof_mm, "pressure": self._sim_pressure_v}

    @property
    def tof_mm(self) -> float | None:
        return self._sim_tof_mm

    @property
    def pressure_v(self) -> float | None:
        return self._sim_pressure_v

    def is_grasped(self) -> bool:
        return self._grasped

    def set_speed(self, percent_per_s: float, finger: int | None = None) -> None:
        if percent_per_s <= 0:
            raise ValueError("speed must be > 0")
        self.speed = float(percent_per_s)

    def is_moving(self) -> bool:
        return False

    def stop(self) -> None:
        pass

    def identify(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def _emit_telemetry(self) -> None:
        from ui.telemetry import send

        send({
            "fingers": {"left": self._left, "right": self._right},
            "gripper_sensors": self.sensors,
            "grasped": self._grasped,
        })


class GripperNode:
    """Wraps a `HalberdFingers` (or `SimGripperBackend`) and serves it on the IPC bus with optional auto-reconnect."""

    def __init__(
        self,
        gripper: Any,
        bus: Bus,
        *,
        name: str = DEFAULT_NAME,
        reconnect_fn: Callable[[], Any] | None = None,
    ) -> None:
        self.gripper = gripper
        self.bus = bus
        self.name = name
        self._reconnect_fn = reconnect_fn
        self._lock = threading.Lock()
        self._reconnecting = False
        self._reconnect_attempts = 0
        self._connected = gripper is not None and bool(getattr(gripper, "is_connected", True))
        self.bus.register_service(SERVICE_GRIPPER_CMD, self._handle_cmd)
        self.publish_state()

    def _is_hw_connected(self) -> bool:
        if self.gripper is None:
            return False
        return bool(getattr(self.gripper, "is_connected", True))

    def try_reconnect(self) -> bool:
        """Attempt to reconnect BLE gripper via `reconnect_fn` when disconnected. Returns True if connected."""
        if self._is_hw_connected():
            self._connected = True
            return True
        if self._reconnect_fn is None:
            self._connected = False
            return False
        with self._lock:
            if self._is_hw_connected():
                self._connected = True
                return True
            self._reconnecting = True
            self._reconnect_attempts += 1
            old = self.gripper
        try:
            if old is not None:
                try:
                    old.disconnect()
                except Exception:
                    pass
            new_g = self._reconnect_fn()
            with self._lock:
                self.gripper = new_g
                self._connected = True
                self._reconnecting = False
                self._reconnect_attempts = 0
            print(f"[gripper_node] Reconnected to {self.name}!")
            self.publish_state()
            return True
        except Exception as exc:
            with self._lock:
                self._connected = False
                self._reconnecting = False
            print(f"[gripper_node] Reconnect attempt #{self._reconnect_attempts} failed: {exc}")
            self.publish_state()
            return False

    def state_dict(self) -> dict[str, Any]:
        g = self.gripper
        connected = self._is_hw_connected()
        self._connected = connected
        if not connected or g is None:
            return {
                "name": self.name,
                "connected": False,
                "reconnecting": self._reconnecting,
                "left": 0.0,
                "right": 0.0,
                "moving": False,
                "grasped": False,
                "sensors": {},
                "ts": time.time(),
            }
        sensors = dict(getattr(g, "sensors", {}) or {})
        grasped = bool(g.is_grasped()) if hasattr(g, "is_grasped") and callable(g.is_grasped) else False
        return {
            "name": self.name,
            "connected": True,
            "reconnecting": False,
            "left": float(g.left),
            "right": float(g.right),
            "moving": bool(g.is_moving()) if hasattr(g, "is_moving") and callable(g.is_moving) else False,
            "grasped": grasped,
            "sensors": sensors,
            "ts": time.time(),
        }

    def publish_state(self) -> dict[str, Any]:
        st = self.state_dict()
        self.bus.publish(TOPIC_GRIPPER_STATE, st)
        return st

    def _handle_cmd(self, params: dict[str, Any] | None) -> dict[str, Any]:
        params = params or {}
        op = str(params.get("op") or "status")
        wait = bool(params.get("wait", True))
        if op == "status":
            return self.state_dict()
        if not self._is_hw_connected() and self._reconnect_fn is not None:
            self.try_reconnect()
        with self._lock:
            if not self._is_hw_connected() or self.gripper is None:
                raise RuntimeError(f"Gripper {self.name!r} is disconnected (auto-reconnect pending)")
            try:
                if op == "set_both":
                    self.gripper.set_both(float(params["left"]), float(params["right"]), wait=wait)
                elif op == "set_left":
                    self.gripper.set_left(float(params["percent"]), wait=wait)
                elif op == "set_right":
                    self.gripper.set_right(float(params["percent"]), wait=wait)
                elif op == "open":
                    self.gripper.open(wait=wait)
                elif op == "close":
                    self.gripper.close(wait=wait)
                elif op == "grab_cup":
                    self.gripper.grab_cup(wait=wait)
                elif op == "open_left":
                    self.gripper.open_left(wait=wait)
                elif op == "close_left":
                    self.gripper.close_left(wait=wait)
                elif op == "open_right":
                    self.gripper.open_right(wait=wait)
                elif op == "close_right":
                    self.gripper.close_right(wait=wait)
                elif op == "move_pose":
                    self.gripper.move_pose(str(params["pose"]), wait=wait)
                elif op == "release_wiggle":
                    self.gripper.release_wiggle(wait=wait)
                elif op == "grasp_gentle":
                    self.gripper.grasp_gentle(float(params.get("effort", 40.0)), wait=wait)
                elif op == "handshake_grip":
                    self.gripper.handshake_grip(wait=wait)
                elif op == "set_speed":
                    self.gripper.set_speed(float(params["speed"]), finger=params.get("finger"))
                elif op == "set_effort":
                    self.gripper.set_effort(float(params["effort"]), finger=params.get("finger"))
                elif op == "stop":
                    self.gripper.stop()
                elif op == "identify":
                    self.gripper.identify()
                else:
                    raise ValueError(f"Unknown gripper command op={op!r}")
            except Exception:
                self._connected = self._is_hw_connected()
                raise
            return self.publish_state()


class BusGripperClient:
    """Drop-in replacement for `HalberdFingers` that forwards commands over the IPC bus."""

    def __init__(self, bus: Bus | None = None, *, timeout: float = 12.0) -> None:
        self._own_bus = bus is None
        self.bus = connect_bus(name="gripper-client") if bus is None else bus
        self.timeout = timeout
        self._cached = self.bus.get_latest(TOPIC_GRIPPER_STATE) or {"left": 0.0, "right": 0.0}
        self.bus.subscribe(TOPIC_GRIPPER_STATE, self._on_state)
        # Fetch live state immediately to verify the node is reachable
        self._cached = self._cmd("status")

    def _on_state(self, data: dict[str, Any]) -> None:
        if isinstance(data, dict):
            self._cached = data
            self._sync_sim_fingers()

    def _cmd(self, op: str, **kwargs: Any) -> dict[str, Any]:
        res = self.bus.call(SERVICE_GRIPPER_CMD, {"op": op, **kwargs}, timeout=self.timeout)
        if isinstance(res, dict):
            self._cached = res
            self._sync_sim_fingers()
        return res

    def _sync_sim_fingers(self) -> None:
        try:
            from sim.fairino.sim_objects import set_sim_fingers

            set_sim_fingers(float(self._cached.get("left", 0.0)), float(self._cached.get("right", 0.0)))
        except Exception:
            pass

    def __enter__(self) -> "BusGripperClient":
        return self

    def __exit__(self, *exc) -> None:
        self.disconnect()

    def open_left(self, wait: bool = True) -> None:
        self._cmd("open_left", wait=wait)

    def close_left(self, wait: bool = True) -> None:
        self._cmd("close_left", wait=wait)

    def open_right(self, wait: bool = True) -> None:
        self._cmd("open_right", wait=wait)

    def close_right(self, wait: bool = True) -> None:
        self._cmd("close_right", wait=wait)

    def open(self, wait: bool = True) -> None:
        self._cmd("open", wait=wait)

    def close(self, wait: bool = True) -> None:
        self._cmd("close", wait=wait)

    def grab_cup(self, wait: bool = True) -> None:
        self._cmd("grab_cup", wait=wait)

    def move_pose(self, pose_name: str, wait: bool = True) -> None:
        self._cmd("move_pose", pose=pose_name, wait=wait)

    def release_wiggle(self, wait: bool = True) -> None:
        self._cmd("release_wiggle", wait=wait)

    def grasp_gentle(self, effort_pct: float = 40.0, wait: bool = True) -> None:
        self._cmd("grasp_gentle", effort=_check(effort_pct), wait=wait)

    def handshake_grip(self, wait: bool = True) -> None:
        self._cmd("handshake_grip", wait=wait)

    def set_effort(self, percent: float, finger: int | None = None) -> None:
        self._cmd("set_effort", effort=_check(percent), finger=finger)

    @property
    def sensors(self) -> dict[str, float]:
        s = self._cached.get("sensors")
        return dict(s) if isinstance(s, dict) else {}

    @property
    def tof_mm(self) -> float | None:
        val = self.sensors.get("tof")
        return None if (val is None or val < 0.0) else float(val)

    @property
    def pressure_v(self) -> float | None:
        val = self.sensors.get("pressure")
        return None if val is None else float(val)

    @property
    def is_connected(self) -> bool:
        return bool(self._cached.get("connected", True))

    def is_grasped(self) -> bool:
        return bool(self._cached.get("grasped", False))

    def set_left(self, percent: float, wait: bool = True) -> None:
        self._cmd("set_left", percent=_check(percent), wait=wait)

    def set_right(self, percent: float, wait: bool = True) -> None:
        self._cmd("set_right", percent=_check(percent), wait=wait)

    def set_both(self, left: float, right: float, wait: bool = True) -> None:
        self._cmd("set_both", left=_check(left), right=_check(right), wait=wait)

    def set_speed(self, percent_per_s: float, finger: int | None = None) -> None:
        if percent_per_s <= 0:
            raise ValueError("speed must be > 0")
        self._cmd("set_speed", speed=float(percent_per_s), finger=finger)

    @property
    def left(self) -> float:
        return float(self._cached.get("left", 0.0))

    @property
    def right(self) -> float:
        return float(self._cached.get("right", 0.0))

    def is_moving(self) -> bool:
        st = self._cmd("status")
        return bool(st.get("moving", False))

    def stop(self) -> None:
        self._cmd("stop")

    def identify(self) -> None:
        self._cmd("identify")

    def disconnect(self) -> None:
        """Closes only the local bus client socket; the BLE node stays connected!"""
        if self._own_bus:
            self.bus.close()


def connect_gripper(
    name: str = DEFAULT_NAME,
    *,
    bus: Bus | None = None,
    prefer_bus: bool = True,
    sim: bool = False,
):
    """Connect to the Halberd gripper via the running `gripper_node` if available, else FakeHalberdFingers (sim) or BLE."""
    if prefer_bus:
        own_bus = bus is None
        b = None
        try:
            b = connect_bus(name="gripper-probe", auto_start=False) if own_bus else bus
            if b.has_service(SERVICE_GRIPPER_CMD):
                client = BusGripperClient(bus=b if not own_bus else None)
                if own_bus and b is not None:
                    b.close()
                print(f"[Gripper] Attached to persistent gripper_node ({name}): left {client.left:.0f}%, right {client.right:.0f}%")
                return client
        except Exception:
            pass
        finally:
            if own_bus and b is not None:
                b.close()

    if sim:
        from sim.fairino.fake_gripper import FakeHalberdFingers

        return FakeHalberdFingers.connect(name)

    print(f"[Gripper] Connecting directly to {name} over BLE (scan ~5 s; run scripts/gripper_node.py to keep warm)...")
    return HalberdFingers.connect(name)


def main() -> None:
    p = argparse.ArgumentParser(description="Persistent Halberd BLE gripper node on the IPC bus.")
    p.add_argument("--name", default=DEFAULT_NAME, help=f"BLE gripper name (default {DEFAULT_NAME})")
    p.add_argument("--address", default=None, help="optional explicit BLE MAC/UUID address")
    p.add_argument("--sim", action="store_true", help="run with a simulated in-memory gripper (no BLE hardware)")
    p.add_argument("--bus", default=None, help="bus address host:port (default 127.0.0.1:7667)")
    p.add_argument("--hz", type=float, default=5.0, help="heartbeat state/sensor publish rate [Hz] (default 5.0)")
    p.add_argument("--no-reconnect", action="store_true", help="disable automatic BLE reconnection on drop")
    args = p.parse_args()

    reconnect_fn: Callable[[], Any] | None = None
    initial_gripper: Any = None
    if args.sim:
        initial_gripper = SimGripperBackend(name=args.name)
        print(f"[gripper_node] Using simulated gripper ({args.name})")
    else:
        def _connect_ble():
            return HalberdFingers.connect(name=args.name, address=args.address)

        if not args.no_reconnect:
            reconnect_fn = _connect_ble

    node: GripperNode | None = None
    try:
        # Join the IPC bus BEFORE the ~5 s BLE scan so task clients never see a missing service and race BLE.
        with connect_bus(args.bus, name="gripper_node") as bus:
            node = GripperNode(initial_gripper, bus, name=args.name, reconnect_fn=reconnect_fn)
            print(f"[gripper_node] Serving {SERVICE_GRIPPER_CMD!r} and publishing {TOPIC_GRIPPER_STATE!r} (Ctrl+C to stop)")
            if not args.sim:
                print(f"[gripper_node] Scanning for {args.name} over BLE...")
                if node.try_reconnect() and node.gripper is not None:
                    print(f"[gripper_node] Connected to {args.name}: left={node.gripper.left:.0f}%, right={node.gripper.right:.0f}%")
                elif args.no_reconnect:
                    raise RuntimeError(f"Failed to connect to BLE gripper {args.name!r}")
                else:
                    print("[gripper_node] Initial BLE connect failed; staying online and retrying automatically...")

            period = 1.0 / max(args.hz, 0.2)
            backoff = 1.0
            last_reconnect = 0.0
            while True:
                time.sleep(period)
                st = node.publish_state()
                if not st.get("connected", True) and reconnect_fn is not None:
                    now = time.monotonic()
                    if now - last_reconnect >= backoff:
                        last_reconnect = now
                        if node.try_reconnect():
                            backoff = 1.0
                        else:
                            backoff = min(backoff * 1.6, 5.0)
    except KeyboardInterrupt:
        print("\n[gripper_node] Stopping...")
    finally:
        if node is not None and node.gripper is not None:
            try:
                node.gripper.disconnect()
            except Exception:
                pass


if __name__ == "__main__":
    main()
