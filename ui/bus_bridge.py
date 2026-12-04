"""IPC Bus bridge for the G.R.I.P. Control UI server.

Connects lazily (auto_start=False) to the GetAGrip IPC bus (127.0.0.1:7667), streams live
`task/state`, `task/prompt`, `vision/gestures`, `vision/objects`, and `gripper/state` updates
to connected browser clients via Server-Sent Events (`event: bus`), and handles direct
gripper control pad commands (`POST /api/gripper/cmd`) + 1-click stack launches.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from ipc.bus import Bus, BusError, connect_bus
from robot.gripper_node import SERVICE_GRIPPER_CMD, TOPIC_GRIPPER_STATE
from vision.node import (
    SERVICE_SCAN_OBJECTS,
    TOPIC_GESTURES,
    TOPIC_OBJECTS,
    TOPIC_TASK_PROMPT,
)

TOPIC_TASK_STATE = "task/state"


class BusBridge:
    """Background IPC bus observer + RPC gateway for `ui/server.py`."""

    def __init__(self, hub: Any, twin: Any = None, *, bus_addr: str | tuple[str, int] | None = None) -> None:
        self._hub = hub
        self._twin = twin
        self._bus_addr = bus_addr
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._bus: Bus | None = None
        self._thread: threading.Thread | None = None

        self._bus_online = False
        self._services: dict[str, str] = {}
        self._clients: list[str] = []
        self._phase = "idle"
        self._prompt = ""
        self._last_gesture: dict[str, Any] | None = None
        self._gripper: dict[str, Any] = {
            "connected": False,
            "left": 0.0,
            "right": 0.0,
            "moving": False,
            "grasped": False,
            "sensors": {},
        }
        self._vision_count = 0

    def start(self) -> "BusBridge":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="ui-bus-bridge")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        b = self._bus
        self._bus = None
        if b is not None:
            try:
                b.close()
            except Exception:
                pass

    def status(self) -> dict[str, Any]:
        with self._lock:
            services = dict(self._services)
            return {
                "bus_online": self._bus_online,
                "nodes": {
                    "perception": SERVICE_SCAN_OBJECTS in services or any("perception" in c for c in self._clients),
                    "gripper": SERVICE_GRIPPER_CMD in services,
                },
                "services": sorted(services.keys()),
                "clients": list(self._clients),
                "phase": self._phase,
                "prompt": self._prompt,
                "gesture": dict(self._last_gesture) if self._last_gesture else None,
                "gripper": dict(self._gripper),
                "vision_objects": self._vision_count,
                "ts": time.time(),
            }

    def _emit_status(self) -> None:
        if self._hub is not None:
            self._hub.send("bus", self.status())

    def _on_msg(self, topic: str, data: Any, _env: dict[str, Any]) -> None:
        changed = False
        with self._lock:
            if topic == TOPIC_TASK_STATE and isinstance(data, dict):
                self._phase = str(data.get("phase") or "idle")
                changed = True
            elif topic == TOPIC_TASK_PROMPT:
                self._prompt = str(data.get("prompt") if isinstance(data, dict) else data or "")
                changed = True
            elif topic == TOPIC_GESTURES and isinstance(data, dict):
                self._last_gesture = {
                    "pose": data.get("pose"),
                    "xy": data.get("xy"),
                    "ts": float(data.get("ts") or time.time()),
                }
                changed = True
            elif topic == TOPIC_OBJECTS and isinstance(data, list):
                self._vision_count = len(data)
                changed = True
            elif topic == TOPIC_GRIPPER_STATE and isinstance(data, dict):
                self._gripper = {
                    "name": data.get("name", "MEGAGRIPPER"),
                    "connected": bool(data.get("connected", True)),
                    "left": float(data.get("left", 0.0)),
                    "right": float(data.get("right", 0.0)),
                    "moving": bool(data.get("moving", False)),
                    "grasped": bool(data.get("grasped", False)),
                    "sensors": dict(data.get("sensors") or {}),
                    "ts": float(data.get("ts") or time.time()),
                }
                changed = True

        if topic == TOPIC_GRIPPER_STATE and isinstance(data, dict) and self._twin is not None:
            with self._twin.lock:
                self._twin.fingers.update({"left": float(data.get("left", 0.0)), "right": float(data.get("right", 0.0))})
                if isinstance(data.get("sensors"), dict):
                    self._twin.gripper_sensors = dict(data["sensors"])
                if "grasped" in data:
                    self._twin.grasped = bool(data["grasped"])

        if changed:
            self._emit_status()

    def _attach(self) -> Bus | None:
        try:
            b = connect_bus(self._bus_addr, name="ui-cockpit", auto_start=False, connect_timeout=0.5)
        except (BusError, OSError):
            return None
        for topic in (TOPIC_TASK_STATE, TOPIC_TASK_PROMPT, TOPIC_GESTURES, TOPIC_OBJECTS, TOPIC_GRIPPER_STATE):
            b.subscribe(topic, self._on_msg)
        # Hydrate latched state immediately
        for topic in (TOPIC_TASK_STATE, TOPIC_TASK_PROMPT, TOPIC_GRIPPER_STATE, TOPIC_OBJECTS):
            try:
                latched = b.get_latest(topic)
                if latched is not None:
                    self._on_msg(topic, latched, {})
            except Exception:
                pass
        return b

    def _loop(self) -> None:
        last_snap: tuple | None = None
        while not self._stop.is_set():
            if self._bus is None:
                b = self._attach()
                if b is None:
                    with self._lock:
                        was = self._bus_online
                        self._bus_online = False
                        self._services = {}
                        self._clients = []
                    if was:
                        self._emit_status()
                    self._stop.wait(1.5)
                    continue
                self._bus = b
                with self._lock:
                    self._bus_online = True

            try:
                info = self._bus.info(timeout=1.0)
                svcs = dict(info.get("services") or {})
                clients = list(info.get("clients") or [])
                snap = (True, tuple(sorted(svcs.items())), tuple(clients))
                with self._lock:
                    self._bus_online = True
                    self._services = svcs
                    self._clients = clients
                if snap != last_snap:
                    last_snap = snap
                    self._emit_status()
            except Exception:
                b = self._bus
                self._bus = None
                if b is not None:
                    try:
                        b.close()
                    except Exception:
                        pass
                with self._lock:
                    self._bus_online = False
                    self._services = {}
                    self._clients = []
                last_snap = None
                self._emit_status()

            self._stop.wait(1.5)

    def send_gripper_cmd(self, req: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Forward interactive gripper pad command to `gripper_node` on the bus (or SIM preview fallback)."""
        op = str(req.get("op") or "status")
        params: dict[str, Any] = {"op": op, "wait": bool(req.get("wait", False))}
        for key in ("left", "right", "percent", "speed", "effort", "pose"):
            if key in req and req[key] is not None:
                params[key] = req[key]

        b = self._bus
        if b is not None and b.has_service(SERVICE_GRIPPER_CMD):
            try:
                res = b.call(SERVICE_GRIPPER_CMD, params, timeout=5.0)
                if isinstance(res, dict):
                    self._on_msg(TOPIC_GRIPPER_STATE, res, {})
                return {"ok": True, "source": "bus", "state": res}, 200
            except Exception as exc:
                return {"error": str(exc)}, 502

        # Fallback when gripper_node isn't running: drive the 3D hologram / sim fingers directly
        if self._twin is not None:
            l_cur = float(self._twin.fingers.get("left", 0.0))
            r_cur = float(self._twin.fingers.get("right", 0.0))
            if op == "open" or op == "release_wiggle":
                l_cur, r_cur = 0.0, 0.0
            elif op == "close":
                l_cur, r_cur = 100.0, 100.0
            elif op in ("grab_cup", "grasp_gentle"):
                l_cur, r_cur = 50.0, 50.0
            elif op == "handshake_grip":
                l_cur, r_cur = 35.0, 35.0
            elif op == "set_both":
                l_cur = max(0.0, min(100.0, float(req.get("left", l_cur))))
                r_cur = max(0.0, min(100.0, float(req.get("right", r_cur))))
            elif op == "set_left":
                l_cur = max(0.0, min(100.0, float(req.get("percent", l_cur))))
            elif op == "set_right":
                r_cur = max(0.0, min(100.0, float(req.get("percent", r_cur))))
            elif op in ("identify", "stop", "status"):
                pass
            else:
                return {"error": f"No gripper_node running on bus (unsupported preview op={op!r})"}, 409

            with self._twin.lock:
                self._twin.fingers.update({"left": l_cur, "right": r_cur})
            try:
                from sim.fairino.sim_objects import set_sim_fingers

                set_sim_fingers(l_cur, r_cur)
            except Exception:
                pass
            if self._hub is not None:
                self._hub.send("pose", self._twin.frame())
            return {"ok": True, "source": "sim_preview", "state": {"left": l_cur, "right": r_cur}}, 200

        return {"error": "No gripper_node connected on IPC bus"}, 503
