"""Tests for G.R.I.P. Mission Cockpit: IPC BusBridge, gripper control API, and frontend assets."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from ipc.bus import Bus, BusServer
from robot.gripper_node import GripperNode, SimGripperBackend
from ui.bus_bridge import BusBridge


class _FakeHub:
    def __init__(self):
        self.events: list[tuple[str, dict]] = []

    def send(self, event: str, data):
        self.events.append((event, data))


class _FakeTwin:
    def __init__(self):
        self.lock = threading.Lock()
        self.fingers = {"left": 0.0, "right": 0.0}
        self.gripper_sensors: dict[str, float] = {}
        self.grasped = False

    def frame(self):
        return {"fingers": dict(self.fingers), "gripper_sensors": dict(self.gripper_sensors), "grasped": self.grasped}


def test_bus_bridge_streams_phase_gestures_and_drives_gripper_node():
    hub = _FakeHub()
    twin = _FakeTwin()
    with BusServer(port=0) as srv:
        with Bus(srv.address, name="gnode") as b_g, Bus(srv.address, name="demo") as b_demo:
            GripperNode(SimGripperBackend("SIM_UI"), b_g, name="SIM_UI")
            bridge = BusBridge(hub, twin, bus_addr=srv.address).start()
            try:
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and not bridge.status()["nodes"]["gripper"]:
                    time.sleep(0.05)

                st = bridge.status()
                assert st["bus_online"] is True
                assert st["nodes"]["gripper"] is True

                b_demo.publish("task/state", {"phase": "set_table", "poses": {}, "table_z": -0.07})
                b_demo.publish("task/prompt", {"prompt": "Setting the table"})
                b_demo.publish("vision/gestures", {"pose": "thumbs_up", "xy": None, "ts": time.time()})
                time.sleep(0.15)

                st2 = bridge.status()
                assert st2["phase"] == "set_table"
                assert st2["prompt"] == "Setting the table"
                assert st2["gesture"]["pose"] == "thumbs_up"

                res, code = bridge.send_gripper_cmd({"op": "set_both", "left": 45, "right": 65, "wait": True})
                assert code == 200
                assert res["source"] == "bus"
                assert twin.fingers["left"] == 45.0
                assert twin.fingers["right"] == 65.0
                assert any(ev == "bus" for ev, _ in hub.events)
            finally:
                bridge.stop()


def test_bus_bridge_sim_preview_fallback_when_no_bus_running():
    hub = _FakeHub()
    twin = _FakeTwin()
    bridge = BusBridge(hub, twin, bus_addr=("127.0.0.1", 1))
    res, code = bridge.send_gripper_cmd({"op": "grab_cup"})
    assert code == 200
    assert res["source"] == "sim_preview"
    assert twin.fingers == {"left": 50.0, "right": 50.0}

    res2, code2 = bridge.send_gripper_cmd({"op": "open"})
    assert code2 == 200
    assert twin.fingers == {"left": 0.0, "right": 0.0}


def test_ui_server_imports_and_cockpit_assets_exist():
    import ui.server  # noqa: F401

    static = Path(__file__).resolve().parents[1] / "ui" / "static"
    html = (static / "index.html").read_text()
    app_js = (static / "app.js").read_text()
    audio_js = (static / "audio.js").read_text()
    assert "phase-steps" in html and "grip-pad" in html and "btn-stack" in html and "btn-present" in html
    assert "/api/gripper/cmd" in app_js and "/api/stack/launch" in app_js and "createAudioEngine" in app_js
    assert "speechSynthesis" in audio_js and "AudioContext" in audio_js
