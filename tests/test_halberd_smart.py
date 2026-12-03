"""Unit tests for smart Halberd firmware driver features, sensors, named poses, and BLE auto-reconnect."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from airo_robots.grippers.hardware.halberd_ble.client import CommandStatus
from airo_robots.grippers.hardware.halberd_ble.protocol import AxisDescriptor

from ipc.bus import Bus, BusServer
from robot.gripper_node import BusGripperClient, GripperNode, SimGripperBackend
from robot.halberd_gripper import HalberdFingers


@dataclass
class _SensorDesc:
    name: str
    unit: str = ""


class _RichFakeClient:
    def __init__(self, gripper):
        self.g = gripper
        self.is_connected = True
        self.sent_moves: list[dict[int, float]] = []
        self.sent_poses: list[str] = []
        self._seq = 0

    def move_axes(self, targets):
        self._seq += 1
        self.sent_moves.append(dict(targets))
        self.g.pos.update(targets)
        return self._seq

    def move_pose(self, pose_name: str):
        self._seq += 1
        self.sent_poses.append(pose_name)
        presets = {"open": (0.0, 0.0), "closed": (100.0, 100.0), "cup": (50.0, 50.0),
                   "lid": (52.0, 52.0), "handshake": (35.0, 35.0),
                   "release_wiggle": (0.0, 0.0), "grasp_gentle": (48.0, 48.0)}
        if pose_name in presets:
            self.g.pos[0], self.g.pos[1] = presets[pose_name]
        self.g.grasped = pose_name in ("cup", "lid", "closed", "grasp_gentle", "handshake")
        return self._seq

    def is_command_terminal(self, seq):
        return True

    def command_status(self, seq):
        return CommandStatus.DONE if self.is_connected else CommandStatus.FAILED


class _RichFakeGripper:
    def __init__(self, with_smart_poses: bool = True, tof: float = 38.0, pressure: float = 2.45):
        self.axes = (AxisDescriptor(0, 0.0, 100.0, 400.0), AxisDescriptor(1, 0.0, 100.0, 400.0))
        self.poses = (
            ("open", "closed", "cup", "lid", "handshake", "release_wiggle", "grasp_gentle")
            if with_smart_poses
            else ("open", "closed")
        )
        self.sensors = (_SensorDesc("tof", "mm"), _SensorDesc("pressure", "V"))
        self._tof = tof
        self._pressure = pressure
        self.pos = {0: 0.0, 1: 0.0}
        self.grasped = False
        self.speeds: dict[int, float] = {}
        self.efforts: dict[int, float] = {}
        self.client = _RichFakeClient(self)

    @property
    def positions(self):
        return (self.pos[0], self.pos[1])

    @property
    def sensor_values(self):
        return (self._tof, self._pressure)

    def is_an_object_grasped(self):
        return self.grasped

    def is_moving(self):
        return False

    def set_speed(self, axis, speed):
        self.speeds[axis] = speed

    def set_effort(self, axis, effort):
        self.efforts[axis] = effort

    def stop(self):
        pass

    def identify(self):
        pass

    def disconnect(self):
        self.client.is_connected = False


def test_halberd_smart_poses_and_sensors():
    raw = _RichFakeGripper(with_smart_poses=True, tof=32.5, pressure=2.15)
    f = HalberdFingers(raw)
    assert f.sensors == {"tof": 32.5, "pressure": 2.15}
    assert f.tof_mm == pytest.approx(32.5)
    assert f.pressure_v == pytest.approx(2.15)
    assert f.is_grasped() is False

    f.grasp_gentle(effort_pct=55.0)
    assert raw.efforts == {0: 55.0, 1: 55.0}
    assert raw.client.sent_poses[-1] == "grasp_gentle"
    assert f.is_grasped() is True

    f.release_wiggle()
    assert raw.client.sent_poses[-1] == "release_wiggle"
    assert (f.left, f.right) == (0.0, 0.0)
    assert f.is_grasped() is False

    f.handshake_grip()
    assert raw.client.sent_poses[-1] == "handshake"
    assert (f.left, f.right) == (35.0, 35.0)


def test_halberd_graceful_fallback_on_legacy_firmware():
    raw = _RichFakeGripper(with_smart_poses=False, tof=-1.0, pressure=2.9)
    f = HalberdFingers(raw)
    assert f.tof_mm is None  # -1 mm sentinel -> None
    assert f.pressure_v == pytest.approx(2.9)

    # Software fallback when firmware does not declare release_wiggle / grasp_gentle
    f.grasp_gentle(effort_pct=30.0)
    assert raw.client.sent_poses == []
    assert (f.left, f.right) == (50.0, 50.0)

    f.release_wiggle()
    assert raw.client.sent_poses == []
    assert (f.left, f.right) == (0.0, 0.0)
    assert len(raw.client.sent_moves) >= 4


def test_gripper_node_auto_reconnect_and_bus_smart_ops():
    g1 = HalberdFingers(_RichFakeGripper(tof=41.0, pressure=2.4))
    g2 = HalberdFingers(_RichFakeGripper(tof=25.0, pressure=1.9))
    reconnect_calls = {"n": 0}

    def _reconnect():
        reconnect_calls["n"] += 1
        return g2

    with BusServer(port=0) as srv, Bus(srv.address, name="gnode") as b_node, Bus(srv.address, name="gcli") as b_cli:
        node = GripperNode(g1, b_node, name="MEGAGRIPPER", reconnect_fn=_reconnect)
        cli = BusGripperClient(b_cli)

        assert cli.is_connected is True
        assert cli.tof_mm == pytest.approx(41.0)
        cli.grasp_gentle(effort_pct=45.0)
        assert cli.is_grasped() is True

        # Simulate sudden BLE drop -> next command auto-reconnects seamlessly to g2!
        g1._g.client.is_connected = False
        st_dropped = node.publish_state()
        assert st_dropped["connected"] is False

        cli.release_wiggle()
        assert reconnect_calls["n"] == 1
        assert cli.is_connected is True
        assert cli.tof_mm == pytest.approx(25.0)
        assert (cli.left, cli.right) == (0.0, 0.0)


def test_sim_gripper_backend_and_bench_script(tmp_path):
    from scripts.gripper_bench import run_benchmark, save_benchmark_csv, save_benchmark_plot

    g = SimGripperBackend("SIM_BENCH")
    res = run_benchmark(g, cycles=2, speed=200.0)
    assert len(res["records"]) == 8
    assert set(res["summary"]) == {"open", "cup_50", "closed_100", "release_wiggle"}
    csv_p = save_benchmark_csv(res, tmp_path / "bench.csv")
    png_p = save_benchmark_plot(res, tmp_path / "bench.png")
    assert csv_p.exists() and csv_p.stat().st_size > 100
    assert png_p.exists() and png_p.stat().st_size > 1000


def test_smart_firmware_source_declares_expected_poses_and_sensors():
    src = (Path(__file__).resolve().parents[1] / "firmware/halberd/src/main.cpp").read_text()
    for token in ("release_wiggle", "grasp_gentle", "handshake", "HalberdGripperSensor", "setGrasped", "PIN_BUTTON1"):
        assert token in src
