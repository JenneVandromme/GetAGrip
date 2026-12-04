"""Tests for the IPC bus (`ipc/bus.py`), persistent nodes (`vision/node.py`, `robot/gripper_node.py`),
and the 3-layer `TableDemoPipeline` running over the bus.
"""

from __future__ import annotations

import threading
import time
import numpy as np
import pytest

from ipc.bus import Bus, BusRPCError, BusServer
from robot.gripper_node import BusGripperClient, GripperNode, SimGripperBackend, TOPIC_GRIPPER_STATE
from tasks.hard_code_per_object import ScrapeGraspConfig
from tasks.perception_client import BusPerceptionClient
from tasks.table_demo import TOPIC_TASK_STATE, run_demo
from vision.api import SeenObject
from vision.calibration import TableCalibration
from vision.hands import Hand
from vision.node import PerceptionNode, TOPIC_GESTURES, TOPIC_OBJECTS


def test_bus_pubsub_latched_and_rpc():
    with BusServer(port=0) as srv:
        with Bus(srv.address, name="node-a", auto_start=False) as a, Bus(srv.address, name="node-b", auto_start=False) as b:
            received: list[tuple[str, dict]] = []
            ev = threading.Event()

            def _on_vision(topic: str, data: dict, _env: dict) -> None:
                received.append((topic, data))
                if len(received) >= 2:
                    ev.set()

            b.subscribe("vision/*", _on_vision)
            time.sleep(0.02)

            a.publish("vision/gestures", {"pose": "thumbs_up"})
            a.publish("vision/objects", [{"label": "coffee_cup"}])
            assert ev.wait(timeout=1.0)
            assert [t for t, _ in received] == ["vision/gestures", "vision/objects"]

            # Latched value works even for a newly connected client
            with Bus(srv.address, name="node-c", auto_start=False) as c:
                assert c.get_latest("vision/gestures") == {"pose": "thumbs_up"}
                assert c.get_latest("nonexistent", default=42) == 42

            # Request / Reply RPC
            a.register_service("math/add", lambda p: p["x"] + p["y"])
            assert b.has_service("math/add")
            assert b.call("math/add", {"x": 7, "y": 5}) == 12

            # Error propagation over RPC
            def _boom(_p):
                raise ValueError("bad input")

            a.register_service("math/boom", _boom)
            with pytest.raises(BusRPCError, match="ValueError: bad input"):
                b.call("math/boom", {})

            # Unregistered service fails immediately
            with pytest.raises(BusRPCError, match="not registered"):
                b.call("missing/svc", {})


def test_gripper_node_and_bus_client():
    with BusServer(port=0) as srv:
        with Bus(srv.address, name="gripper_node", auto_start=False) as node_bus, \
             Bus(srv.address, name="task", auto_start=False) as task_bus:
            backend = SimGripperBackend("TEST_GRIPPER")
            _node = GripperNode(backend, node_bus, name="TEST_GRIPPER")
            client = BusGripperClient(bus=task_bus)

            assert client.left == 0.0 and client.right == 0.0
            client.set_both(35.0, 75.0)
            assert client.left == 35.0 and client.right == 75.0
            assert backend.left == 35.0 and backend.right == 75.0

            client.close()
            assert client.left == 100.0 and client.right == 100.0

            client.open_left()
            assert client.left == 0.0 and client.right == 100.0

            client.set_speed(200.0)
            assert backend.speed == 200.0

            latched = task_bus.get_latest(TOPIC_GRIPPER_STATE)
            assert latched["left"] == 0.0 and latched["right"] == 100.0


def test_perception_node_and_pipeline_over_bus():
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    T = np.array([
        [1.0, 0.0, 0.0, 0.1],
        [0.0, -1.0, 0.0, -0.5],
        [0.0, 0.0, -1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    tcal = TableCalibration(
        H=np.eye(3).tolist(), image_size=(640, 480), rms_error_mm=0.0, n_points=8,
        table_z=-0.07, T_base_cam=T.tolist(),
    )

    class _FakeCam:
        def __init__(self):
            self.K = K

        def read(self):
            return np.zeros((480, 640, 3), dtype=np.uint8)

        def read_depth(self):
            return np.full((480, 640), 0.90, dtype=np.float32)

        def close(self):
            pass

    def _seen(label: str, xy, table_z: float = -0.07, yaw: float | None = None) -> SeenObject:
        T_obj = np.eye(4)
        T_obj[:3, 3] = [xy[0], xy[1], table_z + 0.005]
        fp = np.array([
            [xy[0] - 0.04, xy[1] - 0.04],
            [xy[0] + 0.04, xy[1] - 0.04],
            [xy[0] + 0.04, xy[1] + 0.04],
            [xy[0] - 0.04, xy[1] + 0.04],
        ])
        return SeenObject(label, 0.95, T_obj, (0.08, 0.08, 0.005), yaw, table_z, fp, time.time())

    class _FakeLocator:
        def get_objects(self, labels=None, frames=None):
            return [
                _seen("onderleggertje", (0.25, -0.60)),
                _seen("paper_plate", (-0.25, -0.65)),
                _seen("paper_napkin", (0.30, -0.35), yaw=0.25),
                _seen("coffee_cup", (-0.30, -0.35)),
            ]

    def _thumbs_up_hand() -> Hand:
        pts = np.zeros((21, 2), dtype=float)
        pts[0], pts[9], pts[2], pts[4] = [300.0, 400.0], [300.0, 300.0], [300.0, 320.0], [300.0, 220.0]
        w = np.zeros((21, 3), dtype=float)
        for mcp, pip, tip_i in [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]:
            w[mcp], w[pip], w[tip_i] = [0.0, 0.05, 0.0], [0.0, 0.06, 0.0], [0.0, 0.04, 0.0]
        w[3], w[4], w[17] = [0.05, 0.02, 0.0], [0.09, 0.05, 0.0], [-0.04, 0.04, 0.0]
        return Hand(pts, np.zeros(21), "Right", 0.99, w)

    class _FakeHandDet:
        mirrored = False

        def __init__(self):
            self._step = 0

        def __call__(self, img, t=None):
            self._step += 1
            time.sleep(0.002)
            # Release every 3rd frame so PoseHold can fire repeated thumbs_up events
            return [] if (self._step % 3 == 0) else [_thumbs_up_hand()]

        def close(self):
            pass

    from tests.test_table_demo import _FakeRobot

    with BusServer(port=0) as srv:
        with Bus(srv.address, name="perception_node", auto_start=False) as p_bus, \
             Bus(srv.address, name="gripper_node", auto_start=False) as g_bus, \
             Bus(srv.address, name="task_pipeline", auto_start=False) as t_bus:

            p_node = PerceptionNode(
                p_bus,
                cam=_FakeCam(),
                locator=_FakeLocator(),
                hand_det=_FakeHandDet(),
                table_calib=tcal,
                mirror=False,
                hold_time=0.001,
                show=False,
            )
            p_node.hold.dropout = 0.0
            _g_node = GripperNode(SimGripperBackend(), g_bus)

            p_client = BusPerceptionClient(t_bus)
            g_client = BusGripperClient(t_bus)

            phases: list[str] = []
            t_bus.subscribe(TOPIC_TASK_STATE, lambda d: phases.append(d["phase"]))

            # Background thread stepping the perception node so it publishes gesture events
            stop_p = threading.Event()

            def _pump():
                while not stop_p.is_set():
                    p_node.step_once()
                    time.sleep(0.005)

            pump_thread = threading.Thread(target=_pump, daemon=True)
            pump_thread.start()
            try:
                cfg = ScrapeGraspConfig(finger_speed=1000.0, arm_lag=0.0, finger_delay=0.0, period=0.008)
                start_poses, final_poses = run_demo(
                    _FakeRobot(),
                    g_client,
                    p_client.get_objects,
                    gestures=p_client,
                    cfg=cfg,
                    bus=t_bus,
                    rescan_each_move=False,
                )
            finally:
                stop_p.set()
                pump_thread.join(timeout=0.5)
                p_node.close()

            assert set(start_poses.keys()) == {"onderleggertje", "paper_plate", "paper_napkin", "coffee_cup"}
            assert final_poses == start_poses
            assert t_bus.get_latest(TOPIC_OBJECTS) is not None
            assert t_bus.get_latest(TOPIC_GESTURES)["pose"] == "thumbs_up"
            assert phases == ["wait_start", "scan_table", "set_table", "interactive", "cleanup", "done"]
