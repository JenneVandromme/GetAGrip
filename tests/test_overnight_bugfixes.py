"""Regression tests for overnight bugfixes across gripper sim, IPC bus, perception node, and table_demo."""

from __future__ import annotations

import time
import numpy as np
import pytest

from ipc.bus import Bus, BusServer
from robot.gripper_node import GripperNode
from sim.fairino.fake_gripper import FakeHalberdFingers
from tasks.perception_client import BusPerceptionClient
from tasks.table_demo import ObjectPose, clean_the_table, set_the_table
from vision.node import TOPIC_HANDS, PerceptionNode


def test_fake_halberd_is_moving_is_callable_method_and_works_in_gripper_node():
    with FakeHalberdFingers("SIM_TEST") as g:
        assert callable(g.is_moving)
        assert g.is_moving() is False
        with pytest.raises(ValueError):
            g.set_speed(0)
        g.set_speed(200.0)
        g.set_both(50.0, 50.0, wait=False)
        assert isinstance(g.is_moving(), bool)
        with BusServer(port=0) as srv, Bus(srv.address, name="node") as bus:
            node = GripperNode(g, bus, name="SIM_TEST")
            st = node.state_dict()
            assert "moving" in st and isinstance(st["moving"], bool)


def test_bus_callback_internal_typeerror_is_not_double_invoked():
    calls = {"n": 0}

    def bad_three_arg_cb(topic, data, env):
        calls["n"] += 1
        _ = 1 + "not_an_int"  # intentional internal TypeError

    with BusServer(port=0) as srv, Bus(srv.address, name="sub") as b_sub, Bus(srv.address, name="pub") as b_pub:
        b_sub.subscribe("test/err", bad_three_arg_cb)
        time.sleep(0.05)
        b_pub.publish("test/err", {"x": 1})
        time.sleep(0.1)
    assert calls["n"] == 1


def test_perception_node_survives_transient_camera_read_error():
    class _FlakyCam:
        K = np.eye(3)
        stamp = 0.0

        def __init__(self):
            self.n = 0

        def read(self):
            self.n += 1
            if self.n == 1:
                raise RuntimeError("transient USB glitch")
            return np.zeros((64, 64, 3), dtype=np.uint8)

        def close(self):
            pass

    with BusServer(port=0) as srv, Bus(srv.address, name="pnode") as bus:
        cam = _FlakyCam()
        with PerceptionNode(
            bus,
            camera_spec="mock",
            cam=cam,
            enable_objects=False,
            enable_hands=False,
            show=False,
        ) as node:
            assert node.step_once() is True  # survives transient read error
            assert node._consecutive_read_errors == 1
            assert node.step_once() is True  # recovers on next frame
            assert node._consecutive_read_errors == 0


def test_bus_perception_sample_hand_y_uses_subscribed_cache(monkeypatch):
    with BusServer(port=0) as srv, Bus(srv.address, name="pub") as b_pub, Bus(srv.address, name="cli") as b_cli:
        cli = BusPerceptionClient(b_cli)
        b_pub.publish(TOPIC_HANDS, {"palm_y": 120.0, "hand_size": 80.0, "ts": time.time()})
        time.sleep(0.08)

        rpc_calls = {"n": 0}
        orig_get_latest = b_cli.get_latest

        def _spy_get_latest(*a, **kw):
            rpc_calls["n"] += 1
            return orig_get_latest(*a, **kw)

        monkeypatch.setattr(b_cli, "get_latest", _spy_get_latest)
        res = cli.sample_hand_y()
        assert res == (120.0, 80.0)
        assert rpc_calls["n"] == 0


def test_set_and_clean_table_survive_per_object_ik_error_and_stack_only_with_onderlegger(monkeypatch):
    import tasks.table_demo as demo_mod

    seen_calls: list[tuple[str, float]] = []

    def flaky_move(robot, gripper, label, from_pose, to_pose, table_z, **kw):
        seen_calls.append((label, float(kw.get("place_stack_z_m", 0.0))))
        if label == "coffee_cup":
            raise RuntimeError("Plan failed IK/joint-limit check: cup unreachable")
        return True

    monkeypatch.setattr(demo_mod, "move_object", flaky_move)

    # No onderleggertje on table -> paper_plate should NOT get stack Z offset; coffee_cup error must not crash!
    poses = {
        "paper_plate": ObjectPose(-0.2, -0.4),
        "coffee_cup": ObjectPose(0.9, -0.9),
        "paper_napkin": ObjectPose(0.2, -0.4, yaw=0.1),
    }
    start = dict(poses)
    set_the_table(None, None, poses, -0.07)
    assert ("paper_plate", 0.0) in seen_calls
    assert poses["paper_plate"] == demo_mod.TABLE_SETTING_TARGETS["paper_plate"]
    assert poses["paper_napkin"] == demo_mod.TABLE_SETTING_TARGETS["paper_napkin"]
    assert poses["coffee_cup"] == start["coffee_cup"]  # unchanged after failure

    # Cleanup also survives coffee_cup IK error and returns remaining objects
    clean_the_table(None, None, poses, start, -0.07)
    assert poses["paper_plate"] == start["paper_plate"]
    assert poses["paper_napkin"] == start["paper_napkin"]
