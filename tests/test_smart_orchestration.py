"""Tests for collision-aware approach ranking, smart gripper handshake, async open-palm pause, and visual retry."""

from __future__ import annotations

import threading
import time

import numpy as np

from ipc.bus import Bus, BusServer
from tasks.collision_planner import (
    TableObstacle,
    cup_approach_clearance_m,
    obstacles_from_poses,
    rank_cup_approach_dirs,
    rank_scrape_outward_dirs,
    scrape_clearance_m,
)
from tasks.handshake import _set_handshake_fingers, friendly_nod
from tasks.motion_executor import ObjectPose, grab_object
from tasks.table_demo import OpenPalmPauseMonitor, set_the_table
from vision.api import SeenObject


def test_scrape_collision_planner_avoids_adjacent_obstacle():
    # Plate at (0, -0.50); arm is directly north at (0, -0.10), so default outward_dir would be (0, +1).
    # Place a coffee_cup directly north of the plate at (0, -0.37) blocking the open left finger!
    plate_xy = np.array([0.0, -0.50])
    arm_xy = np.array([0.0, -0.10])
    obs = [TableObstacle("coffee_cup", np.array([0.0, -0.37]))]

    blocked_clr = scrape_clearance_m("paper_plate", plate_xy, np.array([0.0, 1.0]), obs)
    assert blocked_clr < 0.0

    ranked = rank_scrape_outward_dirs("paper_plate", plate_xy, None, arm_xy, obs)
    best = ranked[0]
    assert scrape_clearance_m("paper_plate", plate_xy, best, obs) > 0.015
    assert not np.allclose(best, [0.0, 1.0], atol=0.1)


def test_cup_collision_planner_avoids_blocking_second_cup():
    cup_xy = np.array([0.20, -0.55])
    blocking_cup = TableObstacle("coffee_cup", np.array([0.20, -0.43]))  # directly in the -Y pregrasp path!
    raw_dirs = [np.array([0.0, -1.0]), np.array([1.0, 0.0]), np.array([-1.0, 0.0])]
    assert cup_approach_clearance_m(cup_xy, np.array([0.0, -1.0]), [blocking_cup]) < 0.0

    ranked = rank_cup_approach_dirs(cup_xy, raw_dirs, [blocking_cup])
    assert not np.allclose(ranked[0], [0.0, -1.0])
    assert cup_approach_clearance_m(cup_xy, ranked[0], [blocking_cup]) > 0.015


def test_grab_object_dry_run_honors_obstacles():
    poses = {
        "paper_plate": ObjectPose(0.0, -0.50),
        "coffee_cup": ObjectPose(-0.14, -0.50),  # directly on default -x scrape side
    }
    plan = grab_object(None, None, "paper_plate", poses["paper_plate"], -0.07, dry_run=True, obstacles=poses)
    obs = obstacles_from_poses(poses, exclude_label="paper_plate")
    assert scrape_clearance_m("paper_plate", poses["paper_plate"].xy, plan.outward_dir, obs) > 0.015


def test_handshake_gripper_helper_and_friendly_nod():
    events: list[tuple] = []

    class _Grip:
        def set_speed(self, s):
            events.append(("speed", s))

        def open(self, wait=True):
            events.append(("open", wait))

        def set_both(self, l, r, wait=True):
            events.append(("both", l, r, wait))

        def close(self, wait=True):
            events.append(("close", wait))

    g = _Grip()
    _set_handshake_fingers(g, "open")
    _set_handshake_fingers(g, "hold")
    assert ("open", False) in events
    assert ("both", 35.0, 35.0, False) in events

    moved_qs: list[np.ndarray] = []

    class _Act:
        def wait(self, timeout=None):
            return None

    class _Bot:
        def get_joint_configuration(self):
            return np.zeros(6)

        def move_to_joint_configuration(self, q, joint_speed=None):
            moved_qs.append(np.asarray(q, float).copy())
            return _Act()

    friendly_nod(_Bot(), deg=10.0)
    assert len(moved_qs) == 2
    assert np.isclose(np.degrees(moved_qs[0][4]), 10.0)
    assert np.allclose(moved_qs[1], 0.0)


def test_open_palm_pause_monitor_pauses_and_resumes_over_bus():
    with BusServer(port=0) as srv, Bus(srv.address, name="mon") as b_mon, Bus(srv.address, name="vis") as b_vis:
        mon = OpenPalmPauseMonitor(b_mon)
        mon.set_armed(True)
        time.sleep(0.05)

        b_vis.publish("vision/gestures", {"pose": "open_palm", "xy": None, "ts": time.time()})
        deadline = time.monotonic() + 1.5
        while not mon.is_paused and time.monotonic() < deadline:
            time.sleep(0.02)
        assert mon.is_paused is True

        resumed = threading.Event()
        result_box: list[bool] = []

        def _waiter():
            result_box.append(mon.checkpoint())
            resumed.set()

        t = threading.Thread(target=_waiter, daemon=True)
        t.start()
        time.sleep(0.08)
        assert not resumed.is_set()

        b_vis.publish("vision/gestures", {"pose": "thumbs_up", "xy": None, "ts": time.time()})
        assert resumed.wait(timeout=1.5)
        assert result_box == [True]


def test_set_the_table_verify_rescan_retries_missed_scrape(monkeypatch):
    import tasks.table_demo as demo_mod

    attempts = {"n": 0}

    def fake_move(robot, gripper, label, from_pose, to_pose, table_z, **kw):
        attempts["n"] += 1
        return True

    monkeypatch.setattr(demo_mod, "move_object", fake_move)

    def _seen(label, xy):
        T = np.eye(4)
        T[:3, 3] = [xy[0], xy[1], -0.068]
        return SeenObject(label, 0.95, T, (0.18, 0.18, 0.002), None, -0.07, np.zeros((4, 2)), 0.0)

    start_xy = (-0.25, -0.35)
    target = demo_mod.TABLE_SETTING_TARGETS["onderleggertje"]
    scans = [
        [_seen("onderleggertje", start_xy)],           # 1st scan: missed! still at start_xy
        [_seen("onderleggertje", (target.x, target.y))],  # 2nd scan: succeeded on retry!
    ]

    poses = {"onderleggertje": ObjectPose(*start_xy)}
    set_the_table(None, None, poses, -0.07, verify_rescan_fn=lambda: scans.pop(0))
    assert attempts["n"] == 2
    assert poses["onderleggertje"] == target
