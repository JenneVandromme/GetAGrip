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


def _make_seen(
    label: str,
    xy,
    *,
    table_z: float = -0.07,
    height_above_table: float = 0.004,
    yaw: float | None = None,
    conf: float = 0.92,
    depth_coverage: float = 0.95,
    stamp: float = 0.0,
) -> SeenObject:
    T = np.eye(4, dtype=float)
    T[:3, 3] = [float(xy[0]), float(xy[1]), float(table_z + height_above_table)]
    return SeenObject(
        label, conf, T, (0.18, 0.18, height_above_table), yaw, table_z,
        np.zeros((4, 2)), stamp, depth_coverage=depth_coverage,
    )


def test_verify_object_picked_robust_against_lag_occlusion_height_and_noise():
    from tasks.motion_executor import verify_object_picked

    tz = -0.07
    start = ObjectPose(0.10, -0.45, yaw=0.0)
    fast = dict(settle_s=0.0, scan_interval_s=0.0, confirm_scans=2)

    # 1. Object gone / occluded by arm -> picked_ok=True
    assert verify_object_picked(lambda: [], "paper_plate", start, tz, **fast) == (True, None)

    # 2. Camera error -> picked_ok=True (never falsely retry on transient error)
    def _boom():
        raise RuntimeError("camera timeout")

    assert verify_object_picked(_boom, "paper_plate", start, tz, **fast) == (True, None)

    # 3. Object still detected by camera but LIFTED 10 cm in the air -> picked_ok=True!
    lifted = [_make_seen("paper_plate", (0.10, -0.45), table_z=tz, height_above_table=0.12)]
    assert verify_object_picked(lambda: lifted, "paper_plate", start, tz, **fast) == (True, None)

    # 4. Camera lag: 1st scan still shows object on table, 2nd scan shows it gone -> picked_ok=True!
    on_table = _make_seen("paper_plate", (0.10, -0.45), table_z=tz, height_above_table=0.020)
    lagged_scans = [[on_table], []]
    assert verify_object_picked(lambda: lagged_scans.pop(0), "paper_plate", start, tz, **fast) == (True, None)

    # 5. Stale timestamps captured BEFORE lift finished -> rejected -> picked_ok=True!
    now = time.time()
    stale = [_make_seen("paper_plate", (0.10, -0.45), table_z=tz, height_above_table=0.020, stamp=now - 0.5)]
    assert verify_object_picked(lambda: stale, "paper_plate", start, tz, lift_done_ts=now, max_stale_skips=2, **fast) == (True, None)

    # 6. Low confidence or poor depth coverage -> picked_ok=True!
    low_conf = [_make_seen("paper_plate", (0.10, -0.45), table_z=tz, height_above_table=0.020, conf=0.30)]
    low_depth = [_make_seen("paper_plate", (0.10, -0.45), table_z=tz, height_above_table=0.020, depth_coverage=0.15)]
    assert verify_object_picked(lambda: low_conf, "paper_plate", start, tz, **fast) == (True, None)
    assert verify_object_picked(lambda: low_depth, "paper_plate", start, tz, **fast) == (True, None)

    # 7. Object moved > 4.5 cm (or only a duplicate elsewhere on table) -> picked_ok=True!
    moved_far = [_make_seen("paper_plate", (0.20, -0.45), table_z=tz, height_above_table=0.020)]
    assert verify_object_picked(lambda: moved_far, "paper_plate", start, tz, **fast) == (True, None)

    # 8. Two consecutive fresh, confident, steady detections on table at start -> CONFIRMED FAILED PICK!
    s1 = _make_seen("paper_plate", (0.11, -0.45), table_z=tz, height_above_table=0.020, stamp=now + 0.1)
    s2 = _make_seen("paper_plate", (0.11, -0.45), table_z=tz, height_above_table=0.020, stamp=now + 0.3)
    pair = [[s1], [s2]]
    ok, obs = verify_object_picked(lambda: pair.pop(0), "paper_plate", start, tz, lift_done_ts=now, **fast)
    assert ok is False
    assert obs is not None and np.allclose(obs.xy, [0.11, -0.45])


def test_grab_object_retries_serviette_other_side_and_round_different_angles(monkeypatch):
    import tasks.motion_executor as exec_mod
    from tasks.hard_code_per_object import CupGraspPlan, ScrapeGraspConfig

    class _StubRobot:
        def get_tcp_pose(self):
            T = np.eye(4, dtype=float)
            T[:2, 3] = [0.0, 0.0]
            return T

    class _StubGripper:
        def __init__(self):
            self.opens = 0

        def set_speed(self, _s):
            pass

        def set_both(self, l, r, wait=True):
            if l == 0.0 and r == 0.0:
                self.opens += 1

    recorded: list = []

    def fake_exec(robot, plan, gripper=None, cfg=None, close_fn=None, q_first=None, on_grasped=None, **_kw):
        recorded.append(plan)
        if on_grasped is not None:
            on_grasped()
        return []

    monkeypatch.setattr(exec_mod, "execute_grasp", fake_exec)

    tz = -0.07
    vkw = dict(settle_s=0.0, scan_interval_s=0.0, confirm_scans=2)
    cfg = ScrapeGraspConfig(camera_xy=(-0.65, -0.35))

    # --- 1. Serviette: fails attempt 1 (nudged 1 cm) -> retries from EXACT opposite short side -> succeeds! ---
    recorded.clear()
    grip = _StubGripper()
    nudged = _make_seen("paper_napkin", (0.11, -0.45), table_z=tz, height_above_table=0.004, yaw=0.3)
    scans = [[nudged], [nudged], []]  # attempt 1 confirmed missed (2 scans), attempt 2 gone (picked!)
    plan = grab_object(
        _StubRobot(), grip, "paper_napkin", ObjectPose(0.10, -0.45, yaw=0.3), tz,
        cfg=cfg, verify_grab_fn=lambda: scans.pop(0), verify_kw=vkw,
    )
    assert plan is not None
    assert len(recorded) == 2
    # Retry grabbed the EXACT opposite short side (-outward_dir) and targeted the updated nudged pose!
    assert np.allclose(recorded[1].outward_dir, -recorded[0].outward_dir, atol=1e-6)
    assert np.allclose(recorded[1].center_xy, [0.11, -0.45])
    assert grip.opens == 1  # reopened fingers before retrying

    # --- 2. Round object (paper_plate): fails attempts 1 & 2 -> retries from 3 distinct angles around center! ---
    recorded.clear()
    plate_still = _make_seen("paper_plate", (0.05, -0.45), table_z=tz, height_above_table=0.020)
    scans_p = [[plate_still], [plate_still], [plate_still], [plate_still], []]
    plan_p = grab_object(
        _StubRobot(), _StubGripper(), "paper_plate", ObjectPose(0.05, -0.45), tz,
        cfg=cfg, verify_grab_fn=lambda: scans_p.pop(0), max_pick_retries=2, verify_kw=vkw,
    )
    assert plan_p is not None
    assert len(recorded) == 3
    dirs = [p.outward_dir for p in recorded]
    # All 3 attempted angles are well separated (>= 35 deg), and retry 1 is 180 deg opposite
    assert np.allclose(dirs[1], -dirs[0], atol=1e-6)
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            assert float(np.dot(dirs[i], dirs[j])) < float(np.cos(np.radians(35.0)))

    # --- 3. Cup: fails attempt 1 (-ray) -> retries from opposite camera-axis side (+ray) -> succeeds! ---
    recorded.clear()
    cup_still = _make_seen("coffee_cup", (0.15, -0.35), table_z=tz, height_above_table=0.110)
    scans_c = [[cup_still], [cup_still], []]
    plan_c = grab_object(
        _StubRobot(), _StubGripper(), "coffee_cup", ObjectPose(0.15, -0.35), tz,
        cfg=cfg, verify_grab_fn=lambda: scans_c.pop(0), max_pick_retries=2, verify_kw=vkw,
    )
    assert isinstance(plan_c, CupGraspPlan)
    assert len(recorded) == 2
    assert np.allclose(recorded[1].approach_dir, -recorded[0].approach_dir, atol=1e-6)

    # --- 4. All retries exhausted on serviette (both sides fail) -> move_object returns False and skips drop! ---
    recorded.clear()
    drops: list = []
    nap_still = _make_seen("paper_napkin", (0.10, -0.45), table_z=tz, height_above_table=0.004, yaw=0.0)
    moved = exec_mod.move_object(
        _StubRobot(), _StubGripper(), "paper_napkin",
        ObjectPose(0.10, -0.45, yaw=0.0), ObjectPose(-0.16, -0.45, yaw=np.pi / 2), tz,
        cfg=cfg, verify_grab_fn=lambda: [nap_still], max_pick_retries=2, verify_kw=vkw,
        drop_fn=lambda *a, **kw: drops.append(a),
    )
    assert moved is False
    assert len(recorded) == 2  # only 2 opposite short sides exist; stops cleanly without repeating!
    assert drops == []         # never carries air to drop!
