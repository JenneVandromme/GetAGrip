"""End-to-end tests for tasks/table_demo.py (fake robot, gripper, camera, and scripted gestures)."""

from __future__ import annotations

import numpy as np

from tasks.hard_code_per_object import ScrapeGraspConfig
from tasks.table_demo import (
    CLEANUP_ORDER,
    PLATE_CENTER_XY,
    SET_ORDER,
    TABLE_SETTING_TARGETS,
    GestureEvent,
    ObjectPose,
    find_closest_object,
    run_demo,
)
from vision.api import SeenObject


class _FakeAction:
    def wait(self, timeout=None):
        class _Status:
            name = "SUCCEEDED"
        return _Status()


class _FakeSDK:
    def __init__(self, robot):
        self._robot = robot

        class _Pkg:
            tl_cur_pos = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        self.robot_state_pkg = _Pkg()

    def ServoMoveStart(self):
        return 0

    def ServoCart(self, mode, desc_pos, pos_gain, cmdT=0.008):
        self._robot._tcp[:3, 3] = np.asarray(desc_pos[:3], float) / 1000.0
        self.robot_state_pkg.tl_cur_pos = list(desc_pos)
        return 0

    def ServoMoveEnd(self):
        return 0


class _FakeRobot:
    def __init__(self):
        self._tcp = np.eye(4)
        self.robot = _FakeSDK(self)

    def get_tcp_pose(self):
        return self._tcp.copy()

    def _convert_homogeneous_pose_to_fairino_pose(self, T):
        return np.array([T[0, 3] * 1000.0, T[1, 3] * 1000.0, T[2, 3] * 1000.0, 0.0, 0.0, 0.0])

    def move_to_tcp_pose(self, pose, joint_speed=None):
        self._tcp = pose.copy()
        return _FakeAction()

    def move_linear_to_tcp_pose(self, pose, linear_speed=None):
        self._tcp = pose.copy()
        return _FakeAction()


class _FakeGripper:
    def __init__(self):
        self.left = 0.0
        self.right = 0.0

    def set_speed(self, speed):
        pass

    def set_both(self, left, right, wait=True):
        self.left = left
        self.right = right


class _ScriptedGestures:
    def __init__(self, events, drop_taps):
        self._events = list(events)
        self._drop_taps = list(drop_taps)
        self.thumbs_up_waits = 0

    def wait_for_thumbs_up(self):
        self.thumbs_up_waits += 1

    def wait_for_gesture(self):
        return self._events.pop(0)

    def wait_for_triple_tap(self):
        return self._drop_taps.pop(0)

    def wait_for_drop_xy(self, label=None):
        return self._drop_taps.pop(0)


def _seen(label: str, xy, table_z: float = -0.07, yaw: float | None = None, conf: float = 0.9) -> SeenObject:
    T = np.eye(4)
    T[:3, 3] = [xy[0], xy[1], table_z + 0.005]
    return SeenObject(label, conf, T, (0.18, 0.18, 0.005), yaw, table_z, np.zeros((4, 2)), 0.0)


def test_find_closest_object_prefers_plate_when_stacked_on_onderlegger():
    poses = {
        "onderleggertje": ObjectPose(*PLATE_CENTER_XY),
        "paper_plate": ObjectPose(*PLATE_CENTER_XY),
        "paper_napkin": ObjectPose(-0.20, -0.50, yaw=0.0),
    }
    # Tapping directly on the plate/onderlegger stack must pick the top object (paper_plate)
    assert find_closest_object(PLATE_CENTER_XY, poses) == "paper_plate"
    # Tapping near the serviette picks paper_napkin
    assert find_closest_object((-0.19, -0.49), poses) == "paper_napkin"


def test_full_demo_set_tap_and_cleanup_order(monkeypatch):
    # Track exact pick/place calls in order to verify SET_ORDER, interactive tap, and CLEANUP_ORDER
    actions: list[tuple] = []
    import tasks.table_demo as demo_mod

    orig_grab = demo_mod.grab_object
    orig_drop = demo_mod.drop_held_object

    def spy_grab(robot, gripper, label, from_pose, table_z, **kw):
        actions.append(("grab", label, (round(from_pose.x, 3), round(from_pose.y, 3)), from_pose.yaw, kw.get("stack_z_m", 0.0)))
        return orig_grab(robot, gripper, label, from_pose, table_z, **kw)

    def spy_drop(robot, gripper, grasp_plan, to_pose, table_z, **kw):
        if grasp_plan is not None:
            actions.append(("drop", grasp_plan.label, (round(to_pose.x, 3), round(to_pose.y, 3)), to_pose.yaw, kw.get("stack_z_m", 0.0)))
        return orig_drop(robot, gripper, grasp_plan, to_pose, table_z, **kw)

    monkeypatch.setattr(demo_mod, "grab_object", spy_grab)
    monkeypatch.setattr(demo_mod, "drop_held_object", spy_drop)

    initial_detections = [
        _seen("onderleggertje", (0.25, -0.60)),
        _seen("paper_plate", (-0.25, -0.65)),
        _seen("paper_napkin", (0.30, -0.35), yaw=0.25),
        _seen("coffee_cup", (-0.30, -0.35)),
    ]

    # Interactive phase: triple-tap near the set serviette, move it to (0.15, -0.30), then thumbs up!
    napkin_set = TABLE_SETTING_TARGETS["paper_napkin"]
    gestures = _ScriptedGestures(
        events=[
            GestureEvent(kind="triple_tap", xy=(napkin_set.x + 0.01, napkin_set.y)),
            GestureEvent(kind="thumbs_up"),
        ],
        drop_taps=[(0.15, -0.30)],
    )

    cfg = ScrapeGraspConfig(finger_speed=1000.0, arm_lag=0.0, finger_delay=0.0, period=0.008)
    start_poses, final_poses = run_demo(
        _FakeRobot(), _FakeGripper(), lambda: initial_detections, gestures=gestures, cfg=cfg,
        rescan_each_move=False,  # static fake scene: a rescan would report the objects back at their start spots
    )

    assert gestures.thumbs_up_waits == 1
    assert SET_ORDER == ("onderleggertje", "paper_plate", "paper_napkin", "coffee_cup")
    assert CLEANUP_ORDER == ("coffee_cup", "paper_napkin", "paper_plate", "onderleggertje")

    # Verify exact sequence of grab/drop labels:
    # 1. Set table: onderleggertje, paper_plate (stacked), paper_napkin, coffee_cup (horizontal grasp)
    # 2. Tap move: paper_napkin grabbed from set pose, dropped at (0.15, -0.30)
    # 3. Cleanup (reverse order): coffee_cup, paper_napkin (from tapped pose back to start!),
    #    paper_plate (from stacked pose back to start), onderleggertje (back to start)
    expected_sequence = [
        ("grab", "onderleggertje"), ("drop", "onderleggertje"),
        ("grab", "paper_plate"),    ("drop", "paper_plate"),
        ("grab", "paper_napkin"),   ("drop", "paper_napkin"),
        ("grab", "coffee_cup"),     ("drop", "coffee_cup"),
        ("grab", "paper_napkin"),   ("drop", "paper_napkin"),  # interactive triple-tap move
        ("grab", "coffee_cup"),     ("drop", "coffee_cup"),
        ("grab", "paper_napkin"),   ("drop", "paper_napkin"),
        ("grab", "paper_plate"),    ("drop", "paper_plate"),
        ("grab", "onderleggertje"), ("drop", "onderleggertje"),
    ]
    assert [(a[0], a[1]) for a in actions] == expected_sequence

    # Verify paper_plate was placed with stack_z_m > 0 on set and picked with stack_z_m > 0 on cleanup
    assert actions[3][4] > 0.0   # drop paper_plate onto onderleggertje
    assert actions[14][4] > 0.0  # grab paper_plate off onderleggertje during cleanup

    # Verify cleanup grabbed paper_napkin from its TAPPED position (0.15, -0.30) and returned it to start (0.30, -0.35) with original yaw=0.25!
    assert actions[12][2] == (0.15, -0.30)
    assert actions[13][2] == (0.30, -0.35)
    assert np.isclose(actions[13][3], 0.25)

    # Every object (including coffee_cup!) ended back at its exact saved start pose
    for lbl in ("onderleggertje", "paper_plate", "paper_napkin", "coffee_cup"):
        assert final_poses[lbl] == start_poses[lbl]


def test_interactive_point_and_cancel_returns_object():
    from tasks.table_demo import VisionGestureSource, handle_interactive_gestures
    from vision.hand_point import HandPointCalibration
    from vision.hands import Hand

    # Simple identity-like calibration mapping pixels [0..600] -> [0..0.6] m
    calib = HandPointCalibration(
        pixels=[[0, 0], [500, 0], [500, 500], [0, 500]],
        robot_xyz=[[0.0, 0.0, -0.07], [0.5, 0.0, -0.07], [0.5, -0.5, -0.07], [0.0, -0.5, -0.07]],
        image_size=[640, 480],
    )

    class _FakeCam:
        def read(self):
            return np.zeros((480, 640, 3), dtype=np.uint8)

        def close(self):
            pass

    def _make_hand(pose: str, tip=(250.0, 250.0)) -> Hand:
        pts = np.zeros((21, 2), dtype=float)
        pts[0] = [300.0, 400.0]
        pts[9] = [300.0, 300.0]  # upright palm size = 100 px
        pts[12] = [300.0, 200.0]  # middle finger pointing up (for open_palm)
        if pose == "open_palm":
            w = np.zeros((21, 3), dtype=float)
            for mcp, pip, tip_i in [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]:
                w[mcp] = [0.0, 0.08, 0.0]
                w[pip] = [0.0, 0.12, 0.0]
                w[tip_i] = [0.0, 0.16, 0.0]
            w[3] = [0.05, 0.02, 0.0]
            w[4] = [0.09, 0.05, 0.0]
            w[17] = [-0.04, 0.08, 0.0]
            return Hand(pts, np.zeros(21), "Right", 0.99, w)
        if pose == "thumbs_up":
            pts[2] = [300.0, 320.0]
            pts[4] = [300.0, 220.0]  # thumb pointing up
            w = np.zeros((21, 3), dtype=float)
            for mcp, pip, tip_i in [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]:
                w[mcp] = [0.0, 0.05, 0.0]
                w[pip] = [0.0, 0.06, 0.0]
                w[tip_i] = [0.0, 0.04, 0.0]
            w[3] = [0.05, 0.02, 0.0]
            w[4] = [0.09, 0.05, 0.0]
            w[17] = [-0.04, 0.04, 0.0]
            return Hand(pts, np.zeros(21), "Right", 0.99, w)
        if pose == "thumbs_down":
            pts[2] = [300.0, 220.0]
            pts[4] = [300.0, 320.0]  # thumb pointing down
            w = np.zeros((21, 3), dtype=float)
            for mcp, pip, tip_i in [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]:
                w[mcp] = [0.0, 0.05, 0.0]
                w[pip] = [0.0, 0.06, 0.0]
                w[tip_i] = [0.0, 0.04, 0.0]
            w[3] = [0.05, 0.02, 0.0]
            w[4] = [0.09, -0.05, 0.0]
            w[17] = [-0.04, 0.04, 0.0]
            return Hand(pts, np.zeros(21), "Right", 0.99, w)
        # "point"
        w = np.zeros((21, 3), dtype=float)
        pts[8] = tip
        w[5], w[6], w[8] = [0.0, 0.08, 0.0], [0.0, 0.12, 0.0], [0.0, 0.16, 0.0]
        for mcp, pip, tip_i in [(9, 10, 12), (13, 14, 16), (17, 18, 20)]:
            w[mcp], w[pip], w[tip_i] = [0.0, 0.05, 0.0], [0.0, 0.06, 0.0], [0.0, 0.04, 0.0]
        w[3], w[4], w[17] = [0.02, 0.02, 0.0], [0.03, 0.02, 0.0], [-0.04, 0.04, 0.0]
        return Hand(pts, np.zeros(21), "Right", 0.99, w)

    # Scripted GestureFlow dialogue:
    # 1. stray thumbs_up (must be IGNORED while idle!) -> open_palm (wake) -> thumbs_up (start!)
    # 2. open_palm (wake) -> point near (0.2, -0.2) -> thumbs_down (cancel drop -> return object)
    # 3. open_palm (wake) -> thumbs_up (finish interactive mode -> cleanup!)
    seq = [
        [_make_hand("thumbs_up")], [_make_hand("thumbs_up")],
        [_make_hand("open_palm")], [_make_hand("open_palm")],
        [_make_hand("thumbs_up")], [_make_hand("thumbs_up")],
        [_make_hand("open_palm")], [_make_hand("open_palm")],
        [_make_hand("point", (200.0, 200.0))], [_make_hand("point", (200.0, 200.0))],
        [_make_hand("thumbs_down")], [_make_hand("thumbs_down")],
        [_make_hand("open_palm")], [_make_hand("open_palm")],
        [_make_hand("thumbs_up")], [_make_hand("thumbs_up")],
    ]

    class _FakeDet:
        mirrored = False

        def __call__(self, img, t=None):
            import time
            time.sleep(0.002)
            return seq.pop(0) if seq else []

        def close(self):
            pass

    src = VisionGestureSource(cam=_FakeCam(), det=_FakeDet(), calib=calib, mirror=False, hold_time=0.001, show=False)
    src.wait_for_thumbs_up()
    ev = src.wait_for_gesture()
    assert ev.kind == "point"
    assert np.allclose(ev.xy, (0.2, -0.2), atol=1e-4)

    # Cancel drop returns object to its original pose and preserves current_poses
    poses = {"paper_plate": ObjectPose(0.20, -0.20)}
    cfg = ScrapeGraspConfig(finger_speed=1000.0, arm_lag=0.0, finger_delay=0.0, period=0.008)

    class _CancelThenDoneGestures:
        def __init__(self):
            self._events = [ev, GestureEvent(kind="thumbs_up")]

        def wait_for_gesture(self):
            return self._events.pop(0)

        def wait_for_drop_xy(self):
            return src.wait_for_drop_xy()  # reads thumbs_down -> None

    handle_interactive_gestures(_FakeRobot(), _FakeGripper(), poses, -0.07, _CancelThenDoneGestures(), cfg=cfg)
    assert poses["paper_plate"] == ObjectPose(0.20, -0.20)
    ev_end = src.wait_for_gesture()
    assert ev_end.kind == "thumbs_up"


def test_reachability_check_refuses_unreachable_target():
    import pytest
    from tasks.table_demo import _check_reachability_if_supported
    from tasks.hard_code_per_object import plan_object_grasp

    class _FakeSDKWithLimits:
        def GetJointSoftLimitDeg(self):
            return 0, [-175, 175] * 6

    class _FakeFairinoLike:
        robot = _FakeSDKWithLimits()

        def get_joint_configuration(self):
            return np.zeros(6)

        def inverse_kinematics(self, T, seed):
            return None  # unreachable!

    plan = plan_object_grasp("bord", [5.0, 5.0], table_z=-0.07)
    with pytest.raises(RuntimeError, match="IK/joint-limit"):
        _check_reachability_if_supported(_FakeFairinoLike(), plan, is_place=False)


def test_vision_gesture_source_3d_table_calib():
    from tasks.table_demo import VisionGestureSource
    from vision.calibration import TableCalibration
    from vision.hands import Hand

    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    T = np.array([
        [1.0, 0.0, 0.0, 0.1],
        [0.0, -1.0, 0.0, -0.5],
        [0.0, 0.0, -1.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    tcal = TableCalibration(H=np.eye(3).tolist(), image_size=(640, 480), rms_error_mm=0.0, n_points=8,
                            table_z=-0.05, T_base_cam=T.tolist())

    class _Fake3DCam:
        def __init__(self):
            self.K = K

        def read(self):
            return np.zeros((480, 640, 3), dtype=np.uint8)

        def read_depth(self):
            return np.full((480, 640), 0.90, dtype=np.float32)

        def close(self):
            pass

    # Open palm to wake, then point
    w_palm = np.zeros((21, 3), dtype=float)
    for mcp, pip, tip_i in [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]:
        w_palm[mcp], w_palm[pip], w_palm[tip_i] = [0.0, 0.08, 0.0], [0.0, 0.12, 0.0], [0.0, 0.16, 0.0]
    w_palm[3], w_palm[4], w_palm[17] = [0.05, 0.02, 0.0], [0.09, 0.05, 0.0], [-0.04, 0.08, 0.0]
    pts_palm = np.zeros((21, 2), dtype=float)
    pts_palm[0], pts_palm[9], pts_palm[12] = [320.0, 400.0], [320.0, 300.0], [320.0, 200.0]
    h_palm = Hand(pts_palm, np.zeros(21), "Right", 0.99, w_palm)

    w = np.zeros((21, 3), dtype=float)
    w[5], w[6], w[8] = [0.0, 0.08, 0.0], [0.0, 0.12, 0.0], [0.0, 0.16, 0.0]
    for mcp, pip, tip_i in [(9, 10, 12), (13, 14, 16), (17, 18, 20)]:
        w[mcp], w[pip], w[tip_i] = [0.0, 0.05, 0.0], [0.0, 0.06, 0.0], [0.0, 0.04, 0.0]
    w[3], w[4], w[17] = [0.02, 0.02, 0.0], [0.03, 0.02, 0.0], [-0.04, 0.04, 0.0]
    pts = np.zeros((21, 2), dtype=float)
    pts[0], pts[9], pts[8] = [320.0, 400.0], [320.0, 300.0], [370.0, 240.0]
    h = Hand(pts, np.zeros(21), "Right", 0.99, w)

    seq_3d = [[h_palm], [h_palm], [h], [h]]

    class _FakeDet:
        mirrored = False

        def __call__(self, img, t=None):
            import time
            time.sleep(0.002)
            return seq_3d.pop(0) if seq_3d else [h]

        def close(self):
            pass

    src = VisionGestureSource(cam=_Fake3DCam(), det=_FakeDet(), table_calib=tcal, mirror=False, hold_time=0.001, show=False)
    ev = src.wait_for_gesture()
    assert ev.kind == "point"
    assert np.allclose(ev.xy, [0.1 + 0.1 * 0.90, -0.5], atol=1e-4)


def test_find_closest_object_uses_footprints_and_max_dist():
    poses = {
        "paper_napkin": ObjectPose(0.0, -0.50, yaw=0.0),
        "coffee_cup": ObjectPose(0.14, -0.50),
    }
    footprints = {
        "paper_napkin": np.array([[-0.10, -0.55], [0.10, -0.55], [0.10, -0.45], [-0.10, -0.45]]),
        "coffee_cup": np.array([[0.11, -0.53], [0.17, -0.53], [0.17, -0.47], [0.11, -0.47]]),
    }
    # Point at (0.09, -0.50): inside napkin footprint even though coffee_cup center (0.14) is closer than napkin center (0.0)!
    assert find_closest_object((0.09, -0.50), poses, footprints=footprints, max_dist_m=0.20) == "paper_napkin"
    # Far outside max_dist_m -> None
    assert find_closest_object((0.60, -0.50), poses, footprints=footprints, max_dist_m=0.20) is None


def test_interactive_survives_unreachable_drop_and_grab(monkeypatch):
    import tasks.table_demo as demo_mod
    from tasks.table_demo import handle_interactive_gestures

    poses = {"paper_plate": ObjectPose(0.05, -0.50)}
    cfg = ScrapeGraspConfig(finger_speed=1000.0, arm_lag=0.0, finger_delay=0.0, period=0.008)
    orig_drop = demo_mod.drop_held_object
    calls = {"drop": 0}

    def flaky_drop(robot, gripper, grasp_plan, to_pose, table_z, **kw):
        calls["drop"] += 1
        if calls["drop"] == 1:
            raise RuntimeError("Plan failed IK/joint-limit check: place_above: no IK solution")
        return orig_drop(robot, gripper, grasp_plan, to_pose, table_z, **kw)

    monkeypatch.setattr(demo_mod, "drop_held_object", flaky_drop)

    class _Gestures:
        def __init__(self):
            self._ev = [
                GestureEvent(kind="point", xy=(0.50, -0.50)),  # too far (> 0.20 m) -> ignored
                GestureEvent(kind="point", xy=(0.05, -0.50)),  # select plate; its drop spot is unreachable
                GestureEvent(kind="point", xy=(0.05, -0.50)),  # select again
                GestureEvent(kind="thumbs_up"),
            ]
            self._drops = [(9.0, 9.0), (0.10, -0.45)]  # first spot fails the IK check (before grabbing), second ok

        def wait_for_gesture(self):
            return self._ev.pop(0)

        def wait_for_drop_xy(self, label=None):
            return self._drops.pop(0)

    handle_interactive_gestures(_FakeRobot(), _FakeGripper(), poses, -0.07, _Gestures(), cfg=cfg)
    assert calls["drop"] >= 1
    assert poses["paper_plate"] == ObjectPose(0.10, -0.45)


def test_table_demo_places_lid_on_cup_and_rides_together(monkeypatch):
    import tasks.motion_executor as exec_mod
    from tasks.hard_code_per_object import CUP_HEIGHT_M
    from tasks.table_demo import SceneObjectTracker, make_fake_detections

    lid_calls = []

    def fake_lid(robot, plan, gripper=None, cfg=None, close_fn=None, q_hover=None, on_grasped=None, on_released=None):
        lid_calls.append((tuple(plan.center_xy), tuple(plan.cup_xy)))
        if on_grasped is not None:
            on_grasped()
        if on_released is not None:
            on_released()
        return []

    monkeypatch.setattr(exec_mod, "execute_lid_on_cup", fake_lid)
    monkeypatch.setattr(exec_mod, "execute_grasp", lambda robot, plan, gripper=None, cfg=None, close_fn=None, q_first=None, on_grasped=None: on_grasped() if on_grasped else [])
    monkeypatch.setattr(exec_mod, "execute_place_object", lambda robot, plan, gripper=None, cfg=None, q_above=None, on_released=None: on_released() if on_released else None)

    gestures = _ScriptedGestures(events=[GestureEvent(kind="thumbs_up")], drop_taps=[])
    start_poses, final_poses = run_demo(_FakeRobot(), _FakeGripper(), make_fake_detections, gestures=gestures,
                                         rescan_each_move=False)
    assert "lid" in start_poses
    assert len(lid_calls) == 1
    assert np.allclose(lid_calls[0][1], (TABLE_SETTING_TARGETS["coffee_cup"].x, TABLE_SETTING_TARGETS["coffee_cup"].y))
    # Cleanup moved coffee_cup back to its start pose with the lid riding on top of it
    assert final_poses["coffee_cup"] == start_poses["coffee_cup"]
    assert final_poses["lid"] == start_poses["coffee_cup"]

    # SceneObjectTracker carries lid on top of coffee_cup when cup is attached & detached
    tracker = SceneObjectTracker(_FakeRobot(), -0.0702)
    cup_a = ObjectPose(0.24, -0.50)
    cup_b = ObjectPose(-0.18, -0.58)
    tracker.set_all_resting({"coffee_cup": cup_a, "lid": cup_a})
    assert np.isclose(tracker._poses["lid"][2, 3], -0.0702 + CUP_HEIGHT_M)
    tracker.attach("coffee_cup", cup_a)
    assert {lbl for lbl, _ in tracker._held} == {"coffee_cup", "lid"}
    tracker.detach("coffee_cup", cup_b)
    assert np.allclose(tracker._poses["lid"][:3, 3], [cup_b.x, cup_b.y, -0.0702 + CUP_HEIGHT_M])
    tracker.close()


def test_refresh_pose_uses_fresh_scan_closest_detection():
    """Look again before moving: the fresh scan's detection of the label closest to the last pose wins."""
    from tasks.table_demo import refresh_pose
    from vision.api import SeenObject

    def mk(label, x, y):
        T = np.eye(4)
        T[:3, 3] = [x, y, -0.07]
        return SeenObject(label, 0.9, T, (0.07, 0.07, 0.09), None, -0.07, np.zeros((4, 2)), 0.0)

    parked = []
    last = ObjectPose(0.11, -0.62)
    scan = lambda: [mk("coffee_cup", 0.01, -0.59), mk("coffee_cup", 0.40, -0.10), mk("paper_plate", 0.1, -0.6)]
    new = refresh_pose(scan, lambda: parked.append(1), "coffee_cup", last)
    assert parked == [1] and np.allclose(new.xy, [0.01, -0.59])
    # not seen -> keep the last known pose
    assert refresh_pose(lambda: [], None, "coffee_cup", last) is last
    # sibling object >12 cm away that belongs to another tracked object -> keep last known pose
    others = {"coffee_cup": last, "other_cup": ObjectPose(0.40, -0.10)}
    far_only = lambda: [mk("coffee_cup", 0.40, -0.10)]
    assert refresh_pose(far_only, None, "coffee_cup", last, other_poses=others) is last


def test_interactive_wake_rescans_before_point():
    """OPEN PALM wake (arm to listen pose) rescans: the POINT then selects the object at its NEW position."""
    from types import SimpleNamespace

    from tasks.table_demo import handle_interactive_taps
    from vision.api import SeenObject

    def mk(label, x, y):
        T = np.eye(4)
        T[:3, 3] = [x, y, -0.07]
        return SeenObject(label, 0.9, T, (0.07, 0.07, 0.09), None, -0.07, np.zeros((4, 2)), 0.0)

    calls = []

    class G:
        on_wake = staticmethod(lambda: calls.append("listen"))

        def __init__(self):
            self.n = 0

        def wait_for_gesture(self):
            self.n += 1
            self.on_wake()  # what the palm dialogue does before accepting a POINT
            if self.n == 1:
                return SimpleNamespace(kind="point", xy=(0.30, -0.30))  # where the cup is NOW
            return SimpleNamespace(kind="thumbs_up", xy=None)

        def wait_for_drop_xy(self, label=None):
            calls.append(("selected", label))
            return None  # cancel: nothing moves

    poses = {"coffee_cup": ObjectPose(0.10, -0.60), "paper_plate": ObjectPose(-0.10, -0.40)}
    scan = lambda: [mk("coffee_cup", 0.30, -0.30), mk("paper_plate", -0.10, -0.40)]
    g = G()
    handle_interactive_taps(None, None, poses, -0.07, g, rescan_fn=scan, dry_run=True)
    assert calls[0] == "listen" and ("selected", "coffee_cup") in calls
    assert np.allclose(poses["coffee_cup"].xy, [0.30, -0.30])
    assert g.on_wake is G.on_wake  # hook restored afterwards


def test_set_the_table_verify_parks_and_keeps_observed_pose_on_missed_pick(monkeypatch):
    import tasks.table_demo as demo_mod
    from tasks.table_demo import set_the_table
    from vision.api import SeenObject

    events = []
    monkeypatch.setattr(demo_mod, "move_object", lambda *a, **kw: events.append("move") or True)

    start_xy = (0.25, -0.60)
    poses = {"paper_plate": ObjectPose(*start_xy)}

    def verify_scan():
        events.append("verify")
        T = np.eye(4)
        T[:3, 3] = [start_xy[0], start_xy[1], -0.05]
        return [SeenObject("paper_plate", 0.9, T, (0.18, 0.18, 0.02), None, -0.07, np.zeros((4, 2)), 0.0)]

    set_the_table(
        _FakeRobot(),
        _FakeGripper(),
        poses,
        -0.07,
        targets={"paper_plate": ObjectPose(0.20, -0.45)},
        verify_rescan_fn=verify_scan,
        park_fn=lambda: events.append("park"),
    )
    # Two attempts, parking before each verification scan, and pose stays at observed start_xy (not to_pose!)
    assert events == ["move", "park", "verify", "move", "park", "verify"]
    assert np.allclose(poses["paper_plate"].xy, start_xy)


def test_set_and_clean_skip_on_robot_configuration_exception(monkeypatch):
    from airo_robots.exceptions import RobotConfigurationException
    import tasks.table_demo as demo_mod
    from tasks.table_demo import clean_the_table, set_the_table

    calls = []

    def fake_move(robot, gripper, label, from_pose, to_pose, table_z, **kw):
        calls.append(label)
        if label == "coffee_cup":
            raise RobotConfigurationException("pose is not reachable")
        return True

    monkeypatch.setattr(demo_mod, "move_object", fake_move)
    poses = {"paper_plate": ObjectPose(-0.20, -0.50), "coffee_cup": ObjectPose(-0.27, -0.54)}
    start_poses = {k: ObjectPose(v.x, v.y) for k, v in poses.items()}
    targets = {"paper_plate": ObjectPose(0.20, -0.45), "coffee_cup": ObjectPose(0.07, -0.58)}

    set_the_table(_FakeRobot(), _FakeGripper(), poses, -0.07, targets=targets)
    assert calls == ["paper_plate", "coffee_cup"]
    assert np.allclose(poses["paper_plate"].xy, [0.20, -0.45])
    assert np.allclose(poses["coffee_cup"].xy, [-0.27, -0.54])  # skipped cleanly without crashing

    calls.clear()
    clean_the_table(_FakeRobot(), _FakeGripper(), poses, start_poses, -0.07)
    assert calls == ["coffee_cup", "paper_plate"]
    assert np.allclose(poses["paper_plate"].xy, [-0.20, -0.50])


def test_clean_the_table_detects_off_center_plate_on_onderleggertje(monkeypatch):
    import tasks.table_demo as demo_mod
    from tasks.motion_executor import PLATE_ON_ONDERLEGGER_Z_M
    from tasks.table_demo import clean_the_table

    seen_kw = []

    def fake_move(robot, gripper, label, from_pose, to_pose, table_z, **kw):
        seen_kw.append((label, kw.get("pick_stack_z_m", 0.0), kw.get("place_stack_z_m", 0.0)))
        return True

    monkeypatch.setattr(demo_mod, "move_object", fake_move)
    poses = {
        "onderleggertje": ObjectPose(0.20, -0.45),
        "paper_plate": ObjectPose(0.26, -0.45),  # 6 cm off-center, still resting on 18.8 cm onderleggertje
    }
    start_poses = {
        "onderleggertje": ObjectPose(-0.24, -0.36),
        "paper_plate": ObjectPose(-0.22, -0.56),
    }
    clean_the_table(_FakeRobot(), _FakeGripper(), poses, start_poses, -0.07)
    assert seen_kw == [
        ("paper_plate", PLATE_ON_ONDERLEGGER_Z_M, 0.0),
        ("onderleggertje", 0.0, 0.0),
    ]

