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
        _FakeRobot(), _FakeGripper(), lambda: initial_detections, gestures=gestures, cfg=cfg
    )

    assert gestures.thumbs_up_waits == 1
    assert SET_ORDER == ("onderleggertje", "paper_plate", "paper_napkin", "coffee_cup")
    assert CLEANUP_ORDER == ("coffee_cup", "paper_napkin", "paper_plate", "onderleggertje")

    # Verify exact sequence of grab/drop labels:
    # 1. Set table: onderleggertje, paper_plate (stacked), paper_napkin, coffee_cup (placeholder grab only)
    # 2. Tap move: paper_napkin grabbed from set pose, dropped at (0.15, -0.30)
    # 3. Cleanup (reverse order): coffee_cup (placeholder), paper_napkin (from tapped pose back to start!),
    #    paper_plate (from stacked pose back to start), onderleggertje (back to start)
    expected_sequence = [
        ("grab", "onderleggertje"), ("drop", "onderleggertje"),
        ("grab", "paper_plate"),    ("drop", "paper_plate"),
        ("grab", "paper_napkin"),   ("drop", "paper_napkin"),
        ("grab", "coffee_cup"),     # placeholder skipped -> no drop
        ("grab", "paper_napkin"),   ("drop", "paper_napkin"),  # interactive triple-tap move
        ("grab", "coffee_cup"),     # cleanup placeholder skipped -> no drop
        ("grab", "paper_napkin"),   ("drop", "paper_napkin"),
        ("grab", "paper_plate"),    ("drop", "paper_plate"),
        ("grab", "onderleggertje"), ("drop", "onderleggertje"),
    ]
    assert [(a[0], a[1]) for a in actions] == expected_sequence

    # Verify paper_plate was placed with stack_z_m > 0 on set and picked with stack_z_m > 0 on cleanup
    assert actions[3][4] > 0.0   # drop paper_plate onto onderleggertje
    assert actions[12][4] > 0.0  # grab paper_plate off onderleggertje during cleanup

    # Verify cleanup grabbed paper_napkin from its TAPPED position (0.15, -0.30) and returned it to start (0.30, -0.35) with original yaw=0.25!
    assert actions[10][2] == (0.15, -0.30)
    assert actions[11][2] == (0.30, -0.35)
    assert np.isclose(actions[11][3], 0.25)

    # Every supported object ended back at its exact saved start pose
    for lbl in ("onderleggertje", "paper_plate", "paper_napkin"):
        assert final_poses[lbl] == start_poses[lbl]
