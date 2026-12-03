"""Tests for tasks/hard_code_per_object.py (no hardware required)."""

from __future__ import annotations

import numpy as np
import pytest

from tasks.hard_code_per_object import (
    BORD_DIAMETER_M,
    ONDERLEGGER_DIAMETER_M,
    SERVIETTE_WIDTH_M,
    ScrapeGraspConfig,
    canonical_label,
    execute_scrape_grasp,
    pick_object,
    plan_from_seen_object,
    plan_scrape_grasp,
    tcp_pose_from_fingers,
)
from vision.api import SeenObject


def test_tcp_pose_from_fingers_orientation_and_position():
    right = np.array([0.20, -0.30])
    left = np.array([0.27, -0.30])  # +x direction, 7 cm apart
    T = tcp_pose_from_fingers(right, left, tip_z=0.05)

    # Origin at midpoint, z == tip_z
    assert np.allclose(T[:3, 3], [0.235, -0.30, 0.05])
    # Hand perpendicular to table: TCP +z == [0, 0, -1]
    assert np.allclose(T[:3, 2], [0.0, 0.0, -1.0])
    # TCP +y points from right finger toward left finger (+x)
    assert np.allclose(T[:3, 1], [1.0, 0.0, 0.0])
    # Proper right-handed rotation matrix
    assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)
    assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3))


@pytest.mark.parametrize("label,diameter", [
    ("bord", BORD_DIAMETER_M),
    ("paper_plate", BORD_DIAMETER_M),
    ("onderlegger", ONDERLEGGER_DIAMETER_M),
    ("onderleggertje", ONDERLEGGER_DIAMETER_M),
])
def test_round_scrape_plan_closest_point_to_arm(label, diameter):
    center = np.array([0.40, 0.00])
    arm_xy = np.array([0.10, 0.00])  # arm is in -x direction from center
    cfg = ScrapeGraspConfig()

    plan = plan_scrape_grasp(label, center, table_z=0.02, arm_xy=arm_xy, cfg=cfg)

    # Outward direction points toward the arm (-x)
    assert np.allclose(plan.outward_dir, [-1.0, 0.0])
    radius = diameter / 2.0
    # Right finger is 4 cm inside the border
    assert np.isclose(np.linalg.norm(plan.right_finger_xy - center), radius - cfg.right_finger_inset_m)
    # Left finger is 7 cm outward from right finger -> 3 cm outside the border
    assert np.isclose(np.linalg.norm(plan.left_finger_xy - plan.right_finger_xy), cfg.open_finger_span_m)
    assert np.isclose(np.linalg.norm(plan.left_finger_xy - center), radius + (cfg.open_finger_span_m - cfg.right_finger_inset_m))
    # Hover is 5 cm above table_z, touch is at table_z, lift is above table_z
    assert np.isclose(plan.T_hover[2, 3], 0.02 + cfg.hover_height_m)
    assert np.isclose(plan.T_touch[2, 3], 0.02)
    assert np.isclose(plan.T_lift[2, 3], 0.02 + cfg.lift_height_m)
    # Same XY for hover, touch, and lift (pure vertical descend and lift)
    assert np.allclose(plan.T_hover[:2, 3], plan.T_touch[:2, 3])
    assert np.allclose(plan.T_touch[:2, 3], plan.T_lift[:2, 3])


def test_serviette_plan_aligns_along_short_axis_closest_to_arm():
    center = np.array([0.30, -0.20])
    # Long axis along +x (yaw = 0) -> short axis along +/-y
    arm_xy = np.array([0.30, 0.00])  # arm is on +y side
    cfg = ScrapeGraspConfig()

    plan = plan_scrape_grasp("serviette", center, table_z=0.0, yaw=0.0, arm_xy=arm_xy, cfg=cfg)

    assert plan.label == "paper_napkin"
    assert np.allclose(plan.outward_dir, [0.0, 1.0])
    half_w = SERVIETTE_WIDTH_M / 2.0
    # Right finger is 4 cm inside the short-side border -> (half_w - 0.04) from center
    assert np.allclose(plan.right_finger_xy, center + np.array([0.0, half_w - 0.04]))
    # Left finger is 3 cm outside the short-side border -> (half_w + 0.03) from center
    assert np.allclose(plan.left_finger_xy, center + np.array([0.0, half_w + 0.03]))

    # With arm on -y side, outward_dir flips to -y
    plan_neg = plan_scrape_grasp("paper_napkin", center, table_z=0.0, yaw=0.0, arm_xy=[0.30, -0.50], cfg=cfg)
    assert np.allclose(plan_neg.outward_dir, [0.0, -1.0])


def test_serviette_requires_yaw():
    with pytest.raises(ValueError, match="yaw"):
        plan_scrape_grasp("serviette", [0.3, -0.2], table_z=0.0, yaw=None)


@pytest.mark.parametrize("label", ["lid", "cup", "coffee_cup"])
def test_lid_and_cup_not_implemented_yet(label):
    with pytest.raises(NotImplementedError):
        plan_scrape_grasp(label, [0.3, -0.2], table_z=0.0)


def test_plan_from_seen_object():
    T = np.eye(4)
    T[:3, 3] = [0.35, -0.25, 0.01]
    obj = SeenObject(
        label="paper_plate",
        confidence=0.95,
        T_base_object=T,
        size=(0.181, 0.181, 0.01),
        yaw=None,
        table_z=0.0,
        footprint=np.zeros((4, 2)),
        stamp=0.0,
    )
    plan = plan_from_seen_object(obj, arm_xy=[0.0, -0.25])
    assert plan.label == "paper_plate"
    assert np.allclose(plan.outward_dir, [-1.0, 0.0])


class _FakeAction:
    def wait(self, timeout=None):
        class _Status:
            name = "SUCCEEDED"
        return _Status()


class _FakeRobot:
    def __init__(self, arm_xy=(0.0, 0.0)):
        self.events = []
        self._tcp = np.eye(4)
        self._tcp[:2, 3] = arm_xy

    def get_tcp_pose(self):
        return self._tcp.copy()

    def move_to_tcp_pose(self, pose, joint_speed=None):
        self.events.append(("move_to_tcp_pose", pose.copy(), joint_speed))
        self._tcp = pose.copy()
        return _FakeAction()

    def move_linear_to_tcp_pose(self, pose, linear_speed=None):
        self.events.append(("move_linear_to_tcp_pose", pose.copy(), linear_speed))
        self._tcp = pose.copy()
        return _FakeAction()


class _FakeGripper:
    def __init__(self, events):
        self.events = events

    def open(self):
        self.events.append(("gripper_open",))

    def close_left(self):
        self.events.append(("gripper_close_left",))


def test_execute_scrape_grasp_order():
    robot = _FakeRobot(arm_xy=(0.0, 0.0))
    gripper = _FakeGripper(robot.events)

    plan = pick_object(robot, "bord", center_xy=[0.4, 0.0], table_z=0.0, gripper=gripper)

    kinds = [e[0] for e in robot.events]
    assert kinds == [
        "gripper_open",
        "move_to_tcp_pose",         # hover 5 cm above table
        "move_linear_to_tcp_pose",  # descend vertically to table_z
        "gripper_close_left",       # close left finger, keep right still
        "move_linear_to_tcp_pose",  # lift vertically
    ]
    assert np.allclose(robot.events[1][1], plan.T_hover)
    assert np.allclose(robot.events[2][1], plan.T_touch)
    assert np.allclose(robot.events[4][1], plan.T_lift)


def test_canonical_label():
    assert canonical_label("bord") == "paper_plate"
    assert canonical_label("onderlegger") == "onderleggertje"
    assert canonical_label("serviette") == "paper_napkin"
    assert canonical_label("cup") == "coffee_cup"
    assert canonical_label("lid") == "lid"
    with pytest.raises(ValueError):
        canonical_label("banana")
