"""Tests for tasks/hard_code_per_object.py (no hardware required)."""

from __future__ import annotations

import numpy as np
import pytest

from tasks.hard_code_per_object import (
    BORD_DIAMETER_M,
    CUP_DIAMETER_BOTTOM_M,
    ONDERLEGGER_DIAMETER_M,
    SERVIETTE_LENGTH_M,
    SERVIETTE_WIDTH_M,
    CupGraspPlan,
    CupPlacePlan,
    ScrapeGraspConfig,
    canonical_label,
    closed_z_offset_m,
    compensated_close,
    cup_approach_candidates,
    default_camera_xy,
    finger_pct_for_width,
    pick_and_place_object,
    pick_from_camera,
    pick_object,
    plan_cup_grasp,
    plan_from_seen_object,
    plan_object_grasp,
    plan_place_cup,
    plan_place_object,
    plan_scrape_grasp,
    resolve_plan_reachability,
    round_scrape_outward_candidates,
    tcp_pose_from_fingers,
    tcp_pose_horizontal,
)
from vision.api import SeenObject


def test_tcp_pose_from_fingers_default_closing_axis():
    right = np.array([0.20, -0.30])
    left = np.array([0.279, -0.30])  # left -> right points in -x direction
    T = tcp_pose_from_fingers(right, left, tip_z=0.05)

    # Origin at midpoint, z == tip_z
    assert np.allclose(T[:3, 3], [0.2395, -0.30, 0.05])
    # Hand perpendicular to table: TCP +z == [0, 0, -1]
    assert np.allclose(T[:3, 2], [0.0, 0.0, -1.0])
    # Default closing_axis="-x": TCP -x points from left finger -> right finger ([-1, 0, 0])
    assert np.allclose(-T[:3, 0], [-1.0, 0.0, 0.0])
    # Proper right-handed rotation matrix
    assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)
    assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3))


@pytest.mark.parametrize("axis,col,sign", [
    ("y", 1, 1.0),
    ("-y", 1, -1.0),
    ("x", 0, 1.0),
    ("-x", 0, -1.0),
])
def test_tcp_pose_closing_axis_options(axis, col, sign):
    right = np.array([0.20, -0.30])
    left = np.array([0.279, -0.30])  # left -> right is [-1, 0, 0]
    T = tcp_pose_from_fingers(right, left, tip_z=0.05, cfg=ScrapeGraspConfig(closing_axis=axis))
    assert np.allclose(sign * T[:3, col], [-1.0, 0.0, 0.0])
    assert np.allclose(T[:3, 2], [0.0, 0.0, -1.0])
    assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)


@pytest.mark.parametrize("label,diameter", [
    ("bord", BORD_DIAMETER_M),
    ("paper_plate", BORD_DIAMETER_M),
    ("onderlegger", ONDERLEGGER_DIAMETER_M),
    ("onderleggertje", ONDERLEGGER_DIAMETER_M),
])
def test_round_scrape_plan_and_compensation_direction(label, diameter):
    center = np.array([0.40, 0.00])
    arm_xy = np.array([0.10, 0.00])  # arm is in -x direction from center
    cfg = ScrapeGraspConfig(camera_xy=None)  # uncalibrated fallback: face arm_xy

    plan = plan_scrape_grasp(label, center, table_z=0.02, arm_xy=arm_xy, cfg=cfg)

    # Outward direction points toward the arm (-x)
    assert np.allclose(plan.outward_dir, [-1.0, 0.0])
    radius = diameter / 2.0
    # Right finger is 4 cm inside the border
    assert np.isclose(np.linalg.norm(plan.right_finger_xy - center), radius - cfg.right_finger_inset_m)
    # Left finger is open_finger_span_m (~7.9 cm) outward from right finger
    assert np.isclose(np.linalg.norm(plan.left_finger_xy - plan.right_finger_xy), cfg.open_finger_span_m)
    # Hover is 5 cm above table_z, touch is at table_z
    assert np.isclose(plan.T_hover[2, 3], 0.02 + cfg.hover_height_m)
    assert np.isclose(plan.T_touch[2, 3], 0.02)
    assert np.allclose(plan.T_hover[:2, 3], plan.T_touch[:2, 3])
    # FingerCompensation sideways_dir must point from left finger -> right finger (+x, inward toward center)
    assert np.allclose(plan.comp.sideways_dir, [1.0, 0.0, 0.0])
    # End of compensated close shifts TCP ~39.5 mm toward right finger and ~14.2 mm up
    end_pose = plan.comp.pose_at(plan.comp.duration)
    assert np.isclose(end_pose[0, 3] - plan.T_touch[0, 3], cfg.open_finger_span_m / 2.0, atol=1e-4)
    assert end_pose[2, 3] > plan.T_touch[2, 3] + 0.010
    # T_lift is directly above the post-close pose
    assert np.allclose(plan.T_lift[:2, 3], end_pose[:2, 3])
    assert np.isclose(plan.T_lift[2, 3], end_pose[2, 3] + cfg.lift_height_m)


def test_serviette_plan_aligns_along_long_axis_closest_to_arm():
    center = np.array([0.30, -0.20])
    # Long axis along +x (yaw = 0) -> outward along +/-x
    arm_xy = np.array([0.60, -0.20])  # arm is on +x side
    cfg = ScrapeGraspConfig()

    plan = plan_scrape_grasp("serviette", center, table_z=0.0, yaw=0.0, arm_xy=arm_xy, cfg=cfg)

    assert plan.label == "paper_napkin"
    assert np.allclose(plan.outward_dir, [1.0, 0.0])
    half_l = SERVIETTE_LENGTH_M / 2.0
    assert np.allclose(plan.right_finger_xy, center + np.array([half_l - cfg.right_finger_inset_m, 0.0]))
    assert np.allclose(
        plan.left_finger_xy,
        center + np.array([half_l - cfg.right_finger_inset_m + cfg.open_finger_span_m, 0.0]),
    )
    # Sideways compensation points toward right finger (-x)
    assert np.allclose(plan.comp.sideways_dir, [-1.0, 0.0, 0.0])

    # With arm on -x side, outward_dir flips to -x and compensation flips to +x
    plan_neg = plan_scrape_grasp("paper_napkin", center, table_z=0.0, yaw=0.0, arm_xy=[0.00, -0.20], cfg=cfg)
    assert np.allclose(plan_neg.outward_dir, [-1.0, 0.0])
    assert np.allclose(plan_neg.comp.sideways_dir, [1.0, 0.0, 0.0])


def test_serviette_requires_yaw():
    with pytest.raises(ValueError, match="yaw"):
        plan_scrape_grasp("serviette", [0.3, -0.2], table_z=0.0, yaw=None)


def test_lid_not_implemented_yet():
    with pytest.raises(NotImplementedError):
        plan_object_grasp("lid", [0.3, -0.2], table_z=0.0)


def test_finger_pct_for_width_matches_parallelogram_kinematics():
    cfg = ScrapeGraspConfig()
    pct = finger_pct_for_width(CUP_DIAMETER_BOTTOM_M, cfg.finger)
    assert 0.0 < pct < 100.0
    opening_m = 2.0 * float(cfg.finger.tip(pct)[0])
    assert np.isclose(opening_m, CUP_DIAMETER_BOTTOM_M, atol=1e-4)


@pytest.mark.parametrize("axis,col,sign", [
    ("y", 1, 1.0),
    ("-y", 1, -1.0),
    ("x", 0, 1.0),
    ("-x", 0, -1.0),
])
def test_tcp_pose_horizontal_all_closing_axes(axis, col, sign):
    approach = np.array([0.0, -1.0])  # pointing along -y (horizontal)
    T = tcp_pose_horizontal([0.20, -0.40], approach, tcp_z=0.03, cfg=ScrapeGraspConfig(closing_axis=axis, cup_roll_deg=0.0))
    # TCP +z points horizontally along approach_dir
    assert np.allclose(T[:3, 2], [0.0, -1.0, 0.0])
    # Closing axis is strictly horizontal (z == 0) and points left -> right == cross(z_tcp, [0,0,1]) == [-1, 0, 0]
    closing_world = sign * T[:3, col]
    assert np.allclose(closing_world, [-1.0, 0.0, 0.0])
    assert np.isclose(closing_world[2], 0.0)
    # Proper right-handed rotation matrix
    assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)
    assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3))


def test_tcp_pose_horizontal_roll_connector_up():
    """Default cup wrist is rolled ~180 deg (172, J6 limit) about the approach axis (connector on top), z unchanged."""
    a = np.array([0.0, -1.0])
    T0 = tcp_pose_horizontal([0.2, -0.4], a, 0.03, cfg=ScrapeGraspConfig(cup_roll_deg=0.0))
    T1 = tcp_pose_horizontal([0.2, -0.4], a, 0.03, cfg=ScrapeGraspConfig())
    assert np.allclose(T1[:3, 2], T0[:3, 2])
    assert np.degrees(np.arccos(np.clip(T1[:3, 0] @ T0[:3, 0], -1, 1))) == pytest.approx(172.0, abs=0.01)
    assert np.isclose(np.linalg.det(T1[:3, :3]), 1.0)


def test_plan_cup_grasp_and_place_geometry():
    cfg = ScrapeGraspConfig(camera_xy=None)  # uncalibrated fallback: radial from robot base
    cup_xy = np.array([0.0, -0.50])
    table_z = -0.07
    plan = plan_cup_grasp(cup_xy, table_z, cfg=cfg)
    assert isinstance(plan, CupGraspPlan)
    # Approaches radially from base along [0, -1]
    assert np.allclose(plan.approach_dir, [0.0, -1.0])
    h = cfg.cup_grasp_height_m
    # Pre-grasp is 10 cm before cup center, cup_grasp_height_m above table_z
    assert np.allclose(plan.T_pregrasp[:3, 3], [0.0, -0.40, table_z + h])
    # Grasp is cup_overshoot_m PAST cup center, cup_grasp_height_m above table_z
    ov = cfg.cup_overshoot_m
    assert np.allclose(plan.T_grasp[:3, 3], [0.0, -0.50 - ov, table_z + h])
    # Lift is 10 cm higher than grasp, wrist stays strictly horizontal (TCP z[2] == 0)
    assert np.allclose(plan.T_lift[:3, 3], [0.0, -0.50 - ov, table_z + h + cfg.lift_height_m])
    for T in (plan.T_pregrasp, plan.T_grasp, plan.T_lift):
        assert np.isclose(T[2, 2], 0.0)

    # Place cup at [0.20, -0.40] keeping same horizontal wrist orientation
    drop = plan_place_cup([0.20, -0.40], table_z, approach_dir=plan.approach_dir, cfg=cfg)
    assert isinstance(drop, CupPlacePlan)
    # Fingertips are cup_overshoot_m past target cup center along approach_dir ([0, -1])
    assert np.allclose(drop.T_release[:2, 3], [0.20, -0.40 - ov])
    # Release Z is cup_grasp_height_m + release_clearance above table_z
    assert np.isclose(drop.T_release[2, 3], table_z + h + cfg.release_clearance_m)
    # Retreat backs away horizontally (along -approach_dir = +y) to 10 cm before cup center
    assert np.allclose(drop.T_retreat[:2, 3], [0.20, -0.30])
    assert np.isclose(drop.T_retreat[2, 3], drop.T_release[2, 3])


def test_pick_and_place_cup_keeps_wrist_horizontal_throughout():
    robot = _FakeRobot(arm_xy=(0.0, 0.0))
    gripper = _FakeGripper(robot.events)
    cfg = ScrapeGraspConfig()

    grasp, place = pick_and_place_object(
        robot, "cup",
        pick_center_xy=[0.0, -0.50],
        place_center_xy=[0.20, -0.40],
        table_z=-0.07,
        gripper=gripper,
        cfg=cfg,
    )
    assert isinstance(grasp, CupGraspPlan)
    assert isinstance(place, CupPlacePlan)

    # After pre-grasp, ALL arm moves (forward into cup, lift, transit to drop, lower, retreat) are MoveL
    # with wrist strictly horizontal (T[2, 2] == 0)!
    arm_moves = [e for e in robot.events if e[0].startswith("move_")]
    assert [e[0] for e in arm_moves] == [
        "move_to_tcp_pose",         # pre-grasp next to cup
        "move_linear_to_tcp_pose",  # forward 5 cm past cup center
        "move_linear_to_tcp_pose",  # lift straight up
        "move_linear_to_tcp_pose",  # horizontal transit to above drop point
        "move_linear_to_tcp_pose",  # lower to table
        "move_linear_to_tcp_pose",  # retreat horizontally backwards
    ]
    for _, pose, _ in arm_moves:
        assert np.isclose(pose[2, 2], 0.0)

    # Gripper sequence: open (0%) -> squeeze to bottom diameter (~50%) -> open (0%)
    grip_cmds = [(e[1], e[2]) for e in robot.events if e[0] == "gripper_set_both"]
    assert grip_cmds[0] == (0.0, 0.0)
    assert np.isclose(grip_cmds[1][0], grasp.squeeze_pct)
    assert np.isclose(grip_cmds[1][1], grasp.squeeze_pct)
    assert grip_cmds[2] == (0.0, 0.0)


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
    plan = plan_from_seen_object(obj, arm_xy=[0.0, -0.25], cfg=ScrapeGraspConfig(camera_xy=None))
    assert plan.label == "paper_plate"
    assert np.allclose(plan.outward_dir, [-1.0, 0.0])


class _FakeAction:
    def wait(self, timeout=None):
        class _Status:
            name = "SUCCEEDED"
        return _Status()


class _FakeSDK:
    def __init__(self, robot):
        self._robot = robot
        self.servo_poses = []
        self.started = False
        self.ended = False

        class _Pkg:
            tl_cur_pos = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        self.robot_state_pkg = _Pkg()

    def ServoMoveStart(self):
        self.started = True
        return 0

    def ServoCart(self, mode, desc_pos, pos_gain, cmdT=0.008):
        self.servo_poses.append(list(desc_pos))
        # Update fake robot TCP to the streamed pose (mm -> m)
        self._robot._tcp[:3, 3] = np.asarray(desc_pos[:3], float) / 1000.0
        self.robot_state_pkg.tl_cur_pos = list(desc_pos)
        return 0

    def ServoMoveEnd(self):
        self.ended = True
        return 0


class _FakeRobot:
    def __init__(self, arm_xy=(0.0, 0.0)):
        self.events = []
        self._tcp = np.eye(4)
        self._tcp[:2, 3] = arm_xy
        self.robot = _FakeSDK(self)

    def get_tcp_pose(self):
        return self._tcp.copy()

    def _convert_homogeneous_pose_to_fairino_pose(self, T):
        # [x_mm, y_mm, z_mm, 0, 0, 0]
        return np.array([T[0, 3] * 1000.0, T[1, 3] * 1000.0, T[2, 3] * 1000.0, 0.0, 0.0, 0.0])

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
        self.left = 0.0
        self.right = 0.0

    def set_speed(self, speed):
        self.events.append(("gripper_set_speed", speed))

    def set_both(self, left, right, wait=True):
        self.events.append(("gripper_set_both", left, right, wait))
        self.left = left
        self.right = right


def test_full_compensated_scrape_grasp_pipeline():
    robot = _FakeRobot(arm_xy=(0.0, 0.0))
    gripper = _FakeGripper(robot.events)
    # Fast finger_speed so the real-time ServoCart loop finishes quickly in tests
    cfg = ScrapeGraspConfig(finger_speed=1000.0, arm_lag=0.0, finger_delay=0.0, period=0.008)

    plan = pick_object(robot, "bord", center_xy=[0.4, 0.0], table_z=0.0, gripper=gripper, cfg=cfg)

    kinds = [e[0] for e in robot.events]
    assert kinds == [
        "move_to_tcp_pose",         # hover 5 cm above table
        "gripper_set_speed",        # 100 %/s for opening
        "gripper_set_both",         # open (0, 0)
        "move_linear_to_tcp_pose",  # descend to T_touch
        "gripper_set_speed",        # finger_speed for close
        "gripper_set_both",         # mirrored close (100, 100, wait=False)
        "move_linear_to_tcp_pose",  # vertical lift from post-close pose
    ]
    assert robot.robot.started and robot.robot.ended
    assert len(robot.robot.servo_poses) >= 5

    # Lift pose matches plan.T_lift (shifted sideways by ~39.5 mm and up by ~14.2 mm + lift_height_m)
    T_lift_sent = robot.events[-1][1]
    assert np.allclose(T_lift_sent[:3, 3], plan.T_lift[:3, 3], atol=1e-4)
    assert np.allclose(T_lift_sent[:3, :3], plan.T_touch[:3, :3])


def test_compensated_close_refuses_if_not_at_touch():
    robot = _FakeRobot(arm_xy=(0.0, 0.0))
    plan = plan_scrape_grasp("bord", [0.4, 0.0], table_z=0.0, arm_xy=[0.0, 0.0])
    # Robot is still at (0, 0), far from plan.T_touch
    with pytest.raises(RuntimeError, match="from T_touch"):
        compensated_close(robot, None, plan)


def test_pick_from_camera_skips_lid_and_picks_live_detection():
    class _FakeLocator:
        def get_objects(self):
            T_lid = np.eye(4)
            T_lid[:3, 3] = [0.30, 0.10, 0.02]
            T_plate = np.eye(4)
            T_plate[:3, 3] = [0.40, -0.10, 0.01]
            return [
                SeenObject("lid", 0.95, T_lid, (0.075, 0.075, 0.02), None, 0.0, np.zeros((4, 2)), 0.0),
                SeenObject("paper_plate", 0.88, T_plate, (0.181, 0.181, 0.01), None, 0.0, np.zeros((4, 2)), 0.0),
            ]

    robot = _FakeRobot(arm_xy=(0.0, -0.10))
    gripper = _FakeGripper(robot.events)
    cfg = ScrapeGraspConfig(finger_speed=1000.0, arm_lag=0.0, finger_delay=0.0, period=0.008)

    plan = pick_from_camera(robot, _FakeLocator(), gripper=gripper, cfg=cfg)
    assert plan.label == "paper_plate"
    assert np.allclose(plan.center_xy, [0.40, -0.10])
    assert robot.robot.started and robot.robot.ended


def test_plan_place_object_round_center_offset_and_z_clearance():
    cfg = ScrapeGraspConfig(camera_xy=None)
    # Picked bord from center [0.40, 0.0] with arm at [0.0, 0.0] -> closing_dir = [+1, 0]
    grasp = plan_scrape_grasp("bord", [0.40, 0.0], table_z=-0.07, arm_xy=[0.0, 0.0], cfg=cfg)
    assert np.allclose(grasp.closing_dir, [1.0, 0.0])
    expected_offset = BORD_DIAMETER_M / 2.0 - cfg.right_finger_inset_m
    assert np.isclose(grasp.center_offset_m, expected_offset)

    # Drop at target center [0.10, -0.50]: object sticks out +expected_offset along closing_dir (+x),
    # so closed TCP must go to target_center - expected_offset * [+1, 0]
    place = plan_place_object("bord", [0.10, -0.50], table_z=-0.07, current_closing_dir=grasp.closing_dir, cfg=cfg)
    assert np.allclose(place.place_tcp_xy, [0.10 - expected_offset, -0.50])
    # Object center = place_tcp_xy + center_offset_m * closing_dir == target_center_xy
    assert np.allclose(place.place_tcp_xy + place.center_offset_m * place.closing_dir, [0.10, -0.50])
    # Release Z sits above table_z by closed_z_offset + release_clearance_m (5 mm clears 2.7 mm mid-open dip)
    dz = closed_z_offset_m(cfg.finger)
    assert np.isclose(place.T_release[2, 3], -0.07 + dz + cfg.release_clearance_m)
    # T_above sits at object-diameter height above release, shifted toward right finger (+closing_dir)
    assert np.isclose(place.T_above[2, 3], place.T_release[2, 3] + BORD_DIAMETER_M)
    assert np.isclose(place.sweep_offset_m, cfg.place_sweep_ratio * BORD_DIAMETER_M)
    assert np.allclose(place.T_above[:2, 3], place.place_tcp_xy + place.sweep_offset_m * place.closing_dir)
    # T_retreat lifts straight up from T_release by lift_height_m
    assert np.allclose(place.T_retreat[:2, 3], place.place_tcp_xy)
    assert np.isclose(place.T_retreat[2, 3], place.T_release[2, 3] + cfg.lift_height_m)
    # Hand stays perpendicular to table
    assert np.allclose(place.T_release[:3, 2], [0.0, 0.0, -1.0])


def test_plan_place_serviette_rotates_wrist_to_target_yaw():
    cfg = ScrapeGraspConfig()
    # Pick serviette with long axis along +x (yaw = 0) -> grasped along x
    grasp = plan_scrape_grasp("serviette", [0.30, -0.20], table_z=0.0, yaw=0.0, arm_xy=[0.60, -0.20], cfg=cfg)
    # Place serviette rotated 90 deg (long axis along +y, yaw = pi/2) -> closing_dir must align along +/-y
    place = plan_place_object(
        "serviette", [0.0, -0.50], table_z=0.0, target_yaw=np.pi / 2, current_closing_dir=grasp.closing_dir, cfg=cfg
    )
    # closing_dir is parallel to target long axis (y) -> must be [0, +/-1]
    assert np.isclose(place.closing_dir[0], 0.0)
    assert np.isclose(abs(place.closing_dir[1]), 1.0)
    # TCP closing_axis (-x) in world frame must equal place.closing_dir
    assert np.allclose(-place.T_release[:2, 0], place.closing_dir)
    # Reconstructed object center lands on target [0.0, -0.50]
    assert np.allclose(place.place_tcp_xy + place.center_offset_m * place.closing_dir, [0.0, -0.50])


def test_pick_and_place_object_full_sequence():
    robot = _FakeRobot(arm_xy=(0.0, 0.0))
    gripper = _FakeGripper(robot.events)
    cfg = ScrapeGraspConfig(finger_speed=1000.0, arm_lag=0.0, finger_delay=0.0, period=0.008)

    grasp, place = pick_and_place_object(
        robot, "onderlegger",
        pick_center_xy=[0.35, -0.30],
        place_center_xy=[0.05, -0.50],
        table_z=-0.07,
        gripper=gripper,
        cfg=cfg,
    )
    assert grasp.label == "onderleggertje"
    assert place.label == "onderleggertje"
    # Last gripper command opened the fingers back to 0 % to release
    gripper_cmds = [e for e in robot.events if e[0] == "gripper_set_both"]
    assert gripper_cmds[-1] == ("gripper_set_both", 0.0, 0.0, True)
    # Final arm pose is place.T_retreat
    assert np.allclose(robot.events[-1][1], place.T_retreat)


def test_canonical_label():
    assert canonical_label("bord") == "paper_plate"
    assert canonical_label("onderlegger") == "onderleggertje"
    assert canonical_label("serviette") == "paper_napkin"
    assert canonical_label("cup") == "coffee_cup"
    assert canonical_label("lid") == "lid"
    with pytest.raises(ValueError):
        canonical_label("banana")


def test_lid_on_cup_plan_and_flow():
    from tasks.hard_code_per_object import (
        CUP_HEIGHT_M, LID2_TAP_M, LID2_UP_M, LID_CLOSE_PCT, LidOnCupPlan, execute_lid_on_cup, plan_lid_on_cup,
    )

    cfg = ScrapeGraspConfig()
    table_z = -0.07
    plan = plan_lid_on_cup([0.15, -0.45], [0.25, -0.40], table_z, arm_xy=[0.0, 0.0], cfg=cfg)
    assert isinstance(plan, LidOnCupPlan)
    # Centred on the lid, open fingertips 6 mm above the table, hand straight down
    assert np.allclose(plan.T_touch[:3, 3], [0.15, -0.45, table_z + 0.006])
    assert np.allclose(plan.T_touch[:3, 2], [0.0, 0.0, -1.0])
    # Close: arm only rises (no sideways scrape), by exactly the fingertip drop at 52 %
    rise = plan.comp.offset_at(plan.comp.duration)
    assert np.allclose(rise[:2], 0.0)
    assert np.isclose(rise[2], closed_z_offset_m(cfg.finger, 0.0, LID_CLOSE_PCT))
    # Release: lid centre over cup centre, fingertips 1 cm above the 9.4 cm rim
    assert np.allclose(plan.T_release[:2, 3], [0.25, -0.40])
    assert np.isclose(plan.T_release[2, 3] - rise[2], table_z + CUP_HEIGHT_M + 0.01)

    robot = _FakeRobot(arm_xy=(0.0, 0.0))
    gripper = _FakeGripper(robot.events)

    def fake_close(r, g, pl):  # no ServoCart in the fake: jump to the post-close pose
        g.set_both(pl.comp.end, pl.comp.end)
        r._tcp = pl.comp.pose_at(pl.comp.duration)

    execute_lid_on_cup(robot, plan, gripper=gripper, cfg=cfg, close_fn=fake_close)
    moves = [(e[0], float(e[1][2, 3])) for e in robot.events if e[0].startswith("move_")]
    z_rel = plan.T_release[2, 3]
    assert [m[0] for m in moves] == ["move_to_tcp_pose"] + ["move_linear_to_tcp_pose"] * 7
    assert np.allclose([m[1] for m in moves][4:], [z_rel, z_rel + LID2_UP_M, z_rel + LID2_UP_M - LID2_TAP_M,
                                                   z_rel + LID2_UP_M])
    grips = [(e[1], e[2]) for e in robot.events if e[0] == "gripper_set_both"]
    assert grips == [(0.0, 0.0), (LID_CLOSE_PCT, LID_CLOSE_PCT), (0.0, 0.0), (100.0, 100.0)]
    speeds = [e[1] for e in robot.events if e[0] == "gripper_set_speed"]
    assert 400 in speeds  # release at max speed


def test_cup_approaches_from_behind_in_camera_frame_and_pushes_through():
    cam_xy = (-0.65, -0.35)
    cup_xy = np.array([0.15, -0.35])  # directly in +x from camera -> ray = [+1, 0]
    cfg = ScrapeGraspConfig(camera_xy=cam_xy)

    cands = cup_approach_candidates(cup_xy, camera_xy=cam_xy)
    assert len(cands) == 2
    assert np.allclose(cands[0], [-1.0, 0.0])  # 1st: from behind cup, toward camera (-ray)
    assert np.allclose(cands[1], [1.0, 0.0])   # 2nd: fallback from camera side (+ray, same depth axis)

    plan = plan_cup_grasp(cup_xy, table_z=-0.07, cfg=cfg)
    assert np.allclose(plan.approach_dir, [-1.0, 0.0])
    # Pre-grasp starts BEHIND the cup (further from camera than cup_xy)
    assert plan.T_pregrasp[0, 3] == pytest.approx(cup_xy[0] + cfg.cup_approach_standoff_m)
    # Grasp pushes PAST the cup center toward the camera (closer to camera than cup_xy)
    assert plan.T_grasp[0, 3] == pytest.approx(cup_xy[0] - cfg.cup_overshoot_m)


def test_cup_resolve_falls_back_to_camera_side_along_same_depth_axis():
    cam_xy = (-0.65, -0.35)
    cup_xy = np.array([0.15, -0.35])
    cfg = ScrapeGraspConfig(camera_xy=cam_xy, cup_roll_deg=0.0)
    plan = plan_cup_grasp(cup_xy, table_z=-0.07, cfg=cfg)
    assert np.allclose(plan.approach_dir, [-1.0, 0.0])

    # Fake robot where only +x approach (TCP z = [+1, 0, 0]) has IK; -x approach returns None.
    class _OneWayRobot:
        class _SDK:
            def GetJointSoftLimitDeg(self, flag=1):
                return 0, [-175.0, 175.0] * 6

        def __init__(self):
            self.robot = self._SDK()

        def get_joint_configuration(self):
            return np.zeros(6)

        def inverse_kinematics(self, T, seed=None):
            return np.zeros(6) if float(T[0, 2]) > 0.5 else None

    resolved, q_first, issues = resolve_plan_reachability(_OneWayRobot(), plan, cfg)
    assert not issues
    assert q_first is not None
    assert isinstance(resolved, CupGraspPlan)
    assert np.allclose(resolved.approach_dir, [1.0, 0.0])  # fell back to +ray on exact same depth axis


@pytest.mark.parametrize("label", ["paper_plate", "onderleggertje"])
def test_round_scrape_grabs_side_perpendicular_to_camera_ray(label):
    cam_xy = (-0.65, -0.35)
    obj_xy = np.array([0.05, -0.45])
    ray = (obj_xy - np.asarray(cam_xy)) / np.linalg.norm(obj_xy - np.asarray(cam_xy))
    cfg = ScrapeGraspConfig(camera_xy=cam_xy)

    cands = round_scrape_outward_candidates(obj_xy, camera_xy=cam_xy)
    assert len(cands) == 2
    assert np.isclose(np.dot(cands[0], ray), 0.0, atol=1e-6)
    assert np.allclose(cands[1], -cands[0])
    # First candidate faces the robot base (0, 0) for shortest reach
    assert float(np.dot(cands[0], -obj_xy)) > 0.0

    plan = plan_scrape_grasp(label, obj_xy, table_z=-0.07, arm_xy=[0.20, -0.60], cfg=cfg)
    assert np.isclose(np.dot(plan.outward_dir, ray), 0.0, atol=1e-6)
    assert np.allclose(plan.outward_dir, cands[0])


def test_serviette_keeps_long_axis_with_camera_xy():
    cam_xy = (-0.65, -0.35)
    cfg = ScrapeGraspConfig(camera_xy=cam_xy)
    # Napkin rotated 30 deg: long axis is [cos(30), sin(30)], NOT forced to camera ray
    yaw = float(np.radians(30.0))
    plan = plan_scrape_grasp("serviette", [0.10, -0.45], table_z=-0.07, yaw=yaw, arm_xy=[0.50, -0.20], cfg=cfg)
    expected_long = np.array([np.cos(yaw), np.sin(yaw)])
    assert np.allclose(plan.outward_dir, expected_long)


def test_default_camera_xy_loads_from_table_json():
    cam_xy = default_camera_xy()
    assert cam_xy is not None
    assert len(cam_xy) == 2
    assert ScrapeGraspConfig().camera_xy == cam_xy


def test_motion_executor_prefers_camera_aligned_directions():
    from tasks.motion_executor import ObjectPose, grab_object

    cam_xy = (-0.65, -0.35)
    cfg = ScrapeGraspConfig(camera_xy=cam_xy)

    cup_pose = ObjectPose(0.15, -0.35)
    cup_plan = grab_object(None, None, "coffee_cup", cup_pose, -0.07, cfg=cfg, dry_run=True)
    assert np.allclose(cup_plan.approach_dir, [-1.0, 0.0])

    plate_pose = ObjectPose(0.05, -0.45)
    ray = (plate_pose.xy - np.asarray(cam_xy)) / np.linalg.norm(plate_pose.xy - np.asarray(cam_xy))
    plate_plan = grab_object(None, None, "paper_plate", plate_pose, -0.07, cfg=cfg, dry_run=True)
    assert np.isclose(np.dot(plate_plan.outward_dir, ray), 0.0, atol=1e-6)


@pytest.mark.parametrize("label,extent_m,yaw", [
    ("onderleggertje", ONDERLEGGER_DIAMETER_M, None),
    ("paper_plate", BORD_DIAMETER_M, None),
    ("paper_napkin", SERVIETTE_LENGTH_M, 0.0),
])
def test_flat_place_anti_fold_sweep_direction_and_diameter_height(label, extent_m, yaw):
    cfg = ScrapeGraspConfig(camera_xy=None)
    closing_dir = np.array([0.0, -1.0])  # left -> right finger points along -y
    place = plan_place_object(label, [0.05, -0.45], table_z=-0.07, target_yaw=yaw, current_closing_dir=closing_dir, cfg=cfg)

    # T_above is at object-diameter height above release and shifted in +closing_dir (right-finger direction)
    assert np.isclose(place.T_above[2, 3] - place.T_release[2, 3], extent_m)
    delta_xy = place.T_release[:2, 3] - place.T_above[:2, 3]
    # Descent motion (T_above -> T_release) moves horizontally strictly in -closing_dir (left-finger direction)
    assert float(np.dot(delta_xy, -place.closing_dir)) == pytest.approx(place.sweep_offset_m)
    assert place.sweep_offset_m > 0.0
    # Final release pose puts the object center exactly on target_center_xy
    assert np.allclose(place.T_release[:2, 3] + place.center_offset_m * place.closing_dir, [0.05, -0.45])


def test_left_claw_always_outside_and_right_finger_inside_with_footprint():
    """Left claw (+x_tcp for closing_axis='-x') must stay outside footprint; right finger (-x_tcp) inside."""
    # 1. Folded/narrowed napkin along long axis (visible half-length 76 mm vs nominal 98.5 mm)
    c_xy = np.array([0.20, -0.45])
    narrow_fp = np.array([
        [0.20 - 0.076, -0.45 - 0.050],
        [0.20 + 0.076, -0.45 - 0.050],
        [0.20 + 0.076, -0.45 + 0.050],
        [0.20 - 0.076, -0.45 + 0.050],
    ])
    T = np.eye(4)
    T[:3, 3] = [c_xy[0], c_xy[1], -0.066]
    nap_obj = SeenObject("paper_napkin", 0.9, T, (0.152, 0.100, 0.004), 0.0, -0.07, narrow_fp, 0.0)
    plan_n = plan_from_seen_object(nap_obj, arm_xy=[0.50, -0.45])
    # outward_dir is [+1, 0]; visible edge is at +0.076 -> right finger must stay strictly inside (< +0.076),
    # left claw strictly outside (> +0.076 + 0.020)
    r_proj = float(np.dot(plan_n.right_finger_xy - c_xy, plan_n.outward_dir))
    l_proj = float(np.dot(plan_n.left_finger_xy - c_xy, plan_n.outward_dir))
    assert r_proj < 0.076
    assert l_proj > 0.076 + 0.020
    # TCP +x points toward left_finger_xy (outside), TCP -x points toward right_finger_xy (inside)
    assert np.allclose(plan_n.T_touch[:2, 0], plan_n.outward_dir)
    assert np.allclose(-plan_n.T_touch[:2, 0], plan_n.closing_dir)

    # 2. Extended footprint on one side -> left claw pushes out to stay at least 20 mm outside footprint
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    wide_fp = np.column_stack([c_xy[0] + 0.115 * np.cos(ang), c_xy[1] + 0.115 * np.sin(ang)])
    plate_obj = SeenObject("paper_plate", 0.9, T, (0.23, 0.23, 0.02), None, -0.07, wide_fp, 0.0)
    plan_p = plan_from_seen_object(plate_obj, arm_xy=[0.0, -0.45])
    l_proj_p = float(np.dot(plan_p.left_finger_xy - c_xy, plan_p.outward_dir))
    r_proj_p = float(np.dot(plan_p.right_finger_xy - c_xy, plan_p.outward_dir))
    assert l_proj_p >= 0.115 + 0.019
    assert r_proj_p < 0.115
    assert np.allclose(plan_p.T_touch[:2, 0], plan_p.outward_dir)


def test_scrape_preload_keeps_touch_exact_and_disables_under_hover():
    from tasks.finger_compensation import FingerCompensation

    cfg_live = ScrapeGraspConfig()
    # Napkin is soft/compressible and keeps downward scrape preload to help the claw scoop under it.
    plan_napkin = plan_scrape_grasp("paper_napkin", [0.20, -0.45], table_z=-0.072, yaw=0.0, arm_xy=[0.0, -0.45], cfg=cfg_live)
    assert np.isclose(plan_napkin.T_touch[2, 3], -0.072)
    assert np.isclose(plan_napkin.comp.z_preload_m, cfg_live.scrape_preload_m)
    # Ramps from 0 at T_touch to full -scrape_preload_m once closure is past 25 %
    assert np.allclose(plan_napkin.comp.pose_at(0.0)[:3, 3], plan_napkin.T_touch[:3, 3])
    unloaded = FingerCompensation(
        plan_napkin.T_touch,
        start=cfg_live.finger_start_pct,
        end=cfg_live.finger_end_pct,
        speed=cfg_live.finger_speed,
        fixed="right",
        finger=cfg_live.finger,
        closing_axis=plan_napkin.comp.closing_axis,
    )
    assert np.isclose(
        unloaded.pose_at(plan_napkin.comp.duration)[2, 3] - plan_napkin.comp.pose_at(plan_napkin.comp.duration)[2, 3],
        cfg_live.scrape_preload_m,
    )

    # Rigid/thin round items (paper_plate, onderleggertje) keep 0 preload so the fixed non-claw finger
    # does not press into the table/object and stall the servo.
    for round_lbl in ("paper_plate", "onderleggertje"):
        plan_round = plan_scrape_grasp(round_lbl, [0.20, -0.45], table_z=-0.072, arm_xy=[0.0, -0.45], cfg=cfg_live)
        assert plan_round.comp.z_preload_m == 0.0

    cfg_hover = ScrapeGraspConfig(surface_z_offset_m=0.020)
    plan_hover = plan_scrape_grasp("paper_napkin", [0.20, -0.45], table_z=-0.072, yaw=0.0, arm_xy=[0.0, -0.45], cfg=cfg_hover)
    assert plan_hover.comp.z_preload_m == 0.0


def test_cup_check_plan_reachability_samples_intermediate_approach():
    from tasks.hard_code_per_object import check_plan_reachability

    cfg = ScrapeGraspConfig(camera_xy=(-0.65, -0.35), cup_roll_deg=0.0)
    plan = plan_cup_grasp([0.15, -0.35], table_z=-0.07, cfg=cfg)
    mid_x = 0.5 * (plan.T_pregrasp[0, 3] + plan.T_grasp[0, 3])

    class _MidDeadRobot:
        class _SDK:
            def GetJointSoftLimitDeg(self, flag=1):
                return 0, [-175.0, 175.0] * 6

        def __init__(self):
            self.robot = self._SDK()

        def get_joint_configuration(self):
            return np.zeros(6)

        def inverse_kinematics(self, T, seed=None):
            # Both endpoints pass, but the middle of the 18 cm approach has no IK solution.
            if abs(float(T[0, 3]) - mid_x) < 0.04:
                return None
            return np.zeros(6)

    _, issues = check_plan_reachability(_MidDeadRobot(), plan)
    assert any("cup_approach_" in iss for iss in issues)


def test_approach_cup_steps_via_midpoint_when_full_jump_fails_live_seed():
    from tasks.hard_code_per_object import approach_cup

    cfg = ScrapeGraspConfig(camera_xy=(-0.65, -0.35), cup_roll_deg=0.0)
    plan = plan_cup_grasp([0.15, -0.35], table_z=-0.07, cfg=cfg)

    class _Action:
        def wait(self, timeout=None):
            return type("S", (), {"name": "SUCCEEDED"})()

    class _StepRobot:
        def __init__(self):
            self._tcp = plan.T_pregrasp.copy()
            self._q = np.zeros(6)
            self.moves: list[np.ndarray] = []

        def get_tcp_pose(self):
            return self._tcp.copy()

        def get_joint_configuration(self):
            return self._q.copy()

        def is_tcp_pose_reachable(self, T):
            # Reject a jump > 10 cm from current TCP, mimicking local GetInverseKinRef convergence failure
            return float(np.linalg.norm(T[:3, 3] - self._tcp[:3, 3])) <= 0.10

        def inverse_kinematics(self, T, seed=None):
            seed_arr = self._q if seed is None else np.asarray(seed, dtype=float)
            # Represent step-size sensitivity: succeed if target is within 10 cm of pose implied by seed[0]
            cur_x = float(plan.T_pregrasp[0, 3]) + float(seed_arr[0])
            if abs(float(T[0, 3]) - cur_x) > 0.10:
                return None
            q = seed_arr.copy()
            q[0] = float(T[0, 3]) - float(plan.T_pregrasp[0, 3])
            return q

        def move_linear_to_tcp_pose(self, T, linear_speed=None):
            assert self.is_tcp_pose_reachable(T)
            self.moves.append(T.copy())
            self._tcp = T.copy()
            self._q[0] = float(T[0, 3]) - float(plan.T_pregrasp[0, 3])
            return _Action()

    r = _StepRobot()
    approach_cup(r, plan, cfg)
    assert len(r.moves) == 3  # 18 cm jump > 12 cm -> 1/3, 2/3, T_grasp
    assert np.allclose(r.moves[-1], plan.T_grasp)
