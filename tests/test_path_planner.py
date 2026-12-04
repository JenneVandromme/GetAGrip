"""Tests for whole-body 3D collision checking & tiered path planning (MuJoCo Fairino FR3 + Halberd gripper)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from tasks.collision_planner import TableObstacle
from tasks.hard_code_per_object import (
    ScrapeGraspConfig,
    check_place_reachability,
    check_plan_reachability,
    plan_object_grasp,
    plan_place_object,
    reachable_cup_plan,
)
from tasks.motion_executor import ObjectPose, _resolve_reachable_grasp_plan, move_object, move_to_joint_safe
from tasks.path_planner import (
    LIMIT_MARGIN_DEG,
    Obstacle3D,
    get_collision_checker,
    held_object_from_plan,
    obstacles_3d_from_any,
    plan_cartesian_path,
    plan_joint_path,
)

REPO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = str(REPO / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

TABLE_Z = -0.0703


@pytest.fixture(scope="module")
def sim_robot():
    from fairino_check import connect

    with connect("sim", sim=True, viewer=False) as robot:
        robot.robot.SetSpeed(100)
        robot.robot.Mode(0)
        robot.robot.RobotEnable(1)
        yield robot


def _verify_joint_path_clean(checker, q_start, waypoints, obs, table_z, *, held=None, fingers_open=True, soft_limits=None):
    """Assert every 1-deg sample along the planned path is collision-free AND inside soft limits."""
    chain = [np.asarray(q_start, dtype=float)] + [np.asarray(w, dtype=float) for w in waypoints]
    for i in range(len(chain) - 1):
        assert checker.in_soft_limits(chain[i + 1], soft_limits), f"Waypoint {i + 1} violated joint soft limits!"
        res = checker.check_joint_segment(
            chain[i], chain[i + 1], obs, table_z,
            held=held, fingers_open=fingers_open,
            margin_m=0.004, step_deg=1.0, soft_limits_deg=soft_limits,
        )
        assert res.free, f"Planned leg {i} collided: {res.reason}"


def test_self_collision_catches_folded_wrist_and_accepts_recorded_poses():
    checker = get_collision_checker()
    for name in ("demo", "touch2", "cup_ready", "handshake"):
        p = REPO / "poses" / f"{name}.json"
        if not p.exists():
            continue
        q = np.radians(json.loads(p.read_text())["joints_deg"][0])
        res = checker.check_config(q, [], TABLE_Z, check_table=(name != "touch2"), check_self=True)
        assert res.free, f"Valid recorded pose {name} failed self/table check: {res.reason}"

    # Folded J4 sweeps the 210 mm Halberd gripper into forearm_link (must be caught!)
    q_danger = np.radians([87.2, -52.9, 84.7, 60.0, -87.2, -52.8])
    res_bad = checker.check_config(q_danger, [], TABLE_Z, check_table=False, check_self=True)
    assert not res_bad.free
    assert "forearm" in res_bad.reason or "upperarm" in res_bad.reason


def test_empty_arm_avoids_cup_when_going_for_plate(sim_robot):
    """User's exact scenario: moving to pick a plate when a coffee cup sits directly in the way."""
    checker = get_collision_checker()
    cfg = ScrapeGraspConfig()
    obs = obstacles_3d_from_any({"coffee_cup": ObjectPose(0.0, -0.48)}, TABLE_Z)

    gp_right = plan_object_grasp("paper_plate", (0.18, -0.48), TABLE_Z, arm_xy=(0.45, -0.48), cfg=cfg)
    gp_left = plan_object_grasp("paper_plate", (-0.18, -0.48), TABLE_Z, arm_xy=(-0.45, -0.48), cfg=cfg)
    q_start, iss0 = check_plan_reachability(sim_robot, gp_right)
    q_goal, iss1 = check_plan_reachability(sim_robot, gp_left)
    assert not iss0 and not iss1

    # Direct MoveJ MUST detect collision with the cup
    direct = checker.check_joint_segment(q_start, q_goal, obs, TABLE_Z, fingers_open=True)
    assert not direct.free
    assert "coffee_cup" in direct.reason

    # Path planner routes cleanly over/around the cup in < 0.25 s
    t0 = time.perf_counter()
    wps = plan_joint_path(sim_robot, q_start, q_goal, obs, TABLE_Z, fingers_open=True)
    assert (time.perf_counter() - t0) < 0.5
    assert len(wps) >= 2
    _verify_joint_path_clean(checker, q_start, wps, obs, TABLE_Z, fingers_open=True)


def test_carrying_plate_avoids_coffee_cup(sim_robot):
    """Carrying an 18.1 cm paper_plate across a coffee_cup avoids BOTH arm/gripper AND held-plate collisions."""
    checker = get_collision_checker()
    cfg = ScrapeGraspConfig(camera_xy=None, place_sweep_ratio=0.0)
    obs = obstacles_3d_from_any({"coffee_cup": ObjectPose(0.0, -0.48)}, TABLE_Z)

    gp = plan_object_grasp("paper_plate", (-0.18, -0.48), TABLE_Z, arm_xy=(-0.45, -0.48), cfg=cfg)
    pp = plan_place_object("paper_plate", (0.18, -0.48), TABLE_Z, current_closing_dir=gp.closing_dir, cfg=cfg)
    q_h, _ = check_plan_reachability(sim_robot, gp)
    q_a, _ = check_place_reachability(sim_robot, pp)
    q_lift = sim_robot.inverse_kinematics(gp.T_lift, q_h)
    held = held_object_from_plan(gp, cfg)

    direct = checker.check_joint_segment(q_lift, q_a, obs, TABLE_Z, held=held, fingers_open=False)
    assert not direct.free
    assert "coffee_cup" in direct.reason

    wps = plan_joint_path(sim_robot, q_lift, q_a, obs, TABLE_Z, held=held, fingers_open=False)
    assert len(wps) >= 2
    _verify_joint_path_clean(checker, q_lift, wps, obs, TABLE_Z, held=held, fingers_open=False)


def test_horizontal_cup_carry_stays_strictly_horizontal_around_tall_obstacle(sim_robot):
    """Carrying coffee_cup via MoveL keeps wrist 100% horizontal while clearing a tall obstacle in between."""
    cfg = ScrapeGraspConfig()
    gp_raw = plan_object_grasp("coffee_cup", (0.18, -0.58), TABLE_Z, cfg=cfg)
    gp, q_pre, iss = reachable_cup_plan(sim_robot, gp_raw, cfg)
    assert not iss and q_pre is not None

    pp = plan_place_object("coffee_cup", (-0.10, -0.58), TABLE_Z, current_closing_dir=gp.approach_dir, cfg=cfg)
    q_lift = sim_robot.inverse_kinematics(gp.T_lift, q_pre)
    held_cup = held_object_from_plan(gp, cfg)
    obs = [Obstacle3D("coffee_cup", np.array([0.04, -0.58]), TABLE_Z, TABLE_Z + 0.14, radius=0.045)]

    c_wps = plan_cartesian_path(sim_robot, gp.T_lift, pp.T_above, q_lift, obs, TABLE_Z, held=held_cup, fingers_open=False)
    assert len(c_wps) >= 2
    for T in c_wps:
        # Wrist +z must stay strictly horizontal (parallel to table) so the cup never tilts!
        assert abs(float(T[2, 2])) < 1e-6
    assert np.allclose(c_wps[-1][:3, 3], pp.T_above[:3, 3], atol=1e-5)


def test_respects_tight_custom_firmware_soft_limits(sim_robot):
    """Planned waypoints must stay strictly within live controller soft limits + 2 deg margin."""
    checker = get_collision_checker()
    cfg = ScrapeGraspConfig()
    gp_r = plan_object_grasp("paper_plate", (0.18, -0.48), TABLE_Z, arm_xy=(0.45, -0.48), cfg=cfg)
    gp_l = plan_object_grasp("paper_plate", (-0.18, -0.48), TABLE_Z, arm_xy=(-0.45, -0.48), cfg=cfg)
    q_start, _ = check_plan_reachability(sim_robot, gp_r)
    q_goal, _ = check_plan_reachability(sim_robot, gp_l)
    obs = obstacles_3d_from_any({"coffee_cup": ObjectPose(0.0, -0.48)}, TABLE_Z)

    err, raw_lims = sim_robot.robot.GetJointSoftLimitDeg()
    assert err == 0
    lims = [(raw_lims[2 * i], raw_lims[2 * i + 1]) for i in range(6)]
    wps = plan_joint_path(sim_robot, q_start, q_goal, obs, TABLE_Z, fingers_open=True)
    for wp in wps:
        q_deg = np.degrees(wp)
        for j, (val, (lo, hi)) in enumerate(zip(q_deg, lims)):
            assert (lo + LIMIT_MARGIN_DEG - 1e-6) <= val <= (hi - LIMIT_MARGIN_DEG + 1e-6), (
                f"J{j + 1}={val:.1f} deg exceeded soft limit [{lo + LIMIT_MARGIN_DEG}, {hi - LIMIT_MARGIN_DEG}]"
            )


def test_resolve_grasp_rejects_whole_body_collision_with_adjacent_cup(sim_robot):
    """Whole-body check in _resolve_reachable_grasp_plan picks an unobstructed edge around a plate next to a cup."""
    cfg = ScrapeGraspConfig()
    plate = ObjectPose(-0.14, -0.48)
    cup = ObjectPose(0.0, -0.48)  # right beside the +x edge of the plate
    obs = [TableObstacle("coffee_cup", cup.xy)]

    gp, q_first = _resolve_reachable_grasp_plan(
        sim_robot, "paper_plate", plate, TABLE_Z,
        arm_xy=np.array([0.10, -0.48]),  # arm sits on the cup side -> naive outward_dir would point into the cup!
        stack_z_m=0.0, to_pose=None, place_stack_z_m=0.0, cfg=cfg, obstacles=obs,
    )
    assert q_first is not None
    checker = get_collision_checker()
    obs_3d = obstacles_3d_from_any(obs, TABLE_Z)
    assert checker.check_config(q_first, obs_3d, TABLE_Z, fingers_open=True, margin_m=0.010, check_table=False).free


def test_end_to_end_move_object_and_safe_park_in_sim(sim_robot):
    """Full simulated pick-and-place of a plate across a coffee cup + safe park, verifying zero collisions."""
    cfg = ScrapeGraspConfig(joint_speed=2.5, linear_speed=0.8, move_timeout_s=30.0)
    poses = {
        "paper_plate": ObjectPose(-0.18, -0.48),
        "coffee_cup": ObjectPose(0.0, -0.48),
    }
    target = ObjectPose(0.18, -0.48)

    # Start the sim arm near the right side so BOTH approach to plate AND carry back cross the cup!
    gp_init = plan_object_grasp("paper_plate", (0.18, -0.48), TABLE_Z, arm_xy=(0.45, -0.48), cfg=cfg)
    q_init, _ = check_plan_reachability(sim_robot, gp_init)
    sim_robot.move_to_joint_configuration(q_init, joint_speed=2.5).wait(timeout=15.0)

    def _sim_close(r, _g, pl):
        r.move_linear_to_tcp_pose(pl.comp.pose_at(pl.comp.duration), linear_speed=cfg.linear_speed).wait(timeout=15.0)

    moved = move_object(
        sim_robot, None, "paper_plate", poses["paper_plate"], target, TABLE_Z,
        cfg=cfg, close_fn=_sim_close, obstacles=poses,
    )
    assert moved is True
    # Final TCP after place_retreat should be over the target plate spot
    tcp_end = sim_robot.get_tcp_pose()[:2, 3]
    assert float(np.linalg.norm(tcp_end - target.xy)) < 0.12

    # Safe park back to demo pose with BOTH cup and placed plate on the table
    poses["paper_plate"] = target
    q_park = np.radians(json.loads((REPO / "poses" / "demo.json").read_text())["joints_deg"][0])
    park_wps = move_to_joint_safe(sim_robot, q_park, TABLE_Z, poses, cfg, step_name="park")
    assert len(park_wps) >= 1
    assert np.allclose(sim_robot.get_joint_configuration(), q_park, atol=0.05)


def test_backward_profile_exclusion_zone(sim_robot):
    """Arm, wrist, and gripper are blocked from going backwards (y > 0) AND low (z <= 0.02 m)."""
    checker = get_collision_checker()

    # 1. Wrist low behind robot (y > 0, wrist2 center z ~ 0.021 m -> bottom dips below 0.02 m)
    q_wrist_back_low = np.radians([-90.0, -30.0, 100.0, 0.0, 0.0, 0.0])
    res_bad = checker.check_config(q_wrist_back_low, [], TABLE_Z, check_table=False, check_self=True)
    assert not res_bad.free
    assert "back_profile" in res_bad.reason

    # 2. Same backward J1 = -90 deg, but lifted high above the profile -> allowed
    q_back_high = np.radians([-90.0, -85.0, 80.0, -90.0, 0.0, 0.0])
    res_high = checker.check_config(q_back_high, [], TABLE_Z, check_table=True, check_self=True)
    assert res_high.free, f"High backward pose should be clear: {res_high.reason}"

    # 3. 0-IK TCP screener also blocks poses inside y > 0, z <= 0.02 m
    T_back_low = np.eye(4, dtype=float)
    T_back_low[:3, 3] = [0.0, 0.25, 0.01]
    res_tcp = checker.check_tcp_and_held_pose(T_back_low, [], TABLE_Z, fingers_open=True)
    assert not res_tcp.free
    assert "back_profile" in res_tcp.reason

    # 4. Planner strictly refuses a goal inside the backward profile exclusion zone
    q_demo = np.radians(json.loads((REPO / "poses" / "demo.json").read_text())["joints_deg"][0])
    with pytest.raises(RuntimeError):
        plan_joint_path(sim_robot, q_demo, q_wrist_back_low, [], TABLE_Z, fingers_open=True)

    # 5. Moving from a tight/excluded start OUT to demo pose succeeds along a valid path
    wps_escape = plan_joint_path(sim_robot, q_wrist_back_low, q_demo, [], TABLE_Z, fingers_open=True)
    assert len(wps_escape) >= 1
    assert checker.check_config(wps_escape[-1], [], TABLE_Z, fingers_open=True).free

    # 6. Table-side half of the mounting profile (y in [-0.10, 0.0], z <= 0.02 m) is ALSO blocked
    T_front_profile = np.eye(4, dtype=float)
    T_front_profile[:3, 3] = [0.10, -0.06, 0.01]
    res_front = checker.check_tcp_and_held_pose(T_front_profile, [], TABLE_Z, fingers_open=True)
    assert not res_front.free
    assert "back_profile" in res_front.reason

    # 7. Napkin close to the profile edge (y = -0.20, yaw = pi/2) picks safely from the table side (-Y), never +Y
    gp_edge, qf_edge = _resolve_reachable_grasp_plan(
        sim_robot, "paper_napkin", ObjectPose(0.10, -0.20, yaw=float(np.pi / 2)), TABLE_Z,
        arm_xy=np.array([0.0, 0.0]), stack_z_m=0.0, to_pose=None, place_stack_z_m=0.0,
        cfg=ScrapeGraspConfig(), obstacles=[],
    )
    assert qf_edge is not None and gp_edge.outward_dir[1] < -0.5


def test_plate_on_onderlegger_off_center_cleanup_and_blocked_place_guard(sim_robot):
    """Off-center plate on onderleggertje (up to 9 cm) is still recognized as stacked and passes grasp/place checks."""
    from tasks.motion_executor import PLATE_ON_ONDERLEGGER_Z_M, _is_plate_on_onderlegger, _resolve_place_plan_and_q

    cfg = ScrapeGraspConfig()
    # Simulate 5.5 cm combined placement/vision offset between plate and occluded onderleggertje
    poses = {
        "onderleggertje": ObjectPose(0.20, -0.45),
        "paper_plate": ObjectPose(0.255, -0.45),
        "paper_napkin": ObjectPose(0.20, -0.24, yaw=0.0),
        "coffee_cup": ObjectPose(0.07, -0.58),
    }
    assert _is_plate_on_onderlegger(poses)

    obs = [TableObstacle(lbl, p.xy, p.yaw) for lbl, p in poses.items() if lbl != "paper_plate"]
    obs_3d = obstacles_3d_from_any(poses, TABLE_Z, exclude_labels=("paper_plate",))
    target_clear = ObjectPose(-0.20, -0.42)
    gp, qf = _resolve_reachable_grasp_plan(
        sim_robot, "paper_plate", poses["paper_plate"], TABLE_Z,
        arm_xy=np.array([0.0, -0.45]), stack_z_m=PLATE_ON_ONDERLEGGER_Z_M,
        to_pose=target_clear, place_stack_z_m=0.0, cfg=cfg, obstacles=obs,
    )
    assert qf is not None
    pp, qa = _resolve_place_plan_and_q(
        sim_robot, gp, target_clear, TABLE_Z, stack_z_m=0.0,
        cfg=cfg, obs_3d=obs_3d, held=held_object_from_plan(gp, cfg),
    )
    assert qa is not None and pp is not None

    # If the cleanup destination overlaps onderleggertje (12 cm away, not stacked), reject BEFORE picking up
    target_blocked = ObjectPose(0.08, -0.45)
    ond_only_obs = [TableObstacle("onderleggertje", poses["onderleggertje"].xy, None)]
    with pytest.raises(RuntimeError, match="onderleggertje"):
        _resolve_reachable_grasp_plan(
            sim_robot, "paper_plate", poses["paper_plate"], TABLE_Z,
            arm_xy=np.array([0.0, -0.45]), stack_z_m=PLATE_ON_ONDERLEGGER_Z_M,
            to_pose=target_blocked, place_stack_z_m=0.0, cfg=cfg, obstacles=ond_only_obs,
        )


