"""Fairino FR3 object-approach & pick-place motion tests (runs in MuJoCo sim, no hardware needed)."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
from sim.fairino.model import fetch  # noqa: E402

try:
    fetch(verbose=False)
except RuntimeError:
    pytest.skip("Fairino model not downloaded (run scripts/fetch_assets.py)", allow_module_level=True)

from robot.base import SafetyError  # noqa: E402
from robot.fairino_arm import FairinoArm, FairinoSafetyLimits  # noqa: E402
from tasks.fairino_move import MoveParams, compute_grasp_pose, move_to_object, target_from_xyz  # noqa: E402
from vision.api import load_json, save_json  # noqa: E402


def test_compute_grasp_pose_conventions():
    cup = target_from_xyz(0.35, 0.10, 0.11, yaw_rad=None, table_z=0.0, label="coffee_cup")
    T_cup = compute_grasp_pose(cup)
    assert np.allclose(T_cup[:3, 2], [0, 0, -1], atol=1e-6)  # TCP +Z points down
    assert np.allclose(T_cup[:3, 3], [0.35, 0.10, 0.085], atol=1e-6)  # 25 mm below top rim

    napkin = target_from_xyz(0.35, -0.05, 0.003, yaw_rad=np.radians(30), table_z=0.0, label="paper_napkin")
    T_nap = compute_grasp_pose(napkin, MoveParams(table_clearance=0.005, tool_yaw_deg=90.0))
    assert np.allclose(T_nap[:3, 2], [0, 0, -1], atol=1e-6)
    assert T_nap[2, 3] == pytest.approx(0.005)  # clamped above table
    # 30 deg object yaw + Rx(pi) + Rz_tcp(90 deg) -> TCP X rotated -90 deg in object frame -> 30 - 90 = -60 deg
    assert np.allclose(T_nap[:2, 0], [np.cos(np.radians(-60)), np.sin(np.radians(-60))], atol=1e-6)

    # Venue table sits below robot base z=0 (e.g. -0.070 m in poses/touch2.json)
    neg_table = target_from_xyz(0.10, -0.45, -0.068, yaw_rad=0.0, table_z=-0.070, label="onderleggertje")
    T_neg = compute_grasp_pose(neg_table, MoveParams(table_clearance=0.005))
    assert T_neg[2, 3] == pytest.approx(-0.065)
    FairinoSafetyLimits().check_pos(T_neg[:3, 3])


def test_dry_run_and_safety_box():
    cup = target_from_xyz(0.35, 0.10, 0.11, table_z=0.0, label="coffee_cup")
    with FairinoArm(sim=True, dry_run=True, limits=FairinoSafetyLimits(z_min=0.01)) as arm:
        q0 = arm.get_joints_deg()
        res = move_to_object(arm, cup, place_xy=(0.25, -0.20))
        assert res.reached_phases == ["approach", "grasp_pose", "lift", "move", "place", "retreat"]
        assert np.allclose(arm.get_joints_deg(), q0)  # dry-run never moved the arm
        assert arm.status()["mode"] == 1  # stayed in manual mode

        below_table = target_from_xyz(0.35, 0.10, 0.002, table_z=0.0, label="paper_napkin")
        with pytest.raises(SafetyError):
            move_to_object(arm, below_table, MoveParams(table_clearance=0.001))

        out_of_box = target_from_xyz(0.95, 0.0, 0.10, table_z=0.0)
        with pytest.raises(SafetyError):
            move_to_object(arm, out_of_box)


def test_move_to_object_from_json_end_to_end(tmp_path):
    cup = target_from_xyz(0.35, 0.10, 0.11, yaw_rad=None, table_z=0.0, label="coffee_cup")
    napkin = target_from_xyz(0.32, -0.05, 0.02, yaw_rad=0.5, table_z=0.0, label="paper_napkin")
    json_path = save_json([cup, napkin], tmp_path / "objects.json")
    loaded = load_json(json_path)

    events = {}

    def on_before(arm, obj):
        events["before"] = obj.label

    def on_grasp(arm, obj):
        events["grasp_tcp"] = arm.get_tcp_pose()

    def on_place(arm, obj):
        events["place_tcp"] = arm.get_tcp_pose()

    with FairinoArm(sim=True, speed_pct=80, joint_speed=1.5, linear_speed=0.5) as arm:
        res = move_to_object(
            arm,
            loaded[0],
            on_before_approach=on_before,
            on_at_grasp=on_grasp,
            place_xy=(0.25, -0.20),
            on_at_place=on_place,
        )
        assert res.reached_phases == ["approach", "grasp_pose", "lift", "move", "place", "retreat"]
        assert events["before"] == "coffee_cup"
        assert np.linalg.norm(events["grasp_tcp"][:3, 3] - [0.35, 0.10, 0.085]) < 0.003
        assert np.allclose(events["grasp_tcp"][:3, 2], [0, 0, -1], atol=0.02)
        assert np.linalg.norm(events["place_tcp"][:2, 3] - [0.25, -0.20]) < 0.003

        # Also check go_only mode stops right at the grasp pose (with rounded JSON non-zero yaw)
        res_go = move_to_object(arm, loaded[1], go_only=True)
        assert res_go.reached_phases == ["approach", "grasp_pose"]
        tcp_now = arm.get_tcp_pose()
        assert np.linalg.norm(tcp_now[:3, 3] - res_go.T_grasp[:3, 3]) < 0.003

        sdk = arm.sdk

    assert sdk.robot_state_pkg.robot_mode == 1  # returned to manual mode on exit
