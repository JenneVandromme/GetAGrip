"""Tests for simulated lid grasp/stacking on coffee_cup and the 5-Act BaristaShowreel choreography."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from sim.fairino.fake_gripper import FakeHalberdFingers
from sim.fairino.sim_objects import (
    SIM_OBJECT_SPECS,
    SimGraspTracker,
    default_table_z,
    get_sim_seen_objects,
    load_sim_objects,
    set_sim_fingers,
    spawn_barista_set,
)
from tasks.choreography import BARISTA_CUP_TARGET, DEFAULT_LID_XY, BaristaShowreel
from tasks.hard_code_per_object import ScrapeGraspConfig, tcp_pose_from_closing_dir


def test_sim_lid_kinematic_grasp_and_stack_on_cup(tmp_path):
    scene = tmp_path / "scene.json"
    tz = default_table_z()
    objs = spawn_barista_set(path=scene, lid_xy=(0.05, -0.32), cup_xy=(0.14, -0.44))
    labels = {o.label for o in objs}
    assert {"onderleggertje", "paper_plate", "paper_napkin", "coffee_cup", "lid"} <= labels

    tracker = SimGraspTracker(path=scene)
    # Position TCP top-down centered on lid, close to 52 % (LID_CLOSE_PCT) -> attaches!
    T_lid = tcp_pose_from_closing_dir(np.array([0.05, -0.32]), np.array([1.0, 0.0]), tz + 0.006)
    set_sim_fingers(52.0, 52.0)
    objs_held = tracker.step(T_lid)
    lid = next(o for o in objs_held if o.label == "lid")
    assert lid.held is True

    # Carry over coffee_cup at (0.14, -0.44) and open fingers -> lid snaps cleanly onto cup rim!
    T_over_cup = tcp_pose_from_closing_dir(np.array([0.14, -0.44]), np.array([1.0, 0.0]), tz + 0.13)
    tracker.step(T_over_cup)
    set_sim_fingers(0.0, 0.0)
    objs_done = tracker.step(T_over_cup)
    lid_done = next(o for o in objs_done if o.label == "lid")
    assert lid_done.held is False
    expected_top_z = tz + SIM_OBJECT_SPECS["coffee_cup"].height + SIM_OBJECT_SPECS["lid"].height
    assert np.isclose(lid_done.T_base_obj[2, 3], expected_top_z, atol=1e-3)
    assert np.hypot(lid_done.T_base_obj[0, 3] - 0.14, lid_done.T_base_obj[1, 3] + 0.44) < 0.02


def test_barista_showreel_dry_run_all_acts(tmp_path):
    scene = tmp_path / "scene.json"
    spawn_barista_set(path=scene)
    show = BaristaShowreel(
        None,
        None,
        lambda: get_sim_seen_objects(path=scene),
        dry_run=True,
    )
    report = show.run(acts=("greet", "set_table", "cap_cup", "cleanup"))
    assert [a.status for a in report.acts] == ["OK", "OK", "OK", "OK"]
    assert "BARISTA SHOWREEL SCOREBOARD" in report.summary_text()


def test_barista_showreel_cap_cup_executes_in_mujoco_sim(tmp_path, monkeypatch):
    scene = tmp_path / "scene.json"
    monkeypatch.setenv("GETAGRIP_SIM_SCENE", str(scene))
    spawn_barista_set(path=scene, lid_xy=DEFAULT_LID_XY, cup_xy=(BARISTA_CUP_TARGET.x, BARISTA_CUP_TARGET.y))

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fairino_check import connect
    from fairino_finger_close import armed

    cfg = ScrapeGraspConfig(joint_speed=2.5, linear_speed=0.4, finger_speed=250.0, arm_lag=0.085)
    with connect("sim", sim=True, viewer=False) as robot, FakeHalberdFingers.connect() as gripper:
        with armed(robot.robot, 100, gripper):
            show = BaristaShowreel(
                robot,
                gripper,
                lambda: get_sim_seen_objects(path=scene),
                lid_xy=DEFAULT_LID_XY,
                cup_xy_override=(BARISTA_CUP_TARGET.x, BARISTA_CUP_TARGET.y),
                cfg=cfg,
                dry_run=False,
            )
            report = show.run(acts=("greet", "cap_cup"))
        assert all(a.status == "OK" for a in report.acts), report.summary_text()
        final_objs = load_sim_objects(scene)
        lid = next(o for o in final_objs if o.label == "lid")
        # Lid physically moved from (0.05, -0.32) onto the coffee cup at (0.14, -0.44)!
        assert np.hypot(lid.T_base_obj[0, 3] - BARISTA_CUP_TARGET.x, lid.T_base_obj[1, 3] - BARISTA_CUP_TARGET.y) < 0.03
        assert lid.T_base_obj[2, 3] > default_table_z() + 0.10
