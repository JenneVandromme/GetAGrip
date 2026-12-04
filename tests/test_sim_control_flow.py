"""End-to-end tests for simulated object spawning, mocked vision, and Fairino control flow."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
from sim.fairino.model import fetch  # noqa: E402

try:
    fetch(verbose=False)
except RuntimeError:
    pytest.skip("Fairino model not downloaded (run scripts/fetch_assets.py)", allow_module_level=True)


def test_sim_objects_produce_exact_vision_api_outputs(tmp_path, monkeypatch):
    from sim.fairino.sim_objects import SCENE_ENV, spawn_demo_set, spawn_sim_object
    from vision.api import LABELS, ObjectLocator, load_json, match_object_at
    from vision.locate import draw

    scene_file = tmp_path / "sim_scene.json"
    monkeypatch.setenv(SCENE_ENV, str(scene_file))

    spawned = spawn_demo_set(scatter=False)
    assert len(spawned) == 4

    with ObjectLocator("sim") as locator:
        objs = locator.get_objects()
        vis = draw(locator.last_image, locator.last_detections)
        assert vis.shape == (720, 1280, 3)

    assert sorted(o.label for o in objs) == sorted(LABELS)
    for o in objs:
        assert o.T_base_object.shape == (4, 4)
        assert np.allclose(o.T_base_object[:3, 2], [0.0, 0.0, 1.0])
        assert np.isclose(o.T_base_object[2, 3], o.table_z + o.height)
        assert len(o.footprint) >= 4
        if o.label != "paper_napkin":
            assert o.yaw is None
            assert np.allclose(o.T_base_object[:3, 0], [1.0, 0.0, 0.0])
        else:
            assert o.yaw is not None
            assert np.allclose(o.T_base_object[:3, 0], [np.cos(o.yaw), np.sin(o.yaw), 0.0])
        assert match_object_at(objs, o.position[:2]) == o

    # Also verify auto-synced logs/objects.json round-trips cleanly via vision.api.load_json
    loaded = load_json(tmp_path / "objects.json")
    assert sorted(o.label for o in loaded) == sorted(LABELS)

    # Spawning paper_plate on top of onderleggertje stacks its top_z by onderleggertje's 2 mm thickness
    ond = next(o for o in objs if o.label == "onderleggertje")
    plate = spawn_sim_object("paper_plate", ond.position[0], ond.position[1])
    assert np.isclose(plate.T_base_obj[2, 3], ond.table_z + 0.002 + 0.020, atol=1e-5)


def test_entire_control_flow_notices_spawned_objects_and_moves_them_in_sim(tmp_path, monkeypatch):
    """Spawn objects in the Fairino simulator -> ObjectLocator('sim') -> watch_and_move_objects -> verify 3D poses moved."""
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from fairino_check import connect
    from fairino_finger_close import armed
    from robot.transforms import wrap_half_turn
    from sim.fairino.fake_gripper import FakeHalberdFingers
    from sim.fairino.sim_objects import SCENE_ENV, clear_sim_objects, spawn_sim_object
    from tasks.hard_code_per_object import ScrapeGraspConfig
    from tasks.table_demo import PLATE_ON_ONDERLEGGER_Z_M, TABLE_SETTING_TARGETS, watch_and_move_objects
    from vision.api import ObjectLocator

    scene_file = tmp_path / "sim_scene.json"
    monkeypatch.setenv(SCENE_ENV, str(scene_file))
    clear_sim_objects()

    # Fast sim speeds so real-time trajectory execution completes in a few seconds while running full IK + ServoCart
    cfg = ScrapeGraspConfig(
        joint_speed=3.0,
        linear_speed=0.8,
        finger_speed=400.0,
        arm_lag=0.085,
        finger_delay=0.01,
        period=0.008,
    )

    with connect("sim", sim=True) as robot, FakeHalberdFingers.connect() as gripper, ObjectLocator("sim", frames=1) as vision:
        sdk = robot.robot
        with armed(sdk, 100, gripper):
            # 1. Empty table -> 0 moves
            assert watch_and_move_objects(robot, gripper, vision.get_objects, max_cycles=1, poll_interval_s=0.01, cfg=cfg) == 0

            # 2. Dynamically spawn onderleggertje + paper_plate + tilted paper_napkin + coffee_cup away from targets
            spawn_sim_object("onderleggertje", -0.24, -0.36)
            spawn_sim_object("paper_plate", -0.22, -0.56)
            spawn_sim_object("paper_napkin", -0.08, -0.20, yaw=0.35)
            spawn_sim_object("coffee_cup", -0.08, -0.45)

            # Control flow notices all 4 objects via vision.get_objects() and physically moves them in the simulator!
            moved = watch_and_move_objects(
                robot, gripper, vision.get_objects, max_cycles=5, poll_interval_s=0.01, cfg=cfg
            )
            assert moved == 4
            assert (sdk.robot_state_pkg.main_code, sdk.robot_state_pkg.sub_code) == (0, 0)

            # Re-query mocked vision after the robot moved them: every object must now sit at TABLE_SETTING_TARGETS!
            after = {o.label: o for o in vision.get_objects()}
            assert set(after) == {"onderleggertje", "paper_plate", "paper_napkin", "coffee_cup"}
            for lbl, tgt in TABLE_SETTING_TARGETS.items():
                obj = after[lbl]
                err_xy = float(np.linalg.norm(obj.position[:2] - tgt.xy))
                assert err_xy < 0.015, f"{lbl} ended at {obj.position[:2]}, expected {tgt.xy} (err {err_xy*1000:.1f} mm)"
                if tgt.yaw is not None:
                    yaw_err_deg = float(np.degrees(abs(wrap_half_turn(obj.yaw - tgt.yaw))))
                    assert yaw_err_deg < 5.0, f"{lbl} yaw error {yaw_err_deg:.1f} deg"

            # Verify paper_plate is physically stacked on top of onderleggertje (+2 mm above table -> 22 mm total top height)
            assert np.isclose(
                after["paper_plate"].position[2] - after["onderleggertje"].position[2],
                0.020,
                atol=1e-3,
            )
            assert np.isclose(after["paper_plate"].height, 0.020 + PLATE_ON_ONDERLEGGER_Z_M, atol=1e-3)


def test_perception_node_and_bus_client_serve_sim_objects(tmp_path, monkeypatch):
    """Verify Layer 1 PerceptionNode(camera_spec='sim') serves vision/scan_objects over the IPC bus."""
    from ipc.bus import BusServer, connect_bus
    from sim.fairino.sim_objects import SCENE_ENV, spawn_demo_set
    from tasks.perception_client import BusPerceptionClient
    from vision.node import PerceptionNode

    monkeypatch.setenv(SCENE_ENV, str(tmp_path / "sim_scene.json"))
    spawn_demo_set()

    with BusServer(port=0) as srv:
        with connect_bus(srv.address, name="pnode", auto_start=False) as b_node, \
             connect_bus(srv.address, name="pclient", auto_start=False) as b_cli:
            with PerceptionNode(b_node, camera_spec="sim", enable_hands=False, show=False) as node:
                assert node.step_once() is True
                client = BusPerceptionClient(b_cli, frames=1)
                objs = client.get_objects()
                assert sorted(o.label for o in objs) == [
                    "coffee_cup", "onderleggertje", "paper_napkin", "paper_plate"
                ]


def test_ui_server_sim_objects_api_and_import_check(tmp_path, monkeypatch):
    from sim.fairino.sim_objects import SCENE_ENV
    import ui.server as srv

    monkeypatch.setenv(SCENE_ENV, str(tmp_path / "sim_scene.json"))
    assert srv.hot_restart_check() is None

    res, code = srv._handle_sim_objects_action({"action": "preset"})
    assert code == 200 and len(res["objects"]) == 4

    res2, code2 = srv._handle_sim_objects_action({"action": "spawn", "label": "cup", "x": 0.20, "y": -0.45})
    assert code2 == 200
    cup = res2["objects"]["coffee_cup"]
    assert np.allclose([cup["x"], cup["y"]], [0.20, -0.45], atol=1e-4)

    res3, code3 = srv._handle_sim_objects_action({"action": "clear"})
    assert code3 == 200 and res3["objects"] == {}
