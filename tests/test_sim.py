"""Imports, scene loading, a headless grasp trial, and the batch evaluation harness."""

import importlib

import numpy as np
import pytest

MODULES = [
    "sim.scene", "sim.env", "sim.objects", "sim.evaluate", "sim.targets", "sim.decompose",
    "robot.base", "robot.sim_backend", "robot.real_backend", "robot.factory", "robot.kinematics", "robot.trajectory",
    "tasks.pick_place", "cad.fingertips", "cad.export", "cad.mount_config",
    "vision.camera", "vision.detect", "vision.calibration", "vision.grasp", "vision.aruco_markers",
    "experiments.logger", "experiments.compare",
]


@pytest.mark.parametrize("mod", MODULES)
def test_import(mod):
    importlib.import_module(mod)


def test_scene_loads_all_objects():
    from sim.env import SimEnv
    from sim.objects import PRESETS
    from sim.scene import SceneConfig

    objs = [(o, (0.5, -0.2 + 0.1 * i, None), 0.0) for i, o in enumerate(PRESETS.values())]
    env = SimEnv(SceneConfig(objects=objs))
    env.wait(0.5)
    for name, o in PRESETS.items():
        z = env.object_pose(f"obj_{name}")[0][2]
        assert abs(z - o.height / 2) < 0.005, f"{name} not resting on the table (z={z:.4f})"
    env.close()


@pytest.mark.parametrize("obj_name", ["cube", "flat", "irregular"])
def test_grasp_trial_headless(obj_name):
    from sim.evaluate import EvalConfig, run_object_trials
    from sim.objects import get_object
    from tasks.pick_place import GraspParams

    rows = run_object_trials(get_object(obj_name), EvalConfig(trials=1, seed=3), GraspParams())
    r = rows[0]
    assert r["success"], r
    assert r["lift_height_mm"] > 80
    assert r["place_err_mm"] < 30


def test_heavy_slippery_object_fails():
    """Physics sanity: 1.5 kg at mu=0.25 cannot be held with 10 N."""
    from sim.evaluate import EvalConfig, run_object_trials
    from sim.objects import get_object
    from tasks.pick_place import GraspParams

    obj = get_object("cube", mass=1.5, friction=(0.25, 0.01, 1e-4))
    rows = run_object_trials(obj, EvalConfig(trials=1), GraspParams(grasp_force=10))
    assert not rows[0]["success"]


def test_eval_logs_and_compare(tmp_path):
    from experiments.compare import heatmap, pivot
    from experiments.logger import load_trials
    from sim.evaluate import EvalConfig, run_eval, summary_table
    from sim.objects import get_object
    from tasks.pick_place import GraspParams

    log = tmp_path / "trials.csv"
    df = run_eval([get_object("cube"), get_object("sphere")], EvalConfig(trials=2), GraspParams(), log_path=log)
    assert len(df) == 4 and set(summary_table(df).index.get_level_values("object")) == {"cube", "sphere"}
    vals, counts = pivot(load_trials(log))
    assert np.all(counts.to_numpy() == 2)
    assert heatmap(vals, counts, tmp_path / "h.png").exists()
