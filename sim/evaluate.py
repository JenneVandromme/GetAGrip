"""Batch grasp evaluation in simulation (headless).

Runs N pick-and-place trials per object with randomised object poses and
logs one CSV row per trial. Metrics:

  success         lifted >= 80% of the lift height, still grasped after the
                  move, and placed within ``place_tol`` of the target
  lift_height_mm  how far the object actually rose during the lift
  slip_mm         object displacement relative to the TCP between grasp and end of move
  duration_s      simulated time of the whole trial
  grasp_force_n   measured normal force per finger during the lift
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.logger import ExperimentLogger
from robot.sim_backend import SimBackend
from sim.objects import ObjectSpec
from sim.scene import FingertipConfig, SceneConfig
from sim.targets import target_from_sim
from tasks.pick_place import GraspParams, pick_and_place


@dataclass
class EvalConfig:
    trials: int = 10
    seed: int = 0
    center: tuple[float, float] = (0.5, -0.1)
    pos_noise: float = 0.05  # +/- m uniform in x and y
    yaw_range: float = np.pi  # +/- rad
    place_xy: tuple[float, float] = (0.45, 0.25)
    place_tol: float = 0.03
    speed_factor: float = 0.5


def run_object_trials(
    obj: ObjectSpec,
    cfg: EvalConfig,
    params: GraspParams,
    fingertip: FingertipConfig | None = None,
    fingertip_name: str = "stock",
    logger: ExperimentLogger | None = None,
    viewer: bool = False,
) -> list[dict]:
    scene = SceneConfig(
        objects=[(obj, (*cfg.center, None), 0.0)],
        fingertip=fingertip,
        place_target=(*cfg.place_xy, params.table_z),
        table_z=params.table_z,
    )
    rng = np.random.default_rng(cfg.seed)
    body = f"obj_{obj.name}"
    rows = []
    with SimBackend(scene=scene, viewer=viewer, speed_factor=cfg.speed_factor) as robot:
        env = robot.env
        for trial in range(cfg.trials):
            env.reset()
            x = cfg.center[0] + rng.uniform(-cfg.pos_noise, cfg.pos_noise)
            y = cfg.center[1] + rng.uniform(-cfg.pos_noise, cfg.pos_noise)
            yaw = rng.uniform(-cfg.yaw_range, cfg.yaw_range)
            env.set_object_pose(body, [x, y, params.table_z + obj.height / 2 + 0.001], yaw)
            env.wait(0.3)
            z0 = env.object_pose(body)[0][2]
            t_start = env.data.time
            snaps: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

            def on_phase(name: str):
                snaps[name] = (env.object_pose(body)[0], env.data.site("tcp").xpos.copy(), env.finger_contact_force(body))

            res = pick_and_place(robot, target_from_sim(env, obj), cfg.place_xy, params, on_phase=on_phase)
            final = env.object_pose(body)[0]

            lift = (snaps["lift"][0][2] - z0) if "lift" in snaps else 0.0
            slip = np.nan
            if "grasp" in snaps and "move" in snaps:
                rel0 = snaps["grasp"][0] - snaps["grasp"][1]
                rel1 = snaps["move"][0] - snaps["move"][1]
                slip = float(np.linalg.norm(rel1 - rel0))
            placed = float(np.linalg.norm(final[:2] - np.array(cfg.place_xy))) < cfg.place_tol
            success = (not res.error) and lift > 0.8 * params.lift_height and res.still_grasped_after_move and placed
            row = dict(
                backend="sim",
                fingertip=fingertip_name,
                object=obj.name,
                trial=trial,
                success=bool(success),
                lift_height_mm=round(lift * 1000, 1),
                slip_mm=round(slip * 1000, 2) if np.isfinite(slip) else "",
                duration_s=round(env.data.time - t_start, 2),
                grasp_force_n=round(snaps.get("lift", (0, 0, 0.0))[2] / 2, 1),
                error=res.error,
                obj_x=round(x, 4), obj_y=round(y, 4), obj_yaw=round(yaw, 3),
                obj_mass=obj.mass, obj_friction=obj.friction[0],
                place_err_mm=round(float(np.linalg.norm(final[:2] - np.array(cfg.place_xy))) * 1000, 1),
                params={k: v for k, v in params.to_dict().items() if v is not None},
            )
            rows.append(row)
            if logger:
                logger.log(**row)
    return rows


def run_eval(
    objects: list[ObjectSpec],
    cfg: EvalConfig,
    params: GraspParams,
    fingertips: dict[str, FingertipConfig | None] | None = None,
    log_path: str | Path = "logs/sim_trials.csv",
    viewer: bool = False,
):
    """Run all objects x fingertips. Returns a pandas DataFrame of all rows."""
    import pandas as pd

    fingertips = fingertips or {"stock": None}
    logger = ExperimentLogger(log_path)
    rows = []
    for ft_name, ft in fingertips.items():
        for obj in objects:
            rows += run_object_trials(obj, cfg, params, ft, ft_name, logger, viewer)
    return pd.DataFrame(rows)


def summary_table(df):
    """Success rate and mean metrics per fingertip x object."""
    import pandas as pd

    df = df.copy()
    df["slip_mm"] = pd.to_numeric(df["slip_mm"], errors="coerce")
    g = df.groupby(["fingertip", "object"])
    out = g.agg(
        trials=("success", "size"),
        success_rate=("success", "mean"),
        lift_mm=("lift_height_mm", "mean"),
        slip_mm=("slip_mm", "mean"),
        time_s=("duration_s", "mean"),
    ).round(3)
    return out
