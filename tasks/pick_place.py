"""Backend-agnostic pick-and-place: approach -> pre-grasp -> grasp -> lift -> move -> place -> release.

Only uses the ``Robot`` interface, so it runs unchanged on sim and real.
Tune behaviour through ``GraspParams`` (all values in metres / N / m/s).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from robot.base import GRIPPER_MAX_WIDTH, Robot
from robot.kinematics import IKError
from robot.transforms import top_down_quat, wrap_half_turn


@dataclass
class PickTarget:
    """What to pick, in the robot base frame."""

    x: float
    y: float
    z_center: float  # z of the object's centre
    height: float  # object height (m)
    width: float  # object extent across the fingers (m)
    yaw: float = 0.0  # direction (rad) along which the fingers should close
    name: str = "object"


@dataclass
class GraspParams:
    approach_height: float = 0.10  # above the grasp point
    open_margin: float = 0.02  # open this much wider than the object (total)
    grasp_depth: float = 0.025  # grasp at most this far below the object top
    fingertip_below_tcp: float | None = None  # None -> robot.fingertip_below_tcp (sim: measured from the model)
    table_clearance: float = 0.002  # keep fingertip bottoms this far above the table
    table_z: float = 0.0
    # Thicker/thinner printed tips shift the width the gripper reports (it measures at the finger
    # carriage). width_offset = object width - reported width. Measure it once per fingertip by
    # grasping a gauge block of known width (sim: custom tips here read ~3 mm narrow).
    width_offset: float = 0.0
    grasp_speed: float = 0.05  # m/s
    grasp_force: float = 20.0  # N
    epsilon_inner: float = 0.01
    epsilon_outer: float = 0.01
    lift_height: float = 0.10
    place_release_height: float = 0.005  # release this far above the resting height
    speed_factor: float | None = None  # None -> robot default
    slow_factor: float = 0.5  # multiplier for the final descend / lift (fraction of speed_factor)
    settle_time: float = 0.2

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PickPlaceResult:
    grasp_reported: bool = False
    width_after_grasp: float = float("nan")
    still_grasped_after_move: bool = False
    duration: float = 0.0
    error: str = ""
    phase_times: dict = field(default_factory=dict)


def grasp_height(target: PickTarget, p: GraspParams, fingertip_below_tcp: float = 0.009) -> float:
    top = target.z_center + target.height / 2
    z = max(target.z_center, top - p.grasp_depth)
    below = p.fingertip_below_tcp if p.fingertip_below_tcp is not None else fingertip_below_tcp
    return max(z, p.table_z + below + p.table_clearance)


def choose_grasp_quat(robot: Robot, pos, yaw: float) -> np.ndarray:
    """Pick yaw or yaw+pi (gripper is symmetric): whichever needs the least wrist rotation."""
    q_now = robot.get_state().q
    best, best_cost = None, np.inf
    for cand in (wrap_half_turn(yaw), wrap_half_turn(yaw) + np.pi):
        quat = top_down_quat(cand)
        try:
            q = robot.kin.ik(pos, quat, q_seed=q_now, posture_q=q_now)
        except IKError:
            continue
        cost = abs(q[6] - robot.kin.home[6]) + 0.5 * np.abs(q - q_now).sum()
        if cost < best_cost and robot.kin.within_limits(q, margin=0.05):
            best, best_cost = quat, cost
    if best is None:
        raise IKError(f"No reachable top-down grasp at {np.round(pos, 3)}")
    return best


def pick_and_place(
    robot: Robot,
    target: PickTarget,
    place_xy: tuple[float, float] | None,
    params: GraspParams | None = None,
    on_phase: Callable[[str], None] | None = None,
) -> PickPlaceResult:
    """Run one pick (and optionally place). ``on_phase(name)`` is called after each phase."""
    p = params or GraspParams()
    res = PickPlaceResult()
    t0 = time.perf_counter()
    sf = p.speed_factor or robot.speed_factor
    slow = sf * p.slow_factor

    def phase(name: str):
        res.phase_times[name] = round(time.perf_counter() - t0, 3)
        if on_phase:
            on_phase(name)

    try:
        zg = grasp_height(target, p, robot.fingertip_below_tcp)
        grasp_pos = np.array([target.x, target.y, zg])
        above = grasp_pos + [0, 0, p.approach_height]
        quat = choose_grasp_quat(robot, grasp_pos, target.yaw)

        robot.gripper_move(min(GRIPPER_MAX_WIDTH, target.width + p.open_margin), speed=0.1)
        robot.move_to_pose(above, quat, speed_factor=sf)
        phase("approach")
        robot.move_to_pose(grasp_pos, quat, speed_factor=slow, linear=True)
        phase("pregrasp")
        res.grasp_reported = robot.gripper_grasp(
            target.width - p.width_offset, p.grasp_speed, p.grasp_force, p.epsilon_inner, p.epsilon_outer
        )
        res.width_after_grasp = robot.get_state().gripper_width
        phase("grasp")
        robot.move_to_pose(grasp_pos + [0, 0, p.lift_height], quat, speed_factor=slow, linear=True)
        robot.wait(p.settle_time)
        phase("lift")
        if place_xy is not None:
            place_above = np.array([place_xy[0], place_xy[1], zg + p.lift_height])
            robot.move_to_pose(place_above, quat, speed_factor=sf)
            robot.wait(p.settle_time)
            res.still_grasped_after_move = robot.get_state().gripper_is_grasped
            phase("move")
            place_pos = np.array([place_xy[0], place_xy[1], zg + p.place_release_height])
            robot.move_to_pose(place_pos, quat, speed_factor=slow, linear=True)
            phase("place")
            robot.gripper_move(min(GRIPPER_MAX_WIDTH, target.width + p.open_margin), speed=0.05)
            robot.wait(p.settle_time)
            phase("release")
            robot.move_to_pose(place_pos + [0, 0, p.approach_height], quat, speed_factor=sf, linear=True)
            phase("retreat")
        else:
            res.still_grasped_after_move = robot.get_state().gripper_is_grasped
    except Exception as e:  # report, don't crash a batch run
        res.error = f"{type(e).__name__}: {e}"
        if robot.name != "sim":
            raise
    res.duration = time.perf_counter() - t0
    return res
