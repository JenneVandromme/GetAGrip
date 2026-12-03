"""Motion Executor for Fairino FR3 + Halberd gripper: reachability checks, grasp, and place primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from tasks.hard_code_per_object import (
    CupGraspPlan,
    ScrapeGraspConfig,
    canonical_label,
    check_place_reachability,
    check_plan_reachability,
    execute_grasp,
    execute_place_object,
    plan_object_grasp,
    plan_place_object,
    print_place_plan,
    print_plan,
)


@dataclass(frozen=True)
class ObjectPose:
    """Center XY [m] on the table and optional long-axis orientation [rad] (for serviette)."""

    x: float
    y: float
    yaw: float | None = None  # radians; None for round objects

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)


def _check_reachability_if_supported(robot, plan, *, is_place: bool = False):
    """Run Fairino IK + soft-limit validation when ``robot`` exposes ``inverse_kinematics`` and Fairino limits."""
    sdk = getattr(robot, "robot", None)
    if not (hasattr(robot, "inverse_kinematics") and hasattr(sdk, "GetJointSoftLimitDeg")):
        return None
    fn = check_place_reachability if is_place else check_plan_reachability
    q_first, issues = fn(robot, plan)
    if issues:
        raise RuntimeError("Plan failed IK/joint-limit check: " + "; ".join(issues))
    return q_first


def grab_object(
    robot,
    gripper,
    label: str,
    from_pose: ObjectPose,
    table_z: float,
    *,
    stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    dry_run: bool = False,
):
    """Grab one object from ``from_pose`` and lift it up (flat scrape or horizontal cup grasp)."""
    canon = canonical_label(label)
    if canon == "lid":
        print(f"  [Placeholder] Grabbing '{canon}' is not implemented yet — skipping.")
        return None

    arm_xy = None if dry_run else np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
    grasp_plan = plan_object_grasp(
        canon,
        from_pose.xy,
        table_z,
        yaw=from_pose.yaw,
        arm_xy=arm_xy,
        stack_z_m=stack_z_m,
        cfg=cfg,
    )
    if dry_run:
        print(f"  [Dry-run] Grab {canon} from ({from_pose.x:+.3f}, {from_pose.y:+.3f}):")
        print_plan(grasp_plan, cfg)
        return grasp_plan

    q_first = _check_reachability_if_supported(robot, grasp_plan, is_place=False)
    execute_grasp(robot, grasp_plan, gripper=gripper, cfg=cfg, close_fn=close_fn, q_first=q_first)
    return grasp_plan


def drop_held_object(
    robot,
    gripper,
    grasp_plan,
    to_pose: ObjectPose,
    table_z: float,
    *,
    stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    dry_run: bool = False,
):
    """Bring the currently held object to ``to_pose`` (+ target yaw for serviette) and release it."""
    if grasp_plan is None:
        return None

    held_dir = grasp_plan.approach_dir if isinstance(grasp_plan, CupGraspPlan) else grasp_plan.closing_dir
    place_plan = plan_place_object(
        grasp_plan.label,
        to_pose.xy,
        table_z,
        target_yaw=to_pose.yaw,
        current_closing_dir=held_dir,
        stack_z_m=stack_z_m,
        cfg=cfg,
    )
    if dry_run:
        print(f"  [Dry-run] Drop {grasp_plan.label} at ({to_pose.x:+.3f}, {to_pose.y:+.3f}):")
        print_place_plan(place_plan)
        return place_plan

    q_above = _check_reachability_if_supported(robot, place_plan, is_place=True)
    execute_place_object(robot, place_plan, gripper=gripper, cfg=cfg, q_above=q_above)
    return place_plan


def move_object(
    robot,
    gripper,
    label: str,
    from_pose: ObjectPose,
    to_pose: ObjectPose,
    table_z: float,
    *,
    pick_stack_z_m: float = 0.0,
    place_stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    dry_run: bool = False,
    grab_fn: Callable = grab_object,
    drop_fn: Callable = drop_held_object,
) -> bool:
    """Grab ``label`` at ``from_pose`` and drop it at ``to_pose``. Returns True if moved, False if skipped."""
    grasp_plan = grab_fn(
        robot, gripper, label, from_pose, table_z,
        stack_z_m=pick_stack_z_m, cfg=cfg, close_fn=close_fn, dry_run=dry_run,
    )
    if grasp_plan is None:
        return False
    drop_fn(
        robot, gripper, grasp_plan, to_pose, table_z,
        stack_z_m=place_stack_z_m, cfg=cfg, dry_run=dry_run,
    )
    return True
