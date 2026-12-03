"""Motion Executor for Fairino FR3 + Halberd gripper: reachability checks, grasp, place, and 3D UI tracking."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from tasks.hard_code_per_object import (
    BORD_DIAMETER_M,
    CUP_DIAMETER_BOTTOM_M,
    CUP_DIAMETER_TOP_M,
    ONDERLEGGER_DIAMETER_M,
    SERVIETTE_LENGTH_M,
    SERVIETTE_WIDTH_M,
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

# Extra Z offset [m] when picking/placing the paper_plate while it sits on top of the onderleggertje.
PLATE_ON_ONDERLEGGER_Z_M = 0.002

# 3D mesh specs for the G.R.I.P. Control UI digital twin (exact dimensions from hard_code_per_object.py)
OBJECT_MESH_SPECS: dict[str, dict] = {
    "onderleggertje": {
        "shape": "disc",
        "dims": {"diameter": ONDERLEGGER_DIAMETER_M, "height": 0.002},
        "color": 0xeef7ff,
    },
    "paper_plate": {
        "shape": "disc",
        "dims": {"diameter": BORD_DIAMETER_M, "height": 0.006},
        "color": 0xe2b679,
    },
    "paper_napkin": {
        "shape": "box",
        "dims": {"length": SERVIETTE_LENGTH_M, "width": SERVIETTE_WIDTH_M, "height": 0.003},
        "color": 0xfff2b2,
    },
    "coffee_cup": {
        "shape": "cylinder",
        "dims": {"top_diameter": CUP_DIAMETER_TOP_M, "bottom_diameter": CUP_DIAMETER_BOTTOM_M, "height": 0.110},
        "color": 0xff9f5a,
    },
}


@dataclass(frozen=True)
class ObjectPose:
    """Center XY [m] on the table and optional long-axis orientation [rad] (for serviette)."""

    x: float
    y: float
    yaw: float | None = None  # radians; None for round objects

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)


def _is_plate_on_onderlegger(current_poses: dict[str, ObjectPose], tol_m: float = 0.04) -> bool:
    """True when paper_plate is currently sitting on top of onderleggertje."""
    if "paper_plate" not in current_poses or "onderleggertje" not in current_poses:
        return False
    dist = float(np.linalg.norm(current_poses["paper_plate"].xy - current_poses["onderleggertje"].xy))
    return dist <= tol_m


def _pose_to_matrix(pose: ObjectPose, z_bottom: float) -> np.ndarray:
    yaw = 0.0 if pose.yaw is None else float(pose.yaw)
    T = np.eye(4, dtype=float)
    T[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = [pose.x, pose.y, float(z_bottom)]
    return T


def _matrix_to_pos_quat(T: np.ndarray) -> tuple[list[float], list[float]]:
    qx, qy, qz, qw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [round(float(v), 5) for v in T[:3, 3]], [round(float(v), 5) for v in (qw, qx, qy, qz)]


class SceneObjectTracker:
    """Streams table object 3D poses to the G.R.I.P. UI (no-op outside the UI) and moves held objects with TCP."""

    def __init__(self, robot, table_z: float) -> None:
        self._robot = robot
        self._table_z = float(table_z)
        self._lock = threading.Lock()
        self._poses: dict[str, np.ndarray] = {}  # label -> 4x4 T_base_obj (origin = bottom center)
        self._held: tuple[str, np.ndarray] | None = None  # (label, T_tcp_obj)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def set_resting(self, label: str, pose: ObjectPose, stack_z_m: float = 0.0) -> None:
        canon = canonical_label(label)
        with self._lock:
            if self._held is not None and self._held[0] == canon:
                self._held = None
            self._poses[canon] = _pose_to_matrix(pose, self._table_z + stack_z_m)
        self.publish()

    def set_all_resting(self, poses: dict[str, ObjectPose]) -> None:
        with self._lock:
            self._held = None
            for lbl, pose in poses.items():
                canon = canonical_label(lbl)
                sz = PLATE_ON_ONDERLEGGER_Z_M if (canon == "paper_plate" and _is_plate_on_onderlegger(poses)) else 0.0
                self._poses[canon] = _pose_to_matrix(pose, self._table_z + sz)
        self.publish()

    def attach(self, label: str, pose: ObjectPose, stack_z_m: float = 0.0) -> None:
        """Attach ``label`` rigidly to the current robot TCP so it rides with the gripper in the 3D UI."""
        if self._robot is None:
            return
        canon = canonical_label(label)
        T_tcp = np.asarray(self._robot.get_tcp_pose(), dtype=float)
        T_obj = _pose_to_matrix(pose, self._table_z + stack_z_m)
        T_tcp_obj = np.linalg.inv(T_tcp) @ T_obj
        with self._lock:
            self._poses[canon] = T_obj
            self._held = (canon, T_tcp_obj)
        self._ensure_thread()
        self.publish()

    def detach(self, label: str, to_pose: ObjectPose, stack_z_m: float = 0.0) -> None:
        """Release ``label`` onto the table at ``to_pose``."""
        self.set_resting(label, to_pose, stack_z_m=stack_z_m)

    def _ensure_thread(self) -> None:
        if self._thread is not None or self._robot is None:
            return

        def _loop() -> None:
            while not self._stop.wait(1.0 / 30.0):
                with self._lock:
                    held = self._held
                if held is None:
                    continue
                lbl, T_tcp_obj = held
                try:
                    T_tcp = np.asarray(self._robot.get_tcp_pose(), dtype=float)
                except Exception:
                    continue
                with self._lock:
                    if self._held is not None and self._held[0] == lbl:
                        self._poses[lbl] = T_tcp @ T_tcp_obj
                self.publish()

        self._thread = threading.Thread(target=_loop, daemon=True, name="ui-objects")
        self._thread.start()

    def publish(self) -> None:
        from ui.telemetry import send

        with self._lock:
            payload = {}
            for lbl, T in self._poses.items():
                spec = OBJECT_MESH_SPECS.get(lbl)
                if spec is None:
                    continue
                pos, quat = _matrix_to_pos_quat(T)
                payload[lbl] = {**spec, "pos": pos, "quat": quat}
        send({"objects": payload})

    def close(self) -> None:
        self._stop.set()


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
    scene_tracker: SceneObjectTracker | None = None,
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
    on_grasped = (lambda: scene_tracker.attach(canon, from_pose, stack_z_m=stack_z_m)) if scene_tracker is not None else None
    execute_grasp(robot, grasp_plan, gripper=gripper, cfg=cfg, close_fn=close_fn, q_first=q_first, on_grasped=on_grasped)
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
    scene_tracker: SceneObjectTracker | None = None,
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
    on_released = (lambda: scene_tracker.detach(grasp_plan.label, to_pose, stack_z_m=stack_z_m)) if scene_tracker is not None else None
    execute_place_object(robot, place_plan, gripper=gripper, cfg=cfg, q_above=q_above, on_released=on_released)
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
    scene_tracker: SceneObjectTracker | None = None,
    grab_fn: Callable = grab_object,
    drop_fn: Callable = drop_held_object,
) -> bool:
    """Grab ``label`` at ``from_pose`` and drop it at ``to_pose``. Returns True if moved, False if skipped."""
    grasp_plan = grab_fn(
        robot, gripper, label, from_pose, table_z,
        stack_z_m=pick_stack_z_m, cfg=cfg, close_fn=close_fn, dry_run=dry_run,
        scene_tracker=scene_tracker,
    )
    if grasp_plan is None:
        return False
    drop_fn(
        robot, gripper, grasp_plan, to_pose, table_z,
        stack_z_m=place_stack_z_m, cfg=cfg, dry_run=dry_run,
        scene_tracker=scene_tracker,
    )
    return True
