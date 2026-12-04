"""Motion Executor for Fairino FR3 + Halberd gripper: reachability checks, grasp, place, and 3D UI tracking."""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from tasks.collision_planner import (
    TableObstacle,
    obstacles_from_poses,
    rank_cup_approach_dirs,
    rank_scrape_outward_dirs,
)
from tasks.hard_code_per_object import (
    BORD_DIAMETER_M,
    CUP_DIAMETER_BOTTOM_M,
    CUP_DIAMETER_TOP_M,
    CUP_HEIGHT_M,
    LID_DIAMETER_M,
    ONDERLEGGER_DIAMETER_M,
    ROUND_SCRAPE_DIAMETERS_M,
    SERVIETTE_LENGTH_M,
    SERVIETTE_WIDTH_M,
    CupGraspPlan,
    PlacePlan,
    ScrapeGraspConfig,
    canonical_label,
    check_place_reachability,
    check_plan_reachability,
    cup_approach_candidates,
    execute_grasp,
    execute_lid_on_cup,
    execute_place_object,
    plan_cup_grasp,
    cup_approach_dirs,
    plan_lid_on_cup,
    plan_object_grasp,
    plan_place_object,
    print_place_plan,
    print_plan,
    round_scrape_outward_candidates,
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
        "dims": {"top_diameter": CUP_DIAMETER_TOP_M, "bottom_diameter": CUP_DIAMETER_BOTTOM_M, "height": CUP_HEIGHT_M},
        "color": 0xff9f5a,
    },
    "lid": {
        "shape": "disc",
        "dims": {"diameter": LID_DIAMETER_M, "height": 0.010},
        "color": 0xf4f7fb,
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


def _is_lid_on_cup(current_poses: dict[str, ObjectPose], tol_m: float = 0.04) -> bool:
    """True when lid is currently sitting on top of coffee_cup."""
    if "lid" not in current_poses or "coffee_cup" not in current_poses:
        return False
    dist = float(np.linalg.norm(current_poses["lid"].xy - current_poses["coffee_cup"].xy))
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
        self._held: list[tuple[str, np.ndarray]] = []  # [(label, T_tcp_obj), ...]
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def set_resting(self, label: str, pose: ObjectPose, stack_z_m: float = 0.0) -> None:
        canon = canonical_label(label)
        with self._lock:
            self._held = [(lbl, T) for lbl, T in self._held if lbl != canon]
            self._poses[canon] = _pose_to_matrix(pose, self._table_z + stack_z_m)
        self.publish()

    def set_all_resting(self, poses: dict[str, ObjectPose]) -> None:
        with self._lock:
            self._held = []
            for lbl, pose in poses.items():
                canon = canonical_label(lbl)
                if canon == "paper_plate" and _is_plate_on_onderlegger(poses):
                    sz = PLATE_ON_ONDERLEGGER_Z_M
                elif canon == "lid" and _is_lid_on_cup(poses):
                    sz = CUP_HEIGHT_M
                else:
                    sz = 0.0
                self._poses[canon] = _pose_to_matrix(pose, self._table_z + sz)
        self.publish()

    def attach(self, label: str, pose: ObjectPose, stack_z_m: float = 0.0) -> None:
        """Attach ``label`` rigidly to the current robot TCP so it rides with the gripper in the 3D UI."""
        if self._robot is None:
            return
        canon = canonical_label(label)
        T_tcp = np.asarray(self._robot.get_tcp_pose(), dtype=float)
        T_tcp_inv = np.linalg.inv(T_tcp)
        T_obj = _pose_to_matrix(pose, self._table_z + stack_z_m)
        with self._lock:
            self._poses[canon] = T_obj
            held: list[tuple[str, np.ndarray]] = [(canon, T_tcp_inv @ T_obj)]
            if canon == "coffee_cup" and "lid" in self._poses:
                T_lid = self._poses["lid"]
                if (
                    float(np.linalg.norm(T_lid[:2, 3] - T_obj[:2, 3])) <= 0.04
                    and float(T_lid[2, 3]) >= self._table_z + CUP_HEIGHT_M - 0.02
                ):
                    held.append(("lid", T_tcp_inv @ T_lid))
            self._held = held
        self._ensure_thread()
        self.publish()

    def detach(self, label: str, to_pose: ObjectPose, stack_z_m: float = 0.0) -> None:
        """Release ``label`` (and any companion lid riding on ``coffee_cup``) onto the table at ``to_pose``."""
        canon = canonical_label(label)
        with self._lock:
            lid_riding = canon == "coffee_cup" and any(lbl == "lid" for lbl, _ in self._held)
            self._held = []
            self._poses[canon] = _pose_to_matrix(to_pose, self._table_z + stack_z_m)
            if lid_riding:
                self._poses["lid"] = _pose_to_matrix(ObjectPose(to_pose.x, to_pose.y), self._table_z + CUP_HEIGHT_M)
        self.publish()

    def _ensure_thread(self) -> None:
        if self._thread is not None or self._robot is None:
            return

        def _loop() -> None:
            while not self._stop.wait(1.0 / 30.0):
                with self._lock:
                    held = list(self._held)
                if not held:
                    continue
                try:
                    T_tcp = np.asarray(self._robot.get_tcp_pose(), dtype=float)
                except Exception:
                    continue
                with self._lock:
                    if not self._held:
                        continue
                    held_labels = {lbl for lbl, _ in self._held}
                    for lbl, T_tcp_obj in held:
                        if lbl in held_labels:
                            self._poses[lbl] = T_tcp @ T_tcp_obj
                self.publish()

        self._thread = threading.Thread(target=_loop, daemon=True, name="ui-objects")
        self._thread.start()

    def publish(self) -> None:
        from ui.telemetry import send

        sdk = getattr(self._robot, "robot", None)
        if hasattr(sdk, "sim_objects") and sdk.sim_objects:
            return  # FakeFairinoRPC's SimGraspTracker already streams 30 Hz kinematic object poses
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


def _supports_reachability(robot) -> bool:
    sdk = getattr(robot, "robot", None)
    return bool(hasattr(robot, "inverse_kinematics") and hasattr(sdk, "GetJointSoftLimitDeg"))


def _check_reachability_if_supported(robot, plan, *, is_place: bool = False):
    """Run Fairino IK + soft-limit validation when ``robot`` exposes ``inverse_kinematics`` and Fairino limits."""
    if not _supports_reachability(robot):
        return None
    fn = check_place_reachability if is_place else check_plan_reachability
    q_first, issues = fn(robot, plan)
    if issues:
        raise RuntimeError("Plan failed IK/joint-limit check: " + "; ".join(issues))
    return q_first


def _resolve_reachable_grasp_plan(
    robot,
    canon: str,
    from_pose: ObjectPose,
    table_z: float,
    *,
    arm_xy: np.ndarray | None,
    stack_z_m: float,
    to_pose: ObjectPose | None,
    place_stack_z_m: float,
    cfg: ScrapeGraspConfig,
    obstacles: list[TableObstacle] | None = None,
):
    """Plan grasp (+ optional paired place check), ranking obstacle-free approach angles and falling back on IK limits."""
    obs = list(obstacles or [])

    if canon == "coffee_cup":
        c_xy = from_pose.xy
        r_norm = float(np.linalg.norm(c_xy))
        r_dir = c_xy / r_norm if r_norm > 1e-6 else np.array([0.0, -1.0])
        perp = np.array([-r_dir[1], r_dir[0]])
        # Camera depth axis FIRST: 1) -ray (from behind cup toward camera), 2) +ray (camera side, same depth axis).
        # Remote main's radial (+-15..60 deg) and cardinal directions remain as last-resort IK fallbacks.
        cam_dirs = cup_approach_candidates(c_xy, camera_xy=cfg.camera_xy)
        raw_dirs = list(cam_dirs) + [
            *cup_approach_dirs(c_xy),  # radial, then +-15..60 deg off radial
            np.array([0.0, -1.0]),
            perp,
            -perp,
            np.array([1.0, 0.0]),
            np.array([-1.0, 0.0]),
            np.array([0.7071, -0.7071]),
            np.array([-0.7071, -0.7071]),
            -r_dir,
        ]
        ranked_dirs = rank_cup_approach_dirs(c_xy, raw_dirs, obs, cfg) if obs else raw_dirs
        candidates = [plan_cup_grasp(c_xy, table_z, approach_dir=d, cfg=cfg) for d in ranked_dirs]
    else:
        c_xy = from_pose.xy
        if obs:
            ranked_out = rank_scrape_outward_dirs(canon, c_xy, from_pose.yaw, arm_xy, obs, cfg)
            candidates = [
                plan_object_grasp(
                    canon, c_xy, table_z, yaw=from_pose.yaw, arm_xy=arm_xy, stack_z_m=stack_z_m, cfg=cfg, outward_dir=u
                )
                for u in ranked_out
            ]
        elif canon in ROUND_SCRAPE_DIAMETERS_M and cfg.camera_xy is not None:
            # Round flat objects: grab side perpendicular to camera ray (base-facing side first, then opposite side),
            # with cardinal fallbacks only if both perpendicular sides fail IK.
            out_dirs = round_scrape_outward_candidates(c_xy, arm_xy=arm_xy, camera_xy=cfg.camera_xy) + [
                np.array([dx, dy], dtype=float) for dx, dy in ((0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0))
            ]
            candidates = [
                plan_object_grasp(
                    canon, c_xy, table_z, yaw=from_pose.yaw, arm_xy=arm_xy, stack_z_m=stack_z_m, cfg=cfg, outward_dir=u
                )
                for u in out_dirs
            ]
        else:
            alt_arms = ([arm_xy] if arm_xy is not None else [None]) + (
                [2.0 * c_xy - arm_xy] if arm_xy is not None else []
            ) + [c_xy + np.array([dx, dy]) for dx, dy in ((0.0, 0.3), (0.0, -0.3), (0.3, 0.0), (-0.3, 0.0))]
            candidates = [
                plan_object_grasp(
                    canon, c_xy, table_z, yaw=from_pose.yaw, arm_xy=axy, stack_z_m=stack_z_m, cfg=cfg
                )
                for axy in alt_arms
            ]

    if not candidates:
        candidates = [
            plan_object_grasp(canon, from_pose.xy, table_z, yaw=from_pose.yaw, arm_xy=arm_xy, stack_z_m=stack_z_m, cfg=cfg)
        ]

    if not _supports_reachability(robot):
        return candidates[0], None

    def _valid(gp) -> tuple[np.ndarray | None, list[str]]:
        qf, iss = check_plan_reachability(robot, gp)
        if iss or to_pose is None:
            return qf, iss
        hdir = gp.approach_dir if isinstance(gp, CupGraspPlan) else gp.closing_dir
        pp = plan_place_object(
            canon, to_pose.xy, table_z, target_yaw=to_pose.yaw, current_closing_dir=hdir,
            stack_z_m=place_stack_z_m, cfg=cfg,
        )
        q_place_seed = qf
        if isinstance(gp, CupGraspPlan) and qf is not None:
            q_gr = robot.inverse_kinematics(gp.T_grasp, qf)
            q_li = robot.inverse_kinematics(gp.T_lift, q_gr) if q_gr is not None else None
            if q_li is not None:
                q_place_seed = q_li
        _, p_iss = check_place_reachability(robot, pp, q_seed=q_place_seed)
        if p_iss:
            return qf, iss + p_iss
        if isinstance(gp, CupGraspPlan):
            q_seed = q_place_seed if q_place_seed is not None else robot.get_joint_configuration()
            for alpha in (0.25, 0.5, 0.75):
                T_mid = gp.T_lift.copy()
                T_mid[:3, 3] = (1.0 - alpha) * gp.T_lift[:3, 3] + alpha * pp.T_above[:3, 3]
                q_mid = robot.inverse_kinematics(T_mid, q_seed)
                if q_mid is None:
                    return qf, [f"cup_transit({alpha:.2f}): no IK solution"]
                q_seed = q_mid
        return qf, []

    first_issues: list[str] = []
    for i, cand in enumerate(candidates):
        qf, iss = _valid(cand)
        if not iss:
            return cand, qf
        if i == 0:
            first_issues = iss

    raise RuntimeError("Plan failed IK/joint-limit check: " + "; ".join(first_issues))


def grab_object(
    robot,
    gripper,
    label: str,
    from_pose: ObjectPose,
    table_z: float,
    *,
    stack_z_m: float = 0.0,
    to_pose: ObjectPose | None = None,
    place_stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    dry_run: bool = False,
    scene_tracker: SceneObjectTracker | None = None,
    obstacles: dict[str, ObjectPose] | list[TableObstacle] | None = None,
):
    """Grab one object from ``from_pose`` and lift it up (flat scrape or horizontal cup grasp)."""
    canon = canonical_label(label)
    if canon == "lid":
        print(f"  [Placeholder] Grabbing '{canon}' is not implemented yet — skipping.")
        return None

    obs_list = (
        obstacles_from_poses(obstacles, exclude_label=canon)
        if isinstance(obstacles, dict)
        else list(obstacles or [])
    )

    arm_xy = None if dry_run else np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
    if dry_run:
        grasp_plan, _ = _resolve_reachable_grasp_plan(
            None,
            canon,
            from_pose,
            table_z,
            arm_xy=arm_xy,
            stack_z_m=stack_z_m,
            to_pose=to_pose,
            place_stack_z_m=place_stack_z_m,
            cfg=cfg,
            obstacles=obs_list,
        )
        print(f"  [Dry-run] Grab {canon} from ({from_pose.x:+.3f}, {from_pose.y:+.3f}):")
        print_plan(grasp_plan, cfg)
        return grasp_plan

    grasp_plan, q_first = _resolve_reachable_grasp_plan(
        robot,
        canon,
        from_pose,
        table_z,
        arm_xy=arm_xy,
        stack_z_m=stack_z_m,
        to_pose=to_pose,
        place_stack_z_m=place_stack_z_m,
        cfg=cfg,
        obstacles=obs_list,
    )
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

    q_above = None
    if _supports_reachability(robot):
        try:
            q_above = _check_reachability_if_supported(robot, place_plan, is_place=True)
        except RuntimeError:
            if not (isinstance(place_plan, PlacePlan) and cfg.place_sweep_ratio > 0.0):
                raise
            # Near workspace edge the full anti-fold lead may exceed FR3 reach: gracefully shorten sweep.
            q_above = None
            last_exc: RuntimeError | None = None
            for ratio in (0.5 * cfg.place_sweep_ratio, 0.0):
                alt = plan_place_object(
                    grasp_plan.label,
                    to_pose.xy,
                    table_z,
                    target_yaw=to_pose.yaw,
                    current_closing_dir=held_dir,
                    stack_z_m=stack_z_m,
                    cfg=replace(cfg, place_sweep_ratio=ratio),
                )
                try:
                    q_above = _check_reachability_if_supported(robot, alt, is_place=True)
                    place_plan = alt
                    last_exc = None
                    break
                except RuntimeError as exc:
                    last_exc = exc
            if last_exc is not None:
                raise last_exc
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
    obstacles: dict[str, ObjectPose] | list[TableObstacle] | None = None,
    grab_fn: Callable = grab_object,
    drop_fn: Callable = drop_held_object,
) -> bool:
    """Grab ``label`` at ``from_pose`` and drop it at ``to_pose``. Returns True if moved, False if skipped."""
    grab_kw: dict = {
        "stack_z_m": pick_stack_z_m,
        "to_pose": to_pose,
        "place_stack_z_m": place_stack_z_m,
        "cfg": cfg,
        "close_fn": close_fn,
        "dry_run": dry_run,
        "scene_tracker": scene_tracker,
    }
    if obstacles is not None:
        grab_kw["obstacles"] = obstacles
    grasp_plan = grab_fn(robot, gripper, label, from_pose, table_z, **grab_kw)
    if grasp_plan is None:
        return False
    drop_fn(
        robot, gripper, grasp_plan, to_pose, table_z,
        stack_z_m=place_stack_z_m, cfg=cfg, dry_run=dry_run,
        scene_tracker=scene_tracker,
    )
    return True


def put_lid_on_cup(
    robot,
    gripper,
    lid_pose: ObjectPose,
    cup_pose: ObjectPose,
    table_z: float,
    *,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    dry_run: bool = False,
    scene_tracker: SceneObjectTracker | None = None,
):
    """Grab the lid, carry it over ``cup_pose``, release onto the rim, close fingers, and tap it down."""
    arm_xy = None if dry_run else np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
    lid_plan = plan_lid_on_cup(lid_pose.xy, cup_pose.xy, table_z, arm_xy=arm_xy, cfg=cfg)
    if dry_run:
        print(f"  [Dry-run] Put lid ({lid_pose.x:+.3f}, {lid_pose.y:+.3f}) -> cup ({cup_pose.x:+.3f}, {cup_pose.y:+.3f}):")
        print_plan(lid_plan, cfg)
        return lid_plan

    q_hover = _check_reachability_if_supported(robot, lid_plan, is_place=False)
    on_grasped = (lambda: scene_tracker.attach("lid", lid_pose)) if scene_tracker is not None else None
    on_released = (lambda: scene_tracker.detach("lid", cup_pose, stack_z_m=CUP_HEIGHT_M)) if scene_tracker is not None else None
    execute_lid_on_cup(
        robot, lid_plan, gripper=gripper, cfg=cfg, close_fn=close_fn, q_hover=q_hover,
        on_grasped=on_grasped, on_released=on_released,
    )
    return lid_plan
