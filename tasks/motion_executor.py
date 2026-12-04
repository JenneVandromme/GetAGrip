"""Motion Executor for Fairino FR3 + Halberd gripper: reachability checks, grasp, place, and 3D UI tracking."""

from __future__ import annotations

import inspect
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from tasks.collision_planner import (
    OBJECT_HEIGHTS_M,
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
    PLATE_ON_ONDERLEGGER_TOL_M,
    ROUND_SCRAPE_DIAMETERS_M,
    SERVIETTE_LENGTH_M,
    SERVIETTE_WIDTH_M,
    CupGraspPlan,
    CupPlacePlan,
    PlacePlan,
    ScrapeGraspConfig,
    _execute_joint_path,
    canonical_label,
    check_place_reachability,
    check_plan_reachability,
    cup_approach_candidates,
    cup_approach_dirs,
    execute_grasp,
    execute_lid_on_cup,
    execute_place_object,
    is_plate_on_onderlegger_xy,
    open_fingers,
    plan_cup_grasp,
    plan_lid_on_cup,
    plan_object_grasp,
    plan_place_object,
    print_place_plan,
    print_plan,
    round_scrape_outward_candidates,
)
from tasks.path_planner import (
    Obstacle3D,
    check_grasp_plan_collisions,
    check_place_plan_collisions,
    held_object_from_plan,
    obstacle_3d_from_table_obstacle,
    obstacles_3d_from_any,
    plan_cartesian_path,
    plan_joint_path,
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
    footprint: np.ndarray | None = field(default=None, compare=False, repr=False)

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)


def _is_plate_on_onderlegger(current_poses: dict[str, ObjectPose], tol_m: float = PLATE_ON_ONDERLEGGER_TOL_M) -> bool:
    """True when paper_plate is currently sitting on top of onderleggertje."""
    if "paper_plate" not in current_poses or "onderleggertje" not in current_poses:
        return False
    return is_plate_on_onderlegger_xy(current_poses["paper_plate"].xy, current_poses["onderleggertje"].xy, tol_m=tol_m)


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


def _dir_is_excluded(vec: np.ndarray, exclude_dirs: list[np.ndarray], min_sep_deg: float) -> bool:
    if not exclude_dirs:
        return False
    u = np.asarray(vec, dtype=float).reshape(2)
    un = float(np.linalg.norm(u))
    if un < 1e-9:
        return False
    u = u / un
    cos_thr = float(np.cos(np.radians(min_sep_deg)))
    for d in exclude_dirs:
        v = np.asarray(d, dtype=float).reshape(2)
        vn = float(np.linalg.norm(v))
        if vn > 1e-9 and float(np.dot(u, v / vn)) > cos_thr:
            return True
    return False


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
    exclude_dirs: list[np.ndarray] | None = None,
    min_dir_sep_deg: float = 35.0,
):
    """Plan grasp (+ optional paired place check), ranking obstacle-free approach angles and falling back on IK limits.

    When ``exclude_dirs`` is given (e.g. after a confirmed failed pick-up), skips candidate directions within
    ``min_dir_sep_deg`` of any previously failed direction so retries approach from a different side.
    """
    obs = list(obstacles or [])
    excl = list(exclude_dirs or [])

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
        fp = from_pose.footprint
        if obs:
            ranked_out = rank_scrape_outward_dirs(canon, c_xy, from_pose.yaw, arm_xy, obs, cfg)
            candidates = [
                plan_object_grasp(
                    canon, c_xy, table_z, yaw=from_pose.yaw, arm_xy=arm_xy, stack_z_m=stack_z_m,
                    cfg=cfg, outward_dir=u, footprint=fp,
                )
                for u in ranked_out
            ]
        elif canon == "paper_napkin" and from_pose.yaw is not None:
            # Explicit two opposite long-axis sides (arm-facing side first, other side on retry).
            long_dir = np.array([np.cos(float(from_pose.yaw)), np.sin(float(from_pose.yaw))], dtype=float)
            if arm_xy is not None:
                to_arm = np.asarray(arm_xy, dtype=float).reshape(2) - c_xy
                if float(np.dot(long_dir, to_arm)) < 0.0:
                    long_dir = -long_dir
            candidates = [
                plan_object_grasp(
                    canon, c_xy, table_z, yaw=from_pose.yaw, arm_xy=arm_xy, stack_z_m=stack_z_m,
                    cfg=cfg, outward_dir=u, footprint=fp,
                )
                for u in (long_dir, -long_dir)
            ]
        elif canon in ROUND_SCRAPE_DIAMETERS_M:
            # Round flat objects: primary direction (perpendicular to camera ray if calibrated, else arm-facing),
            # then 180 deg opposite, then distinct angles around the center point for IK/retry coverage.
            base_dirs = round_scrape_outward_candidates(c_xy, arm_xy=arm_xy, camera_xy=cfg.camera_xy)
            base_ang = float(np.arctan2(base_dirs[0][1], base_dirs[0][0]))
            out_dirs = [
                np.array([np.cos(base_ang + np.radians(deg)), np.sin(base_ang + np.radians(deg))], dtype=float)
                for deg in (0, 180, 45, -45, 90, -90, 135, -135, 30, -30, 150, -150)
            ]
            candidates = [
                plan_object_grasp(
                    canon, c_xy, table_z, yaw=from_pose.yaw, arm_xy=arm_xy, stack_z_m=stack_z_m,
                    cfg=cfg, outward_dir=u, footprint=fp,
                )
                for u in out_dirs
            ]
        else:
            alt_arms = ([arm_xy] if arm_xy is not None else [None]) + (
                [2.0 * c_xy - arm_xy] if arm_xy is not None else []
            ) + [c_xy + np.array([dx, dy]) for dx, dy in ((0.0, 0.3), (0.0, -0.3), (0.3, 0.0), (-0.3, 0.0))]
            candidates = [
                plan_object_grasp(
                    canon, c_xy, table_z, yaw=from_pose.yaw, arm_xy=axy, stack_z_m=stack_z_m,
                    cfg=cfg, footprint=fp,
                )
                for axy in alt_arms
            ]

    if excl:
        candidates = [
            c for c in candidates
            if not _dir_is_excluded(c.approach_dir if isinstance(c, CupGraspPlan) else c.outward_dir, excl, min_dir_sep_deg)
        ]
        if not candidates:
            raise RuntimeError(f"No untried approach direction remaining for '{canon}'")

    if not candidates:
        candidates = [
            plan_object_grasp(
                canon, from_pose.xy, table_z, yaw=from_pose.yaw, arm_xy=arm_xy, stack_z_m=stack_z_m,
                cfg=cfg, footprint=from_pose.footprint,
            )
        ]

    if not _supports_reachability(robot):
        return candidates[0], None

    obs_3d = obstacles_3d_from_any(obs, table_z, exclude_labels=(canon,))

    def _valid(gp, col_margin_m: float) -> tuple[np.ndarray | None, list[str]]:
        qf, iss = check_plan_reachability(robot, gp)
        if iss:
            return qf, iss
        if qf is not None:
            col_iss = check_grasp_plan_collisions(robot, gp, qf, obs_3d, cfg=cfg, margin_m=col_margin_m)
            if col_iss:
                return qf, col_iss
        if to_pose is None:
            return qf, []
        hdir = gp.approach_dir if isinstance(gp, CupGraspPlan) else gp.closing_dir
        pp = plan_place_object(
            canon, to_pose.xy, table_z, target_yaw=to_pose.yaw, current_closing_dir=hdir,
            stack_z_m=place_stack_z_m, cfg=cfg,
        )
        q_place_seed = qf
        q_lift = None
        if isinstance(gp, CupGraspPlan) and qf is not None:
            q_gr = robot.inverse_kinematics(gp.T_grasp, qf)
            if q_gr is None:
                T_mid = gp.T_grasp.copy()
                T_mid[:3, 3] = 0.5 * (gp.T_pregrasp[:3, 3] + gp.T_grasp[:3, 3])
                q_mid = robot.inverse_kinematics(T_mid, qf)
                q_gr = robot.inverse_kinematics(gp.T_grasp, q_mid) if q_mid is not None else None
            q_lift = robot.inverse_kinematics(gp.T_lift, q_gr) if q_gr is not None else None
            if q_lift is None and q_gr is not None:
                T_lift_mid = gp.T_lift.copy()
                T_lift_mid[:3, 3] = 0.5 * (gp.T_grasp[:3, 3] + gp.T_lift[:3, 3])
                q_lm = robot.inverse_kinematics(T_lift_mid, q_gr)
                q_lift = robot.inverse_kinematics(gp.T_lift, q_lm) if q_lm is not None else None
            if q_lift is not None:
                q_place_seed = q_lift
        q_ab, p_iss = check_place_reachability(robot, pp, q_seed=q_place_seed)
        if p_iss and isinstance(pp, PlacePlan) and cfg.place_sweep_ratio > 0.0:
            # Near workspace edge (e.g. +15 cm x targets) the full anti-fold lead may exceed FR3 reach:
            # match _resolve_place_plan_and_q by allowing a shortened sweep before rejecting the grasp.
            for ratio in (0.5 * cfg.place_sweep_ratio, 0.0):
                alt_pp = plan_place_object(
                    canon, to_pose.xy, table_z, target_yaw=to_pose.yaw, current_closing_dir=hdir,
                    stack_z_m=place_stack_z_m, cfg=replace(cfg, place_sweep_ratio=ratio),
                )
                q_ab_alt, p_iss_alt = check_place_reachability(robot, alt_pp, q_seed=q_place_seed)
                if not p_iss_alt:
                    pp, q_ab, p_iss = alt_pp, q_ab_alt, p_iss_alt
                    break
        if p_iss:
            return qf, iss + p_iss
        # Ensure the paired place pose is also whole-body collision-free (rotating round objects if needed)
        if q_ab is not None:
            held = held_object_from_plan(gp, cfg)
            p_col = check_place_plan_collisions(robot, pp, q_ab, obs_3d, held=held, margin_m=col_margin_m)
            if p_col and canon in ("paper_plate", "onderleggertje"):
                base_ang = float(np.arctan2(hdir[1], hdir[0]))
                for deg in (30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
                    cdir = np.array([np.cos(base_ang + np.radians(deg)), np.sin(base_ang + np.radians(deg))], dtype=float)
                    alt_pp = plan_place_object(
                        canon, to_pose.xy, table_z, target_yaw=to_pose.yaw,
                        current_closing_dir=cdir, stack_z_m=place_stack_z_m, cfg=cfg,
                    )
                    q_ab_alt, p_iss_alt = check_place_reachability(robot, alt_pp, q_seed=q_place_seed)
                    if not p_iss_alt and q_ab_alt is not None and not check_place_plan_collisions(
                        robot, alt_pp, q_ab_alt, obs_3d, held=held, margin_m=col_margin_m,
                    ):
                        p_col = []
                        break
            if p_col:
                return qf, p_col
        if isinstance(gp, CupGraspPlan):
            if q_lift is None:
                q_seed = qf if qf is not None else robot.get_joint_configuration()
                q_lift = robot.inverse_kinematics(gp.T_lift, q_seed)
            if q_lift is None:
                return qf, ["cup_lift: no IK solution"]
            if obs_3d:
                try:
                    plan_cartesian_path(
                        robot, gp.T_lift, pp.T_above, q_lift, obs_3d, table_z,
                        held=held_object_from_plan(gp, cfg), fingers_open=False,
                        margin_m=col_margin_m, tight_margin_m=min(col_margin_m, 0.004),
                    )
                except RuntimeError as exc:
                    return qf, [f"cup_transit: {exc}"]
            else:
                q_s = q_lift
                for alpha in (0.25, 0.5, 0.75):
                    T_mid = gp.T_lift.copy()
                    T_mid[:3, 3] = (1.0 - alpha) * gp.T_lift[:3, 3] + alpha * pp.T_above[:3, 3]
                    q_mid = robot.inverse_kinematics(T_mid, q_s)
                    if q_mid is None:
                        return qf, [f"cup_transit({alpha:.2f}): no IK solution"]
                    q_s = q_mid
        return qf, []

    first_issues: list[str] = []
    # Two-pass selection: prefer generous 12 mm whole-body clearance, fall back to 2 mm tight clearance if crowded
    margins = (0.012, 0.002) if obs_3d else (0.012,)
    for m_idx, col_margin in enumerate(margins):
        for i, cand in enumerate(candidates):
            qf, iss = _valid(cand, col_margin)
            if not iss:
                return cand, qf
            if m_idx == 0 and i == 0:
                first_issues = iss

    raise RuntimeError("Plan failed IK/joint-limit/collision check: " + "; ".join(first_issues))


def _resolve_place_plan_and_q(
    robot,
    grasp_plan,
    to_pose: ObjectPose,
    table_z: float,
    *,
    stack_z_m: float,
    cfg: ScrapeGraspConfig,
    obs_3d: list[Obstacle3D],
    held,
):
    """Build ``place_plan`` + ``q_above``, rotating wrist for round flat objects if default angle hits an obstacle."""
    held_dir = grasp_plan.approach_dir if isinstance(grasp_plan, CupGraspPlan) else grasp_plan.closing_dir
    base_plan = plan_place_object(
        grasp_plan.label,
        to_pose.xy,
        table_z,
        target_yaw=to_pose.yaw,
        current_closing_dir=held_dir,
        stack_z_m=stack_z_m,
        cfg=cfg,
    )
    if not _supports_reachability(robot):
        return base_plan, None

    canon = canonical_label(grasp_plan.label)
    if canon not in ("paper_plate", "onderleggertje"):
        ratios = (cfg.place_sweep_ratio, 0.5 * cfg.place_sweep_ratio, 0.0) if (
            isinstance(base_plan, PlacePlan) and cfg.place_sweep_ratio > 0.0
        ) else (cfg.place_sweep_ratio,)
        last_exc: RuntimeError | None = None
        for col_margin in (0.012, 0.002):
            for idx_r, ratio in enumerate(ratios):
                cand = base_plan if idx_r == 0 else plan_place_object(
                    grasp_plan.label, to_pose.xy, table_z, target_yaw=to_pose.yaw,
                    current_closing_dir=held_dir, stack_z_m=stack_z_m, cfg=replace(cfg, place_sweep_ratio=ratio),
                )
                try:
                    q_ab = _check_reachability_if_supported(robot, cand, is_place=True)
                    col_iss = check_place_plan_collisions(robot, cand, q_ab, obs_3d, held=held, margin_m=col_margin)
                    if col_iss:
                        raise RuntimeError("Place plan failed collision check: " + "; ".join(col_iss))
                    return cand, q_ab
                except RuntimeError as exc:
                    if last_exc is None:
                        last_exc = exc
        raise last_exc  # type: ignore[misc]

    # For round flat objects, try 0 deg first, then +/-30..180 deg so wrist/fingers never bump a nearby cup or back_profile!
    base_ang = float(np.arctan2(held_dir[1], held_dir[0]))
    offsets_deg = (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)
    first_err: str | None = None
    for col_margin in (0.012, 0.002):
        for deg in offsets_deg:
            cdir = np.array([np.cos(base_ang + np.radians(deg)), np.sin(base_ang + np.radians(deg))], dtype=float)
            cand = base_plan if deg == 0 else plan_place_object(
                canon, to_pose.xy, table_z, target_yaw=to_pose.yaw,
                current_closing_dir=cdir, stack_z_m=stack_z_m, cfg=cfg,
            )
            q_ab, iss = check_place_reachability(robot, cand)
            if iss and isinstance(cand, PlacePlan) and cfg.place_sweep_ratio > 0.0:
                for ratio in (0.5 * cfg.place_sweep_ratio, 0.0):
                    alt = plan_place_object(
                        canon, to_pose.xy, table_z, target_yaw=to_pose.yaw,
                        current_closing_dir=cdir, stack_z_m=stack_z_m, cfg=replace(cfg, place_sweep_ratio=ratio),
                    )
                    q_ab_alt, iss_alt = check_place_reachability(robot, alt)
                    if not iss_alt:
                        cand, q_ab, iss = alt, q_ab_alt, iss_alt
                        break
            if iss:
                if first_err is None:
                    first_err = "; ".join(iss)
                continue
            col_iss = check_place_plan_collisions(robot, cand, q_ab, obs_3d, held=held, margin_m=col_margin)
            if not col_iss:
                return cand, q_ab
            if first_err is None:
                first_err = "; ".join(col_iss)

    raise RuntimeError("Place plan failed IK/joint-limit/collision check: " + (first_err or "no valid orientation"))


def move_to_joint_safe(
    robot,
    q_goal_rad: np.ndarray,
    table_z: float,
    obstacles: dict[str, ObjectPose] | list[TableObstacle] | list[Obstacle3D] | None = None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    *,
    step_name: str = "move",
    fingers_open: bool = True,
) -> list[np.ndarray]:
    """MoveJ from current configuration to ``q_goal_rad`` along a whole-body collision-free path."""
    q_goal = np.asarray(q_goal_rad, dtype=float)
    if robot is None or not _supports_reachability(robot):
        _execute_joint_path(robot, [q_goal], step_name, cfg)
        return [q_goal]
    q_now = np.asarray(robot.get_joint_configuration(), dtype=float)
    obs_3d = obstacles_3d_from_any(obstacles, table_z)
    t0 = time.perf_counter()
    q_path = plan_joint_path(robot, q_now, q_goal, obs_3d, table_z, fingers_open=fingers_open)
    if len(q_path) > 1:
        print(f"  [Planner] {step_name}: avoiding obstacle(s) via {len(q_path)} MoveJ steps ({(time.perf_counter() - t0) * 1000:.0f} ms)")
    _execute_joint_path(robot, q_path, step_name, cfg)
    return q_path


def verify_object_picked(
    get_objects_fn: Callable[[], list] | None,
    label: str,
    from_pose: ObjectPose,
    table_z: float,
    *,
    stack_z_m: float = 0.0,
    lift_done_ts: float | None = None,
    settle_s: float = 0.35,
    confirm_scans: int = 2,
    scan_interval_s: float = 0.25,
    still_xy_tol_m: float = 0.045,
    still_z_tol_m: float = 0.035,
    min_confidence: float = 0.45,
    min_depth_coverage: float = 0.30,
    steady_xy_tol_m: float = 0.030,
    max_stale_skips: int = 2,
) -> tuple[bool, ObjectPose | None]:
    """Conservative post-lift camera check: returns ``(picked_ok, observed_pose)``.

    Designed to NEVER falsely restart when the robot actually holds the object:
      - Returns ``(True, None)`` on camera errors, empty scans, arm occlusion (object not seen),
        low confidence / poor depth coverage, stale camera timestamps (lag), XY displacement beyond
        ``still_xy_tol_m``, or elevated Z above resting table height (object detected lifted in the air).
      - Returns ``(False, observed_pose)`` ONLY when ``confirm_scans`` consecutive fresh scans ALL
        confidently see ``label`` sitting steadily on the table right at ``from_pose``.
    """
    if get_objects_fn is None:
        return True, None
    canon = canonical_label(label)
    expected_rest_h = OBJECT_HEIGHTS_M.get(canon, 0.02)
    ref_ts = time.time() if lift_done_ts is None else float(lift_done_ts)

    if settle_s > 0.0:
        time.sleep(settle_s)

    needed = max(1, int(confirm_scans))
    confirmed: list[ObjectPose] = []
    stale_skips = 0

    while len(confirmed) < needed:
        try:
            objs = get_objects_fn()
        except Exception as exc:
            print(f"  [Verify] Scan error after lifting '{canon}' ({exc}) — assuming pick succeeded.")
            return True, None
        if not objs:
            print(f"  [Verify] '{canon}': scan saw nothing — assuming pick succeeded.")
            return True, None

        matches = []
        for o in objs:
            try:
                if canonical_label(o.label) == canon:
                    matches.append(o)
            except ValueError:
                continue
        if not matches:
            seen = ", ".join(f"{getattr(o, 'label', '?')}@({o.position[0]:+.2f},{o.position[1]:+.2f})" for o in objs)
            print(f"  [Verify] '{canon}' not in the scan (saw: {seen}) — assuming pick succeeded.")
            return True, None

        best = min(matches, key=lambda o: float(np.linalg.norm(np.asarray(o.position[:2], dtype=float) - from_pose.xy)))

        # Reject lagged/cached frames captured before the lift finished (only when clocks are wall-synced).
        stamp = float(getattr(best, "stamp", 0.0) or 0.0)
        if stamp > 0.0 and abs(stamp - ref_ts) < 60.0 and stamp < ref_ts:
            stale_skips += 1
            if stale_skips > max_stale_skips:
                print(f"  [Verify] Camera frames still older than lift end for '{canon}' — assuming pick succeeded.")
                return True, None
            if scan_interval_s > 0.0:
                time.sleep(scan_interval_s)
            continue

        conf = float(getattr(best, "confidence", 1.0))
        depth_cov = float(getattr(best, "depth_coverage", 1.0))
        if conf < min_confidence or depth_cov < min_depth_coverage:
            print(f"  [Verify] '{canon}' seen but unsure (conf {conf:.2f} < {min_confidence} or depth {depth_cov:.2f} < "
                  f"{min_depth_coverage}) — assuming pick succeeded.")
            return True, None

        pos = np.asarray(best.position, dtype=float)
        d_xy = float(np.linalg.norm(pos[:2] - from_pose.xy))
        if d_xy > still_xy_tol_m:
            print(f"  [Verify] '{canon}' seen {d_xy * 100:.1f} cm from where it was grabbed (> {still_xy_tol_m * 100:.1f}) "
                  "— assuming pick succeeded.")
            return True, None

        # Ensure the object is still resting on the table (not detected lifted up in the gripper!).
        obj_table_z = float(getattr(best, "table_z", table_z))
        height_above_surface = float(pos[2]) - obj_table_z - float(stack_z_m)
        if height_above_surface - expected_rest_h > still_z_tol_m:
            print(f"  [Verify] '{canon}' seen {height_above_surface * 100:.1f} cm above the table (lifted) — pick succeeded.")
            return True, None

        fp_obs = getattr(best, "footprint", None)
        obs_pose = ObjectPose(
            x=float(pos[0]),
            y=float(pos[1]),
            yaw=best.yaw if best.yaw is not None else from_pose.yaw,
            footprint=fp_obs if fp_obs is not None else from_pose.footprint,
        )
        if confirmed and float(np.linalg.norm(obs_pose.xy - confirmed[-1].xy)) > steady_xy_tol_m:
            # Object is moving between scans -> not stationary on table -> assume picked / moved.
            print(f"  [Verify] '{canon}' moving between scans — assuming pick succeeded.")
            return True, None

        confirmed.append(obs_pose)
        if len(confirmed) < needed and scan_interval_s > 0.0:
            time.sleep(scan_interval_s)

    avg_xy = np.mean([p.xy for p in confirmed], axis=0)
    final_obs = ObjectPose(
        x=float(avg_xy[0]),
        y=float(avg_xy[1]),
        yaw=confirmed[-1].yaw,
        footprint=confirmed[-1].footprint,
    )
    return False, final_obs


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
    verify_grab_fn: Callable[[], list] | None = None,
    max_pick_retries: int = 2,
    verify_kw: dict | None = None,
):
    """Grab one object from ``from_pose`` and lift it up (flat scrape or horizontal cup grasp).

    When ``verify_grab_fn`` is provided (and not ``dry_run``), checks with the camera after lifting
    completely whether the object actually moved. Only when multiple fresh scans confirm the object
    is still sitting unmoved on the table does it reopen and retry from a different side/angle
    (up to ``max_pick_retries`` retries; returns ``None`` if all attempts fail).
    """
    canon = canonical_label(label)
    if canon == "lid":
        print(f"  [Placeholder] Grabbing '{canon}' is not implemented yet — skipping.")
        return None

    obs_list = (
        obstacles_from_poses(obstacles, exclude_label=canon)
        if isinstance(obstacles, dict)
        else list(obstacles or [])
    )

    if dry_run:
        grasp_plan, _ = _resolve_reachable_grasp_plan(
            None,
            canon,
            from_pose,
            table_z,
            arm_xy=None,
            stack_z_m=stack_z_m,
            to_pose=to_pose,
            place_stack_z_m=place_stack_z_m,
            cfg=cfg,
            obstacles=obs_list,
        )
        print(f"  [Dry-run] Grab {canon} from ({from_pose.x:+.3f}, {from_pose.y:+.3f}):")
        print_plan(grasp_plan, cfg)
        return grasp_plan

    cur_pose = from_pose
    tried_dirs: list[np.ndarray] = []
    max_attempts = 1 + (max(0, int(max_pick_retries)) if verify_grab_fn is not None else 0)

    for attempt in range(max_attempts):
        arm_xy = np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
        try:
            grasp_plan, q_first = _resolve_reachable_grasp_plan(
                robot,
                canon,
                cur_pose,
                table_z,
                arm_xy=arm_xy,
                stack_z_m=stack_z_m,
                to_pose=to_pose,
                place_stack_z_m=place_stack_z_m,
                cfg=cfg,
                obstacles=obs_list,
                exclude_dirs=tried_dirs or None,
            )
        except RuntimeError:
            if attempt == 0:
                raise
            if len(tried_dirs) > 1:  # every reachable side was tried (napkin: both short sides): stop, don't repeat
                print(f"  [Verify] No reachable alternate side left to retry '{canon}' — giving up.")
                return None
            # no untried side reachable (e.g. the cup at its set-table spot has ONE reachable approach): retry the
            # best side again on the freshly observed pose instead of giving up (2026-12-04)
            try:
                grasp_plan, q_first = _resolve_reachable_grasp_plan(
                    robot, canon, cur_pose, table_z, arm_xy=arm_xy, stack_z_m=stack_z_m, to_pose=to_pose,
                    place_stack_z_m=place_stack_z_m, cfg=cfg, obstacles=obs_list, exclude_dirs=None,
                )
            except RuntimeError:
                print(f"  [Verify] No reachable side left to retry '{canon}' — giving up.")
                return None
            print(f"  [Verify] No other side of '{canon}' is reachable — retrying the same side on its new position.")

        # Plan whole-body collision-free transit from current joints -> q_first (hover / pregrasp).
        # For a cup grasp, ALSO include the target cup itself so the arm never sweeps through the cup on the way to pregrasp!
        q_path: list[np.ndarray] | None = None
        if _supports_reachability(robot) and q_first is not None:
            transit_obs = [
                o for o in obstacles_3d_from_any(obs_list, table_z)
                if not (canon == "paper_plate" and o.label == "onderleggertje" and is_plate_on_onderlegger_xy(cur_pose.xy, o.xy))
            ]
            if isinstance(grasp_plan, CupGraspPlan):
                transit_obs.append(obstacle_3d_from_table_obstacle(TableObstacle("coffee_cup", cur_pose.xy), table_z))
            q_now = np.asarray(robot.get_joint_configuration(), dtype=float)
            t0 = time.perf_counter()
            q_path = plan_joint_path(robot, q_now, q_first, transit_obs, table_z, fingers_open=True)
            if len(q_path) > 1:
                print(f"  [Planner] Grab '{canon}': avoiding obstacle(s) via {len(q_path)} MoveJ steps ({(time.perf_counter() - t0) * 1000:.0f} ms)")

        pose_for_cb = cur_pose
        on_grasped = (lambda p=pose_for_cb: scene_tracker.attach(canon, p, stack_z_m=stack_z_m)) if scene_tracker is not None else None
        exec_kw = {"q_path": q_path} if (q_path is not None and _accepts_kwarg(execute_grasp, "q_path")) else {}
        execute_grasp(
            robot, grasp_plan, gripper=gripper, cfg=cfg, close_fn=close_fn,
            q_first=q_first, on_grasped=on_grasped, **exec_kw,
        )

        if verify_grab_fn is None:
            return grasp_plan

        picked_ok, obs_pose = verify_object_picked(
            verify_grab_fn,
            canon,
            cur_pose,
            table_z,
            stack_z_m=stack_z_m,
            lift_done_ts=time.time(),
            **(verify_kw or {}),
        )
        if picked_ok:
            return grasp_plan

        # Confirmed pick failure: object is still sitting steadily on the table after full lift.
        failed_dir = grasp_plan.approach_dir if isinstance(grasp_plan, CupGraspPlan) else grasp_plan.outward_dir
        tried_dirs.append(np.asarray(failed_dir, dtype=float).copy())
        cur_pose = obs_pose or cur_pose
        open_fingers(gripper, cfg.finger_start_pct)
        if scene_tracker is not None:
            scene_tracker.set_resting(canon, cur_pose, stack_z_m=stack_z_m)

        if attempt + 1 < max_attempts:
            print(
                f"  [Verify] Pick of '{canon}' confirmed FAILED (still on table at "
                f"({cur_pose.x:+.3f}, {cur_pose.y:+.3f})) — retrying from a different side "
                f"(attempt {attempt + 2}/{max_attempts})!"
            )
        else:
            print(f"  [Verify] Pick of '{canon}' still on table after {max_attempts} attempts — aborting move.")
            return None

    return None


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
    obstacles: dict[str, ObjectPose] | list[TableObstacle] | None = None,
):
    """Bring the currently held object to ``to_pose`` (+ target yaw for serviette) and release it."""
    if grasp_plan is None:
        return None

    canon = canonical_label(grasp_plan.label)
    lid_riding = (
        canon == "coffee_cup"
        and isinstance(obstacles, dict)
        and _is_lid_on_cup(obstacles)
    )
    exclude = (canon, "lid") if lid_riding else (canon,)
    obs_3d = obstacles_3d_from_any(obstacles, table_z, exclude_labels=exclude)
    held = held_object_from_plan(grasp_plan, cfg, lid_on_cup=lid_riding)

    if dry_run:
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
        print(f"  [Dry-run] Drop {grasp_plan.label} at ({to_pose.x:+.3f}, {to_pose.y:+.3f}):")
        print_place_plan(place_plan)
        return place_plan

    place_plan, q_above = _resolve_place_plan_and_q(
        robot, grasp_plan, to_pose, table_z,
        stack_z_m=stack_z_m, cfg=cfg, obs_3d=obs_3d, held=held,
    )

    # Plan whole-body collision-free transit WITH the held object attached!
    q_path: list[np.ndarray] | None = None
    transit_poses: list[np.ndarray] | None = None
    if _supports_reachability(robot):
        q_now = np.asarray(robot.get_joint_configuration(), dtype=float)
        # Exclude doily right under target when placing paper_plate onto it
        transit_obs = [
            o for o in obs_3d
            if not (canon == "paper_plate" and o.label == "onderleggertje" and is_plate_on_onderlegger_xy(to_pose.xy, o.xy))
        ]
        t0 = time.perf_counter()
        if isinstance(place_plan, CupPlacePlan):
            T_now = np.asarray(robot.get_tcp_pose(), dtype=float)
            transit_poses = plan_cartesian_path(
                robot, T_now, place_plan.T_above, q_now, transit_obs, table_z,
                held=held, fingers_open=False,
            )
            if len(transit_poses) > 1:
                print(f"  [Planner] Carry '{canon}': avoiding obstacle(s) via {len(transit_poses)} horizontal MoveL steps ({(time.perf_counter() - t0) * 1000:.0f} ms)")
        elif q_above is not None:
            q_path = plan_joint_path(
                robot, q_now, q_above, transit_obs, table_z,
                held=held, fingers_open=False,
            )
            if len(q_path) > 1:
                print(f"  [Planner] Carry '{canon}': avoiding obstacle(s) via {len(q_path)} MoveJ steps ({(time.perf_counter() - t0) * 1000:.0f} ms)")

    on_released = (lambda: scene_tracker.detach(grasp_plan.label, to_pose, stack_z_m=stack_z_m)) if scene_tracker is not None else None
    place_kw: dict = {}
    if q_path is not None and _accepts_kwarg(execute_place_object, "q_path"):
        place_kw["q_path"] = q_path
    if transit_poses is not None and _accepts_kwarg(execute_place_object, "transit_poses"):
        place_kw["transit_poses"] = transit_poses
    execute_place_object(
        robot, place_plan, gripper=gripper, cfg=cfg, q_above=q_above,
        on_released=on_released, **place_kw,
    )
    return place_plan


def _accepts_kwarg(fn: Callable, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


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
    verify_grab_fn: Callable[[], list] | None = None,
    max_pick_retries: int = 2,
    verify_kw: dict | None = None,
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
    if obstacles is not None and _accepts_kwarg(grab_fn, "obstacles"):
        grab_kw["obstacles"] = obstacles
    if verify_grab_fn is not None and _accepts_kwarg(grab_fn, "verify_grab_fn"):
        grab_kw["verify_grab_fn"] = verify_grab_fn
        if _accepts_kwarg(grab_fn, "max_pick_retries"):
            grab_kw["max_pick_retries"] = max_pick_retries
        if verify_kw is not None and _accepts_kwarg(grab_fn, "verify_kw"):
            grab_kw["verify_kw"] = verify_kw
    grasp_plan = grab_fn(robot, gripper, label, from_pose, table_z, **grab_kw)
    if grasp_plan is None:
        return False
    drop_kw: dict = {
        "stack_z_m": place_stack_z_m,
        "cfg": cfg,
        "dry_run": dry_run,
        "scene_tracker": scene_tracker,
    }
    if obstacles is not None and _accepts_kwarg(drop_fn, "obstacles"):
        drop_kw["obstacles"] = obstacles
    drop_fn(robot, gripper, grasp_plan, to_pose, table_z, **drop_kw)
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
    obstacles: dict[str, ObjectPose] | list[TableObstacle] | None = None,
):
    """Grab the lid, carry it over ``cup_pose``, release onto the rim, close fingers, and tap it down."""
    arm_xy = None if dry_run else np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
    lid_plan = plan_lid_on_cup(lid_pose.xy, cup_pose.xy, table_z, arm_xy=arm_xy, cfg=cfg)
    if dry_run:
        print(f"  [Dry-run] Put lid ({lid_pose.x:+.3f}, {lid_pose.y:+.3f}) -> cup ({cup_pose.x:+.3f}, {cup_pose.y:+.3f}):")
        print_plan(lid_plan, cfg)
        return lid_plan

    q_hover = _check_reachability_if_supported(robot, lid_plan, is_place=False)

    q_path: list[np.ndarray] | None = None
    transit_poses: list[np.ndarray] | None = None
    if _supports_reachability(robot) and q_hover is not None:
        obs_3d = obstacles_3d_from_any(obstacles, table_z, exclude_labels=("lid",))
        if not any(o.label == "coffee_cup" for o in obs_3d):
            obs_3d.append(obstacle_3d_from_table_obstacle(TableObstacle("coffee_cup", cup_pose.xy), table_z))
        q_now = np.asarray(robot.get_joint_configuration(), dtype=float)
        q_path = plan_joint_path(robot, q_now, q_hover, obs_3d, table_z, fingers_open=True)
        q_lift = robot.inverse_kinematics(lid_plan.T_lift, q_hover)
        if q_lift is not None:
            transit_poses = plan_cartesian_path(
                robot, lid_plan.T_lift, lid_plan.T_above_cup, q_lift, obs_3d, table_z,
                held=held_object_from_plan(lid_plan, cfg), fingers_open=False,
            )

    on_grasped = (lambda: scene_tracker.attach("lid", lid_pose)) if scene_tracker is not None else None
    on_released = (lambda: scene_tracker.detach("lid", cup_pose, stack_z_m=CUP_HEIGHT_M)) if scene_tracker is not None else None
    lid_kw: dict = {}
    if q_path is not None and _accepts_kwarg(execute_lid_on_cup, "q_path"):
        lid_kw["q_path"] = q_path
    if transit_poses is not None and _accepts_kwarg(execute_lid_on_cup, "transit_poses"):
        lid_kw["transit_poses"] = transit_poses
    execute_lid_on_cup(
        robot, lid_plan, gripper=gripper, cfg=cfg, close_fn=close_fn, q_hover=q_hover,
        on_grasped=on_grasped, on_released=on_released, **lid_kw,
    )
    return lid_plan
