"""Move the Fairino FR3 arm to objects reported by vision (``vision.api.SeenObject``).

Keeps grasp offsets (``GRASP[label]``) separate from vision and provides clean callbacks
(``on_before_approach``, ``on_at_grasp``, ``on_at_place``) so gripper open/close logic
can plug in without coupling to arm motion.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation as R

from robot.base import SafetyError
from robot.fairino_arm import FairinoArm
from vision.api import SeenObject


def grasp_offset(dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    """4x4 ``T_object_grasp`` in the object frame (origin = top-surface centre, +z up, +x long axis).

    Default orientation flips +Z down (``Rx(pi)``) so the Fairino TCP points at the table and
    keeps TCP X along the object's long axis.
    """
    T = np.eye(4)
    T[:3, :3] = (R.from_euler("z", np.radians(yaw_deg)) * R.from_euler("x", np.pi)).as_matrix()
    T[:3, 3] = [dx, dy, dz]
    return T


# Per-label grasp offsets relative to SeenObject.T_base_object (top-surface centre, +z up).
GRASP: dict[str, np.ndarray] = {
    "coffee_cup": grasp_offset(dz=-0.025),
    "paper_plate": grasp_offset(dz=-0.005),
    "paper_napkin": grasp_offset(dz=0.0),
    "onderleggertje": grasp_offset(dz=0.0),
    "default": grasp_offset(dz=0.0),
}


@dataclass
class MoveParams:
    approach_height: float = 0.10  # [m] above grasp pose
    lift_height: float = 0.10  # [m] straight up after grasp
    table_clearance: float = 0.005  # [m] minimum TCP z above object.table_z
    place_release_height: float = 0.005  # [m] extra height when placing
    tool_yaw_deg: float = 0.0  # [deg] extra rotation about TCP Z for gripper mounting angle
    allow_flip: bool = True  # allow 180 deg wrist flip (symmetric 2-finger gripper)
    settle_time: float = 0.2  # [s] pause after descending / lifting


@dataclass
class MoveResult:
    label: str
    T_grasp: np.ndarray
    reached_phases: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    error: str = ""


def shift_base_z(T: np.ndarray, dz: float) -> np.ndarray:
    """Return a copy of 4x4 ``T`` translated by ``dz`` along robot base +Z."""
    out = np.asarray(T, dtype=float).copy()
    out[2, 3] += dz
    return out


def compute_grasp_pose(
    obj: SeenObject,
    params: MoveParams | None = None,
    grasp_offsets: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Compute 4x4 ``T_base_grasp`` from ``obj.T_base_object`` and per-label offset."""
    p = params or MoveParams()
    offsets = grasp_offsets or GRASP
    T_obj_grasp = offsets.get(obj.label, offsets["default"])
    T = np.asarray(obj.T_base_object, dtype=float) @ T_obj_grasp
    if abs(p.tool_yaw_deg) > 1e-9:
        R_tool = np.eye(4)
        R_tool[:3, :3] = R.from_euler("z", np.radians(p.tool_yaw_deg)).as_matrix()
        T = T @ R_tool
    T[:3, :3] = R.from_matrix(T[:3, :3]).as_matrix()
    T[3, :] = [0.0, 0.0, 0.0, 1.0]
    T[2, 3] = max(T[2, 3], obj.table_z + p.table_clearance)
    return T


def target_from_xyz(
    x: float,
    y: float,
    z_top: float,
    yaw_rad: float | None = None,
    table_z: float = 0.0,
    label: str = "object",
) -> SeenObject:
    """Build a ``SeenObject`` from raw robot-base coordinates (for CLI tests without camera)."""
    a = 0.0 if yaw_rad is None else float(yaw_rad)
    T = np.eye(4)
    T[:3, :3] = R.from_euler("z", a).as_matrix()
    T[:3, 3] = [float(x), float(y), float(z_top)]
    return SeenObject(
        label=label,
        confidence=1.0,
        T_base_object=T,
        size=(0.08, 0.08, max(0.0, float(z_top) - float(table_z))),
        yaw=yaw_rad,
        table_z=float(table_z),
        footprint=np.zeros((0, 2)),
        stamp=time.time(),
    )


def _resolve_orientation(arm: FairinoArm, T_grasp: np.ndarray, approach_height: float, allow_flip: bool) -> np.ndarray:
    """Choose T_grasp or T_grasp @ Rz(pi) such that both approach and grasp poses are reachable."""
    candidates = [T_grasp]
    if allow_flip:
        flip = np.eye(4)
        flip[:3, :3] = R.from_euler("z", np.pi).as_matrix()
        candidates.append(T_grasp @ flip)

    best: tuple[float, np.ndarray] | None = None
    q_now = arm.current_joints_rad()
    for T_cand in candidates:
        T_app = shift_base_z(T_cand, approach_height)
        try:
            q_app, _ = arm.solve_ik(T_app, allow_flip=False)
            arm.solve_ik(T_cand, q_seed_rad=q_app, allow_flip=False)
        except SafetyError:
            continue
        dist = float(np.linalg.norm(q_app - q_now))
        if best is None or dist < best[0]:
            best = (dist, T_cand)
    if best is None:
        raise SafetyError(
            f"Approach/grasp unreachable or outside limits for TCP pos {np.round(T_grasp[:3, 3], 3)} m"
        )
    return best[1]


ArmHook = Callable[[FairinoArm, SeenObject], None]


def move_to_object(
    arm: FairinoArm,
    obj: SeenObject,
    params: MoveParams | None = None,
    grasp_offsets: dict[str, np.ndarray] | None = None,
    on_before_approach: ArmHook | None = None,
    on_at_grasp: ArmHook | None = None,
    place_xy: tuple[float, float] | None = None,
    on_at_place: ArmHook | None = None,
    go_only: bool = False,
) -> MoveResult:
    """Move Fairino arm to ``obj``: approach -> linear descend to grasp -> (lift -> place -> retreat)."""
    p = params or MoveParams()
    T_nominal = compute_grasp_pose(obj, p, grasp_offsets)
    res = MoveResult(label=obj.label, T_grasp=T_nominal)
    t0 = time.perf_counter()

    try:
        T_grasp = _resolve_orientation(arm, T_nominal, p.approach_height, p.allow_flip)
        res.T_grasp = T_grasp
        T_approach = shift_base_z(T_grasp, p.approach_height)

        if on_before_approach is not None:
            on_before_approach(arm, obj)

        arm.move_to_pose(T_approach, linear=False, allow_flip=False)
        res.reached_phases.append("approach")

        arm.move_to_pose(T_grasp, linear=True)
        if not arm.dry_run and p.settle_time > 0:
            time.sleep(p.settle_time)
        res.reached_phases.append("grasp_pose")

        if on_at_grasp is not None:
            on_at_grasp(arm, obj)

        if not go_only:
            T_lift = shift_base_z(T_grasp, p.lift_height)
            arm.move_to_pose(T_lift, linear=True)
            if not arm.dry_run and p.settle_time > 0:
                time.sleep(p.settle_time)
            res.reached_phases.append("lift")

            if place_xy is not None:
                px, py = float(place_xy[0]), float(place_xy[1])
                T_place_above = T_lift.copy()
                T_place_above[0, 3], T_place_above[1, 3] = px, py
                arm.move_to_pose(T_place_above, linear=False, allow_flip=False)
                res.reached_phases.append("move")

                T_place = T_grasp.copy()
                T_place[0, 3], T_place[1, 3] = px, py
                T_place[2, 3] = max(T_grasp[2, 3] + p.place_release_height, obj.table_z + p.table_clearance)
                arm.move_to_pose(T_place, linear=True)
                if not arm.dry_run and p.settle_time > 0:
                    time.sleep(p.settle_time)
                res.reached_phases.append("place")

                if on_at_place is not None:
                    on_at_place(arm, obj)

                arm.move_to_pose(T_place_above, linear=True)
                res.reached_phases.append("retreat")
    except Exception as exc:
        res.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        res.duration_s = time.perf_counter() - t0
    return res
