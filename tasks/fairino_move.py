"""Move the Fairino FR3 arm to objects reported by vision (``vision.api.SeenObject``).

Supports two strategies:
  - ``scrape`` (default for flat objects: ``paper_plate``, ``onderleggertje``, ``paper_napkin``):
    places the fixed fingertip inside the object border and the scraping fingertip outside it,
    descends to ``table_z + table_clearance``, and runs Wolf's ``FingerCompensation`` ``ServoCart``
    stream (``--closing-axis -x``) so the right tip stays put while the left tip sweeps under.
  - ``topdown`` (default for ``coffee_cup`` / generic targets):
    computes ``T_base_grasp = obj.T_base_object @ GRASP[label]``, approaches vertically, and
    optionally lifts and places.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation as R

from robot.base import SafetyError
from robot.fairino_arm import FairinoArm
from tasks.finger_compensation import FingerCompensation, perpendicular
from tasks.hard_code_per_object import (
    ROUND_SCRAPE_DIAMETERS_M,
    SERVIETTE_LENGTH_M,
    _choose_long_axis_outward_dir,
    _choose_round_outward_dir,
    default_camera_xy,
    default_open_span_m,
    object_half_extent_m,
)
from vision.api import SeenObject

CLOSING_AXES: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
}

SCRAPE_LABELS = frozenset({"paper_plate", "onderleggertje", "paper_napkin"})


def grasp_offset(dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    """4x4 ``T_object_grasp`` in the object frame (origin = top-surface centre, +z up, +x long axis)."""
    T = np.eye(4)
    T[:3, :3] = (R.from_euler("z", np.radians(yaw_deg)) * R.from_euler("x", np.pi)).as_matrix()
    T[:3, 3] = [dx, dy, dz]
    return T


GRASP: dict[str, np.ndarray] = {
    "coffee_cup": grasp_offset(dz=-0.025),
    "paper_plate": grasp_offset(dz=-0.005),
    "paper_napkin": grasp_offset(dz=0.0),
    "onderleggertje": grasp_offset(dz=0.0),
    "default": grasp_offset(dz=0.0),
}


@dataclass
class MoveParams:
    strategy: str = "auto"  # "auto", "scrape", or "topdown"
    approach_height: float = 0.10  # [m] above grasp / touch pose
    lift_height: float = 0.10  # [m] straight up after grasp / close
    table_clearance: float = 0.005  # [m] minimum TCP height above object.table_z
    place_release_height: float = 0.005  # [m] extra height when placing
    tool_yaw_deg: float = 0.0  # [deg] extra rotation about TCP Z
    allow_flip: bool = True  # topdown: allow 180 deg wrist flip (symmetric 2-finger gripper)
    settle_time: float = 0.2  # [s] pause after descending / lifting
    # Scrape + FingerCompensation parameters (matching scripts/fairino_finger_close.py defaults)
    closing_axis: str = "-x"  # TCP axis from left finger -> right finger
    fixed_finger: str = "right"
    right_inset_m: float = 0.04  # right finger placed this far inside object border
    open_span_m: float = field(default_factory=default_open_span_m)  # distance between open fingertips (~8.09 cm)
    start_pct: float = 0.0
    end_pct: float = 100.0
    finger_speed: float = 150.0  # %/s
    arm_lag: float = 0.116  # s
    finger_delay: float = 0.068  # s
    servo_period: float = 0.008  # s


@dataclass
class MoveResult:
    label: str
    strategy: str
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


def tcp_pose_for_closing_axis(
    right_finger_xy,
    left_finger_xy,
    tip_z: float,
    closing_axis: str | tuple[float, float, float] = "-x",
    tool_yaw_deg: float = 0.0,
) -> np.ndarray:
    """4x4 top-down TCP pose whose ``closing_axis`` points from ``left_finger_xy`` to ``right_finger_xy``."""
    r_xy = np.asarray(right_finger_xy, dtype=float).reshape(2)
    l_xy = np.asarray(left_finger_xy, dtype=float).reshape(2)
    l2r = r_xy - l_xy
    if float(np.linalg.norm(l2r)) < 1e-6:
        raise ValueError("right_finger_xy and left_finger_xy must be distinct")

    ax = CLOSING_AXES[closing_axis] if isinstance(closing_axis, str) else closing_axis
    phi_tcp = float(np.arctan2(ax[1], ax[0]))
    world_angle = float(np.arctan2(l2r[1], l2r[0]))
    rot = (
        R.from_euler("z", world_angle + phi_tcp + np.radians(tool_yaw_deg))
        * R.from_euler("x", np.pi)
    )
    T = np.eye(4, dtype=float)
    T[:3, :3] = rot.as_matrix()
    mid = 0.5 * (r_xy + l_xy)
    T[:3, 3] = [mid[0], mid[1], float(tip_z)]
    return T


def target_from_xyz(
    x: float,
    y: float,
    z_top: float,
    yaw_rad: float | None = None,
    table_z: float = 0.0,
    label: str = "object",
    size: tuple[float, float, float] | None = None,
) -> SeenObject:
    """Build a ``SeenObject`` from raw robot-base coordinates (for CLI tests without camera)."""
    a = 0.0 if yaw_rad is None else float(yaw_rad)
    T = np.eye(4)
    T[:3, :3] = R.from_euler("z", a).as_matrix()
    T[:3, 3] = [float(x), float(y), float(z_top)]
    sz = size if size is not None else (0.08, 0.08, max(0.0, float(z_top) - float(table_z)))
    return SeenObject(
        label=label,
        confidence=1.0,
        T_base_object=T,
        size=sz,
        yaw=yaw_rad,
        table_z=float(table_z),
        footprint=np.zeros((0, 2)),
        stamp=time.time(),
    )


def choose_strategy(obj: SeenObject, params: MoveParams) -> str:
    if params.strategy == "auto":
        return "scrape" if obj.label in SCRAPE_LABELS else "topdown"
    if params.strategy in ("scrape", "topdown"):
        return params.strategy
    raise ValueError(f"Unknown strategy {params.strategy!r}; expected 'auto', 'scrape', or 'topdown'")


def _object_scrape_extent(obj: SeenObject) -> float:
    if obj.label == "paper_napkin":
        return float(obj.length) if obj.length > 0.04 else float(SERVIETTE_LENGTH_M)
    try:
        return 2.0 * object_half_extent_m(obj.label)
    except (ValueError, NotImplementedError):
        pass
    if obj.width > 0.04:
        return float(obj.width)
    if obj.label in ROUND_SCRAPE_DIAMETERS_M:
        return float(ROUND_SCRAPE_DIAMETERS_M[obj.label])
    return 0.08


def _plan_scrape_for_arm(arm: FairinoArm, obj: SeenObject, p: MoveParams) -> tuple[np.ndarray, np.ndarray, FingerCompensation]:
    """Plan (T_hover, T_touch, FingerCompensation), trying opposite edge if primary fails IK/limits."""
    c_xy = np.asarray(obj.position[:2], dtype=float)
    arm_xy = np.asarray(arm.get_tcp_pose(), dtype=float)[:2, 3]
    if obj.label == "paper_napkin":
        yaw = 0.0 if obj.yaw is None else float(obj.yaw)
        primary_dir = _choose_long_axis_outward_dir(c_xy, yaw, arm_xy)
    else:
        primary_dir = _choose_round_outward_dir(c_xy, arm_xy, camera_xy=default_camera_xy())

    extent = _object_scrape_extent(obj)
    inset = min(p.right_inset_m, 0.4 * extent)
    touch_z = float(obj.table_z) + p.table_clearance
    ax_vec = CLOSING_AXES[p.closing_axis]

    last_err: Exception | None = None
    for outward_dir in (primary_dir, -primary_dir):
        right_xy = c_xy + (0.5 * extent - inset) * outward_dir
        left_xy = right_xy + p.open_span_m * outward_dir
        T_touch = perpendicular(
            tcp_pose_for_closing_axis(right_xy, left_xy, touch_z, p.closing_axis, p.tool_yaw_deg)
        )
        T_hover = shift_base_z(T_touch, p.approach_height)
        comp = FingerCompensation(
            T_touch,
            start=p.start_pct,
            end=p.end_pct,
            speed=p.finger_speed,
            fixed=p.fixed_finger,
            closing_axis=ax_vec,
        )
        T_end = comp.pose_at(comp.duration)
        T_retreat = shift_base_z(T_end, p.lift_height)
        checks = [T_hover, T_touch] + [comp.pose_at(float(t)) for t in np.linspace(0.0, comp.duration, 11)] + [T_retreat]
        try:
            arm.validate_poses(checks)
            return T_hover, T_touch, comp
        except SafetyError as exc:
            last_err = exc
    assert last_err is not None
    raise last_err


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
    gripper=None,
    on_before_approach: ArmHook | None = None,
    on_at_grasp: ArmHook | None = None,
    place_xy: tuple[float, float] | None = None,
    on_at_place: ArmHook | None = None,
    go_only: bool = False,
) -> MoveResult:
    """Move Fairino arm to ``obj`` and optionally close (compensated scrape or top-down), lift, and place."""
    p = params or MoveParams()
    strat = choose_strategy(obj, p)
    res = MoveResult(label=obj.label, strategy=strat, T_grasp=np.eye(4))
    t0 = time.perf_counter()

    try:
        if strat == "scrape":
            T_hover, T_touch, comp = _plan_scrape_for_arm(arm, obj, p)
            res.T_grasp = T_touch
            if on_before_approach is not None:
                on_before_approach(arm, obj)
            elif gripper is not None and not arm.dry_run:
                gripper.set_speed(100.0)
                gripper.set_both(p.start_pct, p.start_pct)

            arm.move_to_pose(T_hover, linear=False, allow_flip=False)
            res.reached_phases.append("approach")

            arm.move_to_pose(T_touch, linear=True)
            if not arm.dry_run and p.settle_time > 0:
                time.sleep(p.settle_time)
            res.reached_phases.append("grasp_pose")

            if on_at_grasp is not None:
                on_at_grasp(arm, obj)
            if go_only:
                return res

            T_end = arm.stream_compensated_close(
                comp,
                gripper=gripper,
                period=p.servo_period,
                arm_lag=p.arm_lag,
                finger_delay=p.finger_delay,
            )
            res.reached_phases.append("close")

            T_lift = shift_base_z(T_end, p.lift_height)
            arm.move_to_pose(T_lift, linear=True)
            if not arm.dry_run and p.settle_time > 0:
                time.sleep(p.settle_time)
            res.reached_phases.append("lift")
            T_place_ref = T_end
        else:
            T_nominal = compute_grasp_pose(obj, p, grasp_offsets)
            T_grasp = _resolve_orientation(arm, T_nominal, p.approach_height, p.allow_flip)
            res.T_grasp = T_grasp
            T_approach = shift_base_z(T_grasp, p.approach_height)

            if on_before_approach is not None:
                on_before_approach(arm, obj)
            elif gripper is not None and not arm.dry_run:
                gripper.set_speed(100.0)
                gripper.set_both(p.start_pct, p.start_pct)

            arm.move_to_pose(T_approach, linear=False, allow_flip=False)
            res.reached_phases.append("approach")

            arm.move_to_pose(T_grasp, linear=True)
            if not arm.dry_run and p.settle_time > 0:
                time.sleep(p.settle_time)
            res.reached_phases.append("grasp_pose")

            if on_at_grasp is not None:
                on_at_grasp(arm, obj)
            elif gripper is not None and not arm.dry_run:
                gripper.set_speed(p.finger_speed)
                gripper.set_both(p.end_pct, p.end_pct)

            if go_only:
                return res

            T_lift = shift_base_z(T_grasp, p.lift_height)
            arm.move_to_pose(T_lift, linear=True)
            if not arm.dry_run and p.settle_time > 0:
                time.sleep(p.settle_time)
            res.reached_phases.append("lift")
            T_place_ref = T_grasp

        if place_xy is not None:
            px, py = float(place_xy[0]), float(place_xy[1])
            T_place_above = T_lift.copy()
            T_place_above[0, 3], T_place_above[1, 3] = px, py
            arm.move_to_pose(T_place_above, linear=False, allow_flip=False)
            res.reached_phases.append("move")

            T_place = T_place_ref.copy()
            T_place[0, 3], T_place[1, 3] = px, py
            T_place[2, 3] = max(T_place_ref[2, 3] + p.place_release_height, obj.table_z + p.table_clearance)
            arm.move_to_pose(T_place, linear=True)
            if not arm.dry_run and p.settle_time > 0:
                time.sleep(p.settle_time)
            res.reached_phases.append("place")

            if on_at_place is not None:
                on_at_place(arm, obj)
            elif gripper is not None and not arm.dry_run:
                gripper.set_speed(100.0)
                gripper.set_both(p.start_pct, p.start_pct)

            arm.move_to_pose(T_place_above, linear=True)
            res.reached_phases.append("retreat")
    except Exception as exc:
        res.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        res.duration_s = time.perf_counter() - t0
    return res
