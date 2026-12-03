"""Per-object hard-coded grasp & place strategies for the Fairino FR3 + Halberd two-finger gripper.

Flat objects (``bord``/``paper_plate``, ``onderlegger``/``onderleggertje``, ``serviette``/``paper_napkin``)
use a perpendicular-to-surface scrape grasp integrated with ``tasks/finger_compensation.py``:
  Pick:
    1. Move hand perpendicular to the table, hovering 5 cm above ``table_z``, with:
         - right finger placed ``right_finger_inset_m`` (4 cm) inside the object border,
         - left finger pointing outward from the center (open span from ``ParallelogramFinger`` ~8 cm).
       Round objects approach from the border point closest to the arm; serviette aligns along its
       short (width) axis on whichever side is closer to the arm.
    2. Open both fingers completely (0 %).
    3. Descend vertically (MoveL) until both fingertips touch ``table_z``.
    4. Close both fingers mirrored (0 -> 100 %) while streaming ``FingerCompensation`` poses via
       ``ServoCart`` so the right fingertip stays fixed on the table and the left scrapes inward.
    5. Lift straight up (MoveL) from the post-close TCP pose, keeping the hand perpendicular.

  Place / Drop:
    Because the object was pinched ``d = half_extent - right_finger_inset_m`` from its center and
    sticks out by ``d`` in the direction of the right finger (``closing_dir``):
    1. Compute closed TCP XY = ``target_center_xy - d * target_closing_dir`` (rotating the wrist
       for ``serviette`` so its long axis matches ``target_yaw``).
    2. MoveJ above ``place_tcp_xy`` (hand perpendicular, rotated to ``target_closing_dir``).
    3. MoveL vertically down to ``closed_table_z + release_clearance_m`` (5 mm clears the 2.7 mm
       mid-opening finger arc so opening never scrapes the table).
    4. Open both fingers completely (0 %) to release, then MoveL straight up.

``lid`` and ``cup``/``coffee_cup`` (parallel-to-surface grasp) are placeholders to be implemented later.

Run from the repo root:
    uv run python -m tasks.hard_code_per_object --object bord --xy 0.09 -0.49 --table-z -0.0702 --dry-run
    uv run python -m tasks.hard_code_per_object --camera zed --object bord --hover-mm 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from tasks.finger_compensation import FingerCompensation, ParallelogramFinger

# ---------------------------------------------------------------------------
# Measured object dimensions (cm -> m)
# ---------------------------------------------------------------------------
CM = 0.01

ONDERLEGGER_DIAMETER_M = 18.8 * CM
BORD_DIAMETER_M = 18.1 * CM
CUP_DIAMETER_BOTTOM_M = 4.7 * CM
CUP_DIAMETER_TOP_M = 7.0 * CM
LID_DIAMETER_M = 7.5 * CM
SERVIETTE_LENGTH_M = 19.7 * CM
SERVIETTE_WIDTH_M = 10.3 * CM

# Fairino workspace default (covers touch2 at x=+0.093, y=-0.487 and real Fairino readings)
DEFAULT_FAIRINO_WORKSPACE: tuple[tuple[float, float], tuple[float, float]] = ((-0.8, 0.8), (-1.0, 0.8))

# Accept both Dutch shorthand names and vision.api.LABELS
LABEL_ALIASES: dict[str, str] = {
    "bord": "paper_plate",
    "paper_plate": "paper_plate",
    "onderlegger": "onderleggertje",
    "onderleggertje": "onderleggertje",
    "serviette": "paper_napkin",
    "paper_napkin": "paper_napkin",
    "cup": "coffee_cup",
    "coffee_cup": "coffee_cup",
    "lid": "lid",
}

ROUND_SCRAPE_DIAMETERS_M: dict[str, float] = {
    "paper_plate": BORD_DIAMETER_M,
    "onderleggertje": ONDERLEGGER_DIAMETER_M,
}

SUPPORTED_SCRAPE_LABELS: tuple[str, ...] = ("paper_plate", "onderleggertje", "paper_napkin")

# Tool-frame unit vector pointing from LEFT finger -> RIGHT finger (matches scripts/fairino_finger_close.py)
CLOSING_AXES: dict[str, tuple[float, float, float]] = {
    "y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
}

# Rotation from desired left->right world angle to TCP +y axis (given TCP +z = [0, 0, -1])
_CLOSING_AXIS_TO_Y_OFFSET: dict[str, float] = {
    "y": 0.0,
    "-y": np.pi,
    "x": -np.pi / 2,
    "-x": np.pi / 2,
}


def default_open_span_m(finger: ParallelogramFinger | None = None) -> float:
    """Full opening distance between left and right fingertips at 0 % [m] (~0.080 m)."""
    f = finger or ParallelogramFinger()
    return 2.0 * float(f.tip(0.0)[0])


def closed_z_offset_m(finger: ParallelogramFinger | None = None, start_pct: float = 0.0, end_pct: float = 100.0) -> float:
    """How much higher the TCP must be at ``end_pct`` (closed) than ``start_pct`` (open) for the same tip height.

    Positive (~+0.0158 m): closed fingertips reach further down than open ones, so the closed TCP
    sits ~15.8 mm higher than ``table_z`` when the fingertips touch the table.
    """
    f = finger or ParallelogramFinger()
    _, down_start = f.tip(start_pct)
    _, down_end = f.tip(end_pct)
    return float(down_end - down_start)


def canonical_label(label: str) -> str:
    """Normalize Dutch or English object labels to canonical vision.api labels."""
    key = label.strip().lower()
    if key not in LABEL_ALIASES:
        raise ValueError(f"Unknown object label {label!r}. Expected one of {sorted(LABEL_ALIASES)}.")
    return LABEL_ALIASES[key]


def object_half_extent_m(label: str) -> float:
    """Distance from object center to the grasped border [m] (radius for round, width/2 for serviette)."""
    canon = canonical_label(label)
    if canon in ROUND_SCRAPE_DIAMETERS_M:
        return 0.5 * ROUND_SCRAPE_DIAMETERS_M[canon]
    if canon == "paper_napkin":
        return 0.5 * SERVIETTE_WIDTH_M
    if canon in ("lid", "coffee_cup"):
        raise NotImplementedError(f"Parallel-to-surface grasp/place for {canon!r} is not implemented yet.")
    raise ValueError(f"Unsupported object label: {canon!r}")


@dataclass(frozen=True)
class ScrapeGraspConfig:
    """Geometry, timing, and motion parameters for the perpendicular-to-surface scrape grasp & place.

    Defaults for ``closing_axis``, ``finger_speed``, ``finger_delay``, ``arm_lag``, ``period``,
    and ``linear_speed`` match the hardware-verified values in ``scripts/fairino_finger_close.py``.
    """

    right_finger_inset_m: float = 4.0 * CM  # right finger placed this far INSIDE the object border
    open_finger_span_m: float = field(default_factory=default_open_span_m)  # ~8.0 cm from firmware calib
    hover_height_m: float = 5.0 * CM        # hover height above touch_z before descending
    lift_height_m: float = 10.0 * CM        # vertical lift distance after closing / before placing
    release_clearance_m: float = 0.5 * CM   # 5 mm above table on release (clears 2.7 mm mid-open finger dip)
    surface_z_offset_m: float = 0.0         # extra z offset above table_z (e.g. 0.020 for 20 mm hover test)
    tcp_to_fingertip_z_m: float = 0.0       # vertical distance from TCP to fingertips (0 if TCP is at tips)
    # Verified 2026-12-03 15:17 on the real arm (see scripts/fairino_finger_close.py --closing-axis)
    closing_axis: str = "-x"
    finger_start_pct: float = 0.0           # 0 % = fully open
    finger_end_pct: float = 100.0           # 100 % = fully closed
    finger_speed: float = 150.0             # %/s (0.67 s full close)
    finger_delay: float = 0.01              # s between BLE command and finger motion
    arm_lag: float = 0.085                  # s arm lags behind ServoCart stream (measured 84-88 ms)
    period: float = 0.008                   # s ServoCart streaming period (0.001..0.016)
    finger: ParallelogramFinger = field(default_factory=ParallelogramFinger)
    joint_speed: float = 0.3                # rad/s for move_to_joint_configuration (MoveJ)
    linear_speed: float = 0.02              # m/s for vertical descend / lift (MoveL)
    move_timeout_s: float = 60.0            # seconds per arm motion


@dataclass(frozen=True)
class ScrapeGraspPlan:
    """Planned fingertip positions, 4x4 TCP poses, and FingerCompensation trajectory (base frame, m)."""

    label: str
    center_xy: np.ndarray        # (2,) object center in robot base frame [m]
    table_z: float               # table surface height [m]
    outward_dir: np.ndarray      # (2,) unit vector from center toward border (right -> left finger)
    closing_dir: np.ndarray      # (2,) unit vector from left -> right finger (= -outward_dir, toward center)
    center_offset_m: float       # distance from closed pinch point to object center along +closing_dir [m]
    right_finger_xy: np.ndarray  # (2,) target right fingertip XY [m]
    left_finger_xy: np.ndarray   # (2,) target left fingertip XY [m]
    T_hover: np.ndarray          # (4, 4) TCP pose hovering above touch_z
    T_touch: np.ndarray          # (4, 4) TCP pose with fingertips at touch_z
    T_lift: np.ndarray           # (4, 4) TCP pose lifted vertically from post-close pose
    comp: FingerCompensation     # mirrored-close arm compensation trajectory starting at T_touch


@dataclass(frozen=True)
class PlacePlan:
    """Planned poses to bring a held object to a target center (+ optional yaw) and release it."""

    label: str
    target_center_xy: np.ndarray  # (2,) desired object center on the table [m]
    table_z: float                # base table surface z [m]
    closing_dir: np.ndarray       # (2,) world direction left -> right finger (object sticks out this way)
    center_offset_m: float        # distance from closed pinch point to object center along +closing_dir [m]
    place_tcp_xy: np.ndarray      # (2,) closed TCP XY that puts the object center at target_center_xy [m]
    T_above: np.ndarray           # (4, 4) TCP pose hovering above place_tcp_xy (rotated to target orientation)
    T_release: np.ndarray         # (4, 4) TCP pose just above surface where fingers open to release
    T_retreat: np.ndarray         # (4, 4) TCP pose straight up after opening


def tcp_pose_from_closing_dir(
    tcp_xy: np.ndarray,
    closing_dir: np.ndarray,
    tcp_z: float,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> np.ndarray:
    """Build a 4x4 top-down TCP pose (hand perpendicular to table) from TCP XY, Z, and ``closing_dir``.

    ``closing_dir`` is the desired world XY direction pointing from LEFT finger -> RIGHT finger,
    aligned with ``cfg.closing_axis`` in the tool frame.
    """
    if cfg.closing_axis not in _CLOSING_AXIS_TO_Y_OFFSET:
        raise ValueError(f"closing_axis must be one of {tuple(_CLOSING_AXIS_TO_Y_OFFSET)}, got {cfg.closing_axis!r}")

    c_xy = np.asarray(tcp_xy, dtype=float).reshape(2)
    d = np.asarray(closing_dir, dtype=float).reshape(2)
    norm = float(np.linalg.norm(d))
    if norm < 1e-6:
        raise ValueError("closing_dir must be a non-zero 2D vector")
    d = d / norm

    yaw_y = float(np.arctan2(d[1], d[0])) + _CLOSING_AXIS_TO_Y_OFFSET[cfg.closing_axis]
    y_axis = np.array([np.cos(yaw_y), np.sin(yaw_y), 0.0], dtype=float)
    z_axis = np.array([0.0, 0.0, -1.0], dtype=float)
    x_axis = np.cross(y_axis, z_axis)  # right-handed: det([x, y, z]) == +1

    T = np.eye(4, dtype=float)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = [c_xy[0], c_xy[1], float(tcp_z)]
    return T


def tcp_pose_from_fingers(
    right_finger_xy: np.ndarray,
    left_finger_xy: np.ndarray,
    tip_z: float,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> np.ndarray:
    """Compute a 4x4 top-down TCP pose (hand perpendicular to table) from desired left/right fingertip XY.

    Convention (matches ``scripts/fairino_finger_close.py --closing-axis``):
      - TCP +z points straight down ``[0, 0, -1]`` (perpendicular to the table surface).
      - ``cfg.closing_axis`` (``"y"``, ``"-y"``, ``"x"``, ``"-x"``) in the tool frame points from
        ``left_finger_xy`` toward ``right_finger_xy``.
      - TCP origin sits at the midpoint of the two fingertips, ``cfg.tcp_to_fingertip_z_m`` above ``tip_z``.
    """
    r_xy = np.asarray(right_finger_xy, dtype=float).reshape(2)
    l_xy = np.asarray(left_finger_xy, dtype=float).reshape(2)
    left_to_right = r_xy - l_xy
    if float(np.linalg.norm(left_to_right)) < 1e-6:
        raise ValueError("right_finger_xy and left_finger_xy must be distinct points")
    mid_xy = 0.5 * (r_xy + l_xy)
    return tcp_pose_from_closing_dir(mid_xy, left_to_right, float(tip_z) + cfg.tcp_to_fingertip_z_m, cfg)


def _choose_round_outward_dir(center_xy: np.ndarray, arm_xy: np.ndarray | None) -> np.ndarray:
    """Pick the border direction closest to the current arm XY (defaults to robot -x if unavailable)."""
    if arm_xy is not None:
        vec = np.asarray(arm_xy, dtype=float).reshape(2) - center_xy
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            return vec / norm
    return np.array([-1.0, 0.0], dtype=float)


def _choose_short_axis_outward_dir(
    center_xy: np.ndarray,
    long_axis_yaw: float,
    arm_xy: np.ndarray | None,
) -> np.ndarray:
    """Pick the outward unit vector along the short (width) axis closest to ``arm_xy``."""
    # vision.api.SeenObject.yaw is the long axis; short axis is perpendicular (+pi/2).
    short_dir = np.array([-np.sin(long_axis_yaw), np.cos(long_axis_yaw)], dtype=float)
    if arm_xy is not None:
        to_arm = np.asarray(arm_xy, dtype=float).reshape(2) - center_xy
        if float(np.dot(short_dir, to_arm)) < 0.0:
            short_dir = -short_dir
    return short_dir


def plan_scrape_grasp(
    label: str,
    center_xy,
    table_z: float,
    yaw: float | None = None,
    arm_xy=None,
    stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> ScrapeGraspPlan:
    """Plan hover, touch, compensated-close, and lift poses for a detected object in robot base frame."""
    canon = canonical_label(label)
    c_xy = np.asarray(center_xy, dtype=float).reshape(2)
    a_xy = None if arm_xy is None else np.asarray(arm_xy, dtype=float).reshape(2)
    half_extent = object_half_extent_m(canon)

    if canon in ROUND_SCRAPE_DIAMETERS_M:
        outward_dir = _choose_round_outward_dir(c_xy, a_xy)
    elif canon == "paper_napkin":
        if yaw is None:
            raise ValueError("serviette / paper_napkin requires `yaw` (orientation of its long side in radians)")
        outward_dir = _choose_short_axis_outward_dir(c_xy, float(yaw), a_xy)
    else:
        raise ValueError(f"Unsupported object label: {canon!r}")

    # Right finger sits `right_finger_inset_m` inside the border; left finger is `open_finger_span_m`
    # further outward along `outward_dir` (outside the object border).
    center_offset_m = half_extent - cfg.right_finger_inset_m
    closing_dir = -outward_dir  # left -> right finger (direction the object sticks out from closed pinch)
    right_finger_xy = c_xy + center_offset_m * outward_dir
    left_finger_xy = right_finger_xy + cfg.open_finger_span_m * outward_dir

    touch_z = float(table_z) + cfg.surface_z_offset_m + float(stack_z_m)
    T_hover = tcp_pose_from_fingers(right_finger_xy, left_finger_xy, touch_z + cfg.hover_height_m, cfg)
    T_touch = tcp_pose_from_fingers(right_finger_xy, left_finger_xy, touch_z, cfg)

    comp = FingerCompensation(
        T_touch,
        start=cfg.finger_start_pct,
        end=cfg.finger_end_pct,
        speed=cfg.finger_speed,
        fixed="right",
        finger=cfg.finger,
        closing_axis=CLOSING_AXES[cfg.closing_axis],
    )
    T_lift = comp.pose_at(comp.duration).copy()
    T_lift[2, 3] += cfg.lift_height_m

    return ScrapeGraspPlan(
        label=canon,
        center_xy=c_xy,
        table_z=float(table_z),
        outward_dir=outward_dir,
        closing_dir=closing_dir,
        center_offset_m=center_offset_m,
        right_finger_xy=right_finger_xy,
        left_finger_xy=left_finger_xy,
        T_hover=T_hover,
        T_touch=T_touch,
        T_lift=T_lift,
        comp=comp,
    )


def plan_place_object(
    label: str,
    target_center_xy,
    table_z: float,
    target_yaw: float | None = None,
    current_closing_dir=None,
    stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> PlacePlan:
    """Plan poses to bring an already-grasped object to ``target_center_xy`` (+ ``target_yaw``) and drop it.

    Because the scrape grasp pinches the object at ``center_offset_m = half_extent - right_finger_inset_m``
    from its center, and the object sticks out by ``center_offset_m`` along ``closing_dir`` (the
    direction of the right finger), placing the closed TCP at:

        place_tcp_xy = target_center_xy - center_offset_m * closing_dir

    lands the object's center right on ``target_center_xy``.
    """
    canon = canonical_label(label)
    t_xy = np.asarray(target_center_xy, dtype=float).reshape(2)
    half_extent = object_half_extent_m(canon)
    center_offset_m = half_extent - cfg.right_finger_inset_m

    cur_dir = None
    if current_closing_dir is not None:
        v = np.asarray(current_closing_dir, dtype=float).reshape(2)
        if float(np.linalg.norm(v)) > 1e-6:
            cur_dir = v / float(np.linalg.norm(v))

    if canon == "paper_napkin":
        if target_yaw is None:
            # Keep current orientation if caller didn't ask to re-orient the serviette
            closing_dir = cur_dir if cur_dir is not None else np.array([1.0, 0.0], dtype=float)
        else:
            # Serviette was grasped along its short axis (perpendicular to long axis `target_yaw`).
            # Rotate wrist so closing_dir is perpendicular to `target_yaw`; pick sign closest to cur_dir.
            cand = np.array([-np.sin(float(target_yaw)), np.cos(float(target_yaw))], dtype=float)
            if cur_dir is not None and float(np.dot(cand, cur_dir)) < 0.0:
                cand = -cand
            closing_dir = cand
    else:
        # Round objects (bord, onderlegger): keep the wrist orientation from the grasp (no wasted spin).
        closing_dir = cur_dir if cur_dir is not None else np.array([1.0, 0.0], dtype=float)

    place_tcp_xy = t_xy - center_offset_m * closing_dir

    # When closed (100 %), the fingertips reach ~15.8 mm further down than when open (0 %), so the
    # closed TCP sits `closed_z_offset` higher than `table_z`. Adding `release_clearance_m` (5 mm)
    # ensures the fingertips clear the 2.7 mm mid-opening dip without touching the table when opening.
    dz_closed = closed_z_offset_m(cfg.finger, cfg.finger_start_pct, cfg.finger_end_pct)
    release_tcp_z = (
        float(table_z)
        + cfg.surface_z_offset_m
        + float(stack_z_m)
        + cfg.tcp_to_fingertip_z_m
        + dz_closed
        + cfg.release_clearance_m
    )

    T_above = tcp_pose_from_closing_dir(place_tcp_xy, closing_dir, release_tcp_z + cfg.lift_height_m, cfg)
    T_release = tcp_pose_from_closing_dir(place_tcp_xy, closing_dir, release_tcp_z, cfg)
    T_retreat = tcp_pose_from_closing_dir(place_tcp_xy, closing_dir, release_tcp_z + cfg.lift_height_m, cfg)

    return PlacePlan(
        label=canon,
        target_center_xy=t_xy,
        table_z=float(table_z),
        closing_dir=closing_dir,
        center_offset_m=center_offset_m,
        place_tcp_xy=place_tcp_xy,
        T_above=T_above,
        T_release=T_release,
        T_retreat=T_retreat,
    )


def plan_from_seen_object(
    obj,
    arm_xy=None,
    stack_z_m: float = 0.0,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> ScrapeGraspPlan:
    """Plan a scrape grasp directly from a ``vision.api.SeenObject``."""
    return plan_scrape_grasp(
        label=obj.label,
        center_xy=obj.position[:2],
        table_z=obj.table_z,
        yaw=obj.yaw,
        arm_xy=arm_xy,
        stack_z_m=stack_z_m,
        cfg=cfg,
    )


def _ik_seed(robot) -> np.ndarray:
    """Prefer poses/touch2.json (known-good top-down Fairino pose) as IK seed; else current joints."""
    touch2 = Path(__file__).resolve().parents[1] / "poses" / "touch2.json"
    if touch2.exists():
        try:
            return np.radians(json.loads(touch2.read_text())["joints_deg"][0])
        except Exception:
            pass
    return robot.get_joint_configuration()


def check_plan_reachability(robot, plan: ScrapeGraspPlan) -> tuple[np.ndarray | None, list[str]]:
    """Verify IK + joint soft limits for hover, the full compensated close, and lift (read-only).

    Returns ``(q_hover, problems)``. Mirrors the reachability check in ``scripts/fairino_finger_close.py``.
    """
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fairino_teach import limit_problems, soft_limits

    problems: list[str] = []
    q_now = robot.get_joint_configuration()
    q_seed = _ik_seed(robot)
    limits = soft_limits(robot.robot)
    if limits is None:
        problems.append("could not read the joint soft limits")

    q = q_hover = robot.inverse_kinematics(plan.T_hover, q_seed)
    if q_hover is None:
        q = q_hover = robot.inverse_kinematics(plan.T_hover, q_now)
    checks = (
        [("hover", plan.T_hover)]
        + [(f"close t={t:.2f}s", plan.comp.pose_at(t)) for t in np.linspace(0.0, plan.comp.duration, 11)]
        + [("lift", plan.T_lift)]
    )
    for name, T in checks:
        q = robot.inverse_kinematics(T, q if q is not None else q_seed)
        if q is None:
            problems.append(f"{name}: no IK solution")
        elif limits:
            problems += [f"{name}: {p}" for p in limit_problems(np.degrees(q), limits)]
    return q_hover, problems


def check_place_reachability(robot, place_plan: PlacePlan) -> tuple[np.ndarray | None, list[str]]:
    """Verify IK + joint soft limits for place above, release, and retreat (read-only)."""
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fairino_teach import limit_problems, soft_limits

    problems: list[str] = []
    q_now = robot.get_joint_configuration()
    q_seed = _ik_seed(robot)
    limits = soft_limits(robot.robot)
    if limits is None:
        problems.append("could not read the joint soft limits")

    q = q_above = robot.inverse_kinematics(place_plan.T_above, q_now)
    if q_above is None:
        q = q_above = robot.inverse_kinematics(place_plan.T_above, q_seed)
    for name, T in [("place_above", place_plan.T_above), ("place_release", place_plan.T_release),
                    ("place_retreat", place_plan.T_retreat)]:
        q = robot.inverse_kinematics(T, q if q is not None else q_seed)
        if q is None:
            problems.append(f"{name}: no IK solution")
        elif limits:
            problems += [f"{name}: {p}" for p in limit_problems(np.degrees(q), limits)]
    return q_above, problems


def _wait_move(action, step_name: str, timeout_s: float) -> None:
    """Wait for an airo-robots AwaitableAction and raise if it did not succeed."""
    status = action.wait(timeout=timeout_s)
    ok = getattr(status, "name", status) == "SUCCEEDED"
    if not ok:
        raise RuntimeError(f"Arm move {step_name!r} did not succeed (status={status!r})")


def _check_sdk(err, what: str) -> None:
    if err not in (0, None):
        raise RuntimeError(f"{what} returned error code {err}")


def _move_to_pose_via_ik(robot, T: np.ndarray, step_name: str, cfg: ScrapeGraspConfig, q_target=None) -> None:
    """MoveJ to TCP pose ``T`` using Fairino-verified ``inverse_kinematics`` + ``move_to_joint_configuration``."""
    if q_target is None and hasattr(robot, "inverse_kinematics") and hasattr(robot, "move_to_joint_configuration"):
        q_target = robot.inverse_kinematics(T, _ik_seed(robot))
        if q_target is None:
            q_target = robot.inverse_kinematics(T, robot.get_joint_configuration())
        if q_target is None:
            raise RuntimeError(f"No IK solution for {step_name!r}")
    if q_target is not None:
        _wait_move(robot.move_to_joint_configuration(q_target, joint_speed=cfg.joint_speed), step_name, cfg.move_timeout_s)
    else:
        _wait_move(robot.move_to_tcp_pose(T, joint_speed=cfg.joint_speed), step_name, cfg.move_timeout_s)


def compensated_close(
    robot,
    gripper,
    plan: ScrapeGraspPlan,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> list[tuple]:
    """Close both fingers mirrored while streaming ``plan.comp`` via Fairino ``ServoCart``.

    Uses the exact timing logic from ``scripts/fairino_finger_close.py:stream`` so the right
    fingertip stays fixed on the table and the left fingertip scrapes inward along the table.
    Returns the timestamped log rows ``(t, planned_pct, left_pct, right_pct, cmd_xyz_mm, tcp_xyz_mm)``.
    """
    comp = plan.comp
    sdk = robot.robot
    to_fairino = robot._convert_homogeneous_pose_to_fairino_pose  # [x, y, z, rx, ry, rz] mm / deg

    # Guard: make sure the arm actually reached T_touch before streaming ServoCart
    off_mm = float(np.linalg.norm(np.asarray(robot.get_tcp_pose(), float)[:3, 3] - comp.T_start[:3, 3]) * 1000.0)
    if off_mm > 1.0:
        raise RuntimeError(f"Arm is {off_mm:.1f} mm from T_touch before streaming: aborting close")

    if gripper is not None:
        gripper.set_speed(cfg.finger_speed)

    send_at = max(0.0, cfg.arm_lag - cfg.finger_delay)
    shift = max(0.0, cfg.finger_delay - cfg.arm_lag)
    log: list[tuple] = []

    _check_sdk(sdk.ServoMoveStart(), "ServoMoveStart")
    try:
        sent = False
        t0 = tick = time.perf_counter()
        end = send_at + comp.duration + shift + cfg.arm_lag + 0.3
        while (t := time.perf_counter() - t0) < end:
            if not sent and t >= send_at:
                if gripper is not None:
                    gripper.set_both(comp.end, comp.end, wait=False)
                sent = True
            T = comp.pose_at(t - shift)
            _check_sdk(sdk.ServoCart(0, to_fairino(T).tolist(), [0.0] * 4, cmdT=cfg.period), "ServoCart")
            tcp = getattr(sdk.robot_state_pkg, "tl_cur_pos", None)
            tcp_xyz = [float(v) for v in tcp[:3]] if tcp is not None else [float("nan")] * 3
            pf = float(comp.pct_at(t - send_at - cfg.finger_delay))
            left_pct = float(gripper.left) if gripper is not None else float("nan")
            right_pct = float(gripper.right) if gripper is not None else float("nan")
            log.append((t, pf, left_pct, right_pct, *(T[:3, 3] * 1000.0), *tcp_xyz))
            tick += cfg.period
            time.sleep(max(0.0, tick - time.perf_counter()))
    finally:
        sdk.ServoMoveEnd()

    if gripper is not None:
        deadline = time.monotonic() + 2.0
        while max(abs(gripper.left - comp.end), abs(gripper.right - comp.end)) > 1.0 and time.monotonic() < deadline:
            time.sleep(0.02)

    return log


def execute_scrape_grasp(
    robot,
    plan: ScrapeGraspPlan,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    q_hover: np.ndarray | None = None,
) -> list[tuple]:
    """Execute a planned scrape grasp on a Fairino arm (+ optional HalberdFingers gripper).

    Returns the ServoCart close log (empty if a custom ``close_fn`` was used).
    """
    # 1. Move hand perpendicular to surface, hovering above the touch pose.
    _move_to_pose_via_ik(robot, plan.T_hover, "hover", cfg, q_target=q_hover)

    # 2. Open both fingers completely before descending.
    if gripper is not None:
        gripper.set_speed(100)
        gripper.set_both(plan.comp.start, plan.comp.start)

    # 3. Descend vertically until both fingertips touch the table surface (touch_z).
    _wait_move(
        robot.move_linear_to_tcp_pose(plan.T_touch, linear_speed=cfg.linear_speed),
        "touch_surface",
        cfg.move_timeout_s,
    )
    time.sleep(0.3)

    # 4. Mirrored close with arm compensation so the right fingertip stays fixed on the table.
    log: list[tuple] = []
    if close_fn is not None:
        close_fn(robot, gripper, plan)
    else:
        log = compensated_close(robot, gripper, plan, cfg)

    # 5. Lift straight up from the post-close pose, keeping the hand perpendicular to the surface.
    T_after_close = np.asarray(robot.get_tcp_pose(), dtype=float)
    T_lift = plan.T_touch.copy()
    T_lift[:2, 3] = T_after_close[:2, 3]
    T_lift[2, 3] = T_after_close[2, 3] + cfg.lift_height_m
    _wait_move(
        robot.move_linear_to_tcp_pose(T_lift, linear_speed=cfg.linear_speed),
        "lift",
        cfg.move_timeout_s,
    )
    return log


def execute_place_object(
    robot,
    place_plan: PlacePlan,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    q_above: np.ndarray | None = None,
) -> None:
    """Bring the currently held object above ``target_center_xy``, lower it, open to release, and retreat."""
    # 1. Move above the drop point (rotating wrist cleanly in the air if needed, e.g. serviette).
    _move_to_pose_via_ik(robot, place_plan.T_above, "place_above", cfg, q_target=q_above)

    # 2. Descend vertically to just above the surface.
    _wait_move(
        robot.move_linear_to_tcp_pose(place_plan.T_release, linear_speed=cfg.linear_speed),
        "place_release",
        cfg.move_timeout_s,
    )

    # 3. Open both fingers to release the object (tips rise as they open, clearing the table).
    if gripper is not None:
        gripper.set_speed(100)
        gripper.set_both(cfg.finger_start_pct, cfg.finger_start_pct)

    # 4. Retreat straight up.
    _wait_move(
        robot.move_linear_to_tcp_pose(place_plan.T_retreat, linear_speed=cfg.linear_speed),
        "place_retreat",
        cfg.move_timeout_s,
    )


def pick_object(
    robot,
    obj_or_label,
    center_xy=None,
    table_z: float | None = None,
    yaw: float | None = None,
    stack_z_m: float = 0.0,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
) -> ScrapeGraspPlan:
    """Read current arm XY, plan the per-object scrape grasp, and execute it."""
    arm_xy = np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
    if isinstance(obj_or_label, str):
        if center_xy is None or table_z is None:
            raise ValueError("center_xy and table_z are required when passing a label string")
        plan = plan_scrape_grasp(
            obj_or_label, center_xy, table_z, yaw=yaw, arm_xy=arm_xy, stack_z_m=stack_z_m, cfg=cfg
        )
    else:
        plan = plan_from_seen_object(obj_or_label, arm_xy=arm_xy, stack_z_m=stack_z_m, cfg=cfg)

    execute_scrape_grasp(robot, plan, gripper=gripper, cfg=cfg, close_fn=close_fn)
    return plan


def place_object(
    robot,
    label: str,
    target_center_xy,
    table_z: float,
    target_yaw: float | None = None,
    current_closing_dir=None,
    stack_z_m: float = 0.0,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> PlacePlan:
    """Plan and execute placing an already-held object at ``target_center_xy`` (+ optional ``target_yaw``)."""
    place_plan = plan_place_object(
        label,
        target_center_xy,
        table_z,
        target_yaw=target_yaw,
        current_closing_dir=current_closing_dir,
        stack_z_m=stack_z_m,
        cfg=cfg,
    )
    execute_place_object(robot, place_plan, gripper=gripper, cfg=cfg)
    return place_plan


def pick_and_place_object(
    robot,
    label: str,
    pick_center_xy,
    place_center_xy,
    table_z: float,
    pick_yaw: float | None = None,
    place_yaw: float | None = None,
    pick_stack_z_m: float = 0.0,
    place_stack_z_m: float = 0.0,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
) -> tuple[ScrapeGraspPlan, PlacePlan]:
    """Pick an object from ``pick_center_xy`` and drop it cleanly at ``place_center_xy``."""
    grasp_plan = pick_object(
        robot,
        label,
        center_xy=pick_center_xy,
        table_z=table_z,
        yaw=pick_yaw,
        stack_z_m=pick_stack_z_m,
        gripper=gripper,
        cfg=cfg,
        close_fn=close_fn,
    )
    drop_plan = place_object(
        robot,
        label,
        target_center_xy=place_center_xy,
        table_z=table_z,
        target_yaw=place_yaw,
        current_closing_dir=grasp_plan.closing_dir,
        stack_z_m=place_stack_z_m,
        gripper=gripper,
        cfg=cfg,
    )
    return grasp_plan, drop_plan


def print_plan(plan: ScrapeGraspPlan, cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> None:
    """Human-readable summary of a ScrapeGraspPlan including the FingerCompensation profile."""
    ts = np.linspace(0.0, plan.comp.duration, 401)
    off_mm = plan.comp.offset_at(ts) * 1000.0
    side = plan.comp.sideways_dir
    print(f"Object:       {plan.label}")
    print(f"Center XY:    {np.round(plan.center_xy, 4)} m   (table_z={plan.table_z:.4f} m)")
    print(f"Outward dir:  {np.round(plan.outward_dir, 4)}   (closing_axis={cfg.closing_axis})")
    print(f"Right finger: {np.round(plan.right_finger_xy, 4)} m   (fixed on table)")
    print(f"Left finger:  {np.round(plan.left_finger_xy, 4)} m   (scrapes inward)")
    print(f"TCP hover:    {np.round(plan.T_hover[:3, 3] * 1000, 1)} mm")
    print(f"TCP touch:    {np.round(plan.T_touch[:3, 3] * 1000, 1)} mm")
    print(f"Close comp:   {np.linalg.norm(off_mm[-1, :2]):.1f} mm sideways along "
          f"[{side[0]:+.2f} {side[1]:+.2f} {side[2]:+.2f}], "
          f"rises max {off_mm[:, 2].max():.1f} mm, ends {off_mm[-1, 2]:+.1f} mm "
          f"({plan.comp.duration:.2f} s at {plan.comp.speed:g} %/s)")
    print(f"TCP lift:     {np.round(plan.T_lift[:3, 3] * 1000, 1)} mm")


def print_place_plan(place_plan: PlacePlan) -> None:
    """Human-readable summary of a PlacePlan."""
    print(f"Place {place_plan.label}:")
    print(f"  Target center: {np.round(place_plan.target_center_xy, 4)} m  (offset {place_plan.center_offset_m * 100:.2f} cm)")
    print(f"  Closing dir:   {np.round(place_plan.closing_dir, 4)}")
    print(f"  TCP above:     {np.round(place_plan.T_above[:3, 3] * 1000, 1)} mm")
    print(f"  TCP release:   {np.round(place_plan.T_release[:3, 3] * 1000, 1)} mm")


def _select_object(objs: list, want_label: str | None):
    if want_label:
        want = canonical_label(want_label)
        matches = [o for o in objs if canonical_label(o.label) == want]
    else:
        matches = [o for o in objs if canonical_label(o.label) in SUPPORTED_SCRAPE_LABELS]
    if not matches:
        seen = [f"{o.label} ({o.confidence:.2f})" for o in objs]
        raise RuntimeError(f"No matching graspable object found (filter={want_label!r}, camera saw={seen})")
    return matches[0]


def pick_from_camera(
    robot,
    locator,
    gripper=None,
    label: str | None = None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
) -> ScrapeGraspPlan:
    """Grab one live frame from ``vision.api.ObjectLocator``, select the target, and execute the grasp.

    Keep the arm parked out of the camera's view before calling this.
    """
    objs = locator.get_objects()
    target = _select_object(objs, label)
    return pick_object(robot, target, gripper=gripper, cfg=cfg, close_fn=close_fn)


def _print_detections(objs: list) -> None:
    print(f"Camera detected {len(objs)} object(s):")
    for i, o in enumerate(objs):
        x, y, z = o.position
        yaw_s = "round" if o.yaw is None else f"yaw={np.degrees(o.yaw):.0f}deg"
        relab = f"  (relabelled from {o.model_label})" if getattr(o, "relabelled", False) else ""
        print(f"  [{i}] {o.label:15s} conf={o.confidence:.2f}  pos=({x:.3f}, {y:.3f}, {z:.3f}) m  {yaw_s}{relab}")


def _load_target_from_args(args, arm_xy=None, cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> ScrapeGraspPlan:
    if args.camera:
        from vision.api import ObjectLocator

        seg_kw = {"conf": args.conf} if args.seg == "yoloe" else None
        x0, x1, y0, y1 = args.workspace
        with ObjectLocator(
            args.camera, calib=args.calib, seg=args.seg, seg_kw=seg_kw, workspace=((x0, x1), (y0, y1))
        ) as locator:
            objs = locator.get_objects()
        _print_detections(objs)
        obj = _select_object(objs, args.object)
        return plan_from_seen_object(obj, arm_xy=arm_xy, cfg=cfg)

    if args.from_json:
        from vision.api import load_json

        objs = load_json(args.from_json)
        _print_detections(objs)
        obj = _select_object(objs, args.object)
        return plan_from_seen_object(obj, arm_xy=arm_xy, cfg=cfg)

    if not args.object or args.xy is None:
        raise SystemExit("Provide --camera <spec>, --from-json <path>, or --object <name> --xy <x> <y>")
    yaw = None if args.yaw_deg is None else float(np.radians(args.yaw_deg))
    return plan_scrape_grasp(args.object, args.xy, args.table_z, yaw=yaw, arm_xy=arm_xy, cfg=cfg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--object", help="object label (bord/paper_plate, onderlegger/onderleggertje, serviette/paper_napkin)")
    p.add_argument("--xy", type=float, nargs=2, metavar=("X", "Y"), help="object center XY in robot base frame [m]")
    p.add_argument("--place-xy", type=float, nargs=2, metavar=("X", "Y"), default=None,
                   help="optional drop center XY in robot base frame [m]")
    p.add_argument("--place-yaw-deg", type=float, default=None, help="optional drop long-axis yaw [deg] (serviette)")
    p.add_argument("--table-z", type=float, default=0.0, help="table surface z [m] (default 0.0)")
    p.add_argument("--yaw-deg", type=float, default=None, help="long-axis yaw [deg] (required for serviette)")
    p.add_argument("--from-json", type=Path, default=None, help="load SeenObject from logs/objects.json")
    p.add_argument("--camera", default=None, help="live camera spec (e.g. 'zed' or 'zed:wendyos-hackathon-device-16.local')")
    p.add_argument("--calib", default=None, help="camera calibration file (default: vision/calib/table.json)")
    p.add_argument("--seg", default="yoloe", choices=("yoloe", "background"), help="vision segmenter (default yoloe)")
    p.add_argument("--conf", type=float, default=0.15, help="YOLOE confidence threshold (default 0.15)")
    p.add_argument("--workspace", type=float, nargs=4, default=[-0.8, 0.8, -1.0, 0.8], metavar=("X0", "X1", "Y0", "Y1"),
                   help="table XY bounds in Fairino base frame [m] (default: -0.8 0.8 -1.0 0.8)")
    p.add_argument("--dry-run", action="store_true", help="print the planned poses and exit without connecting")
    p.add_argument("--hover-mm", type=float, default=0.0,
                   help="extra mm above table_z for touch/release pose (first test on real arm: 20)")
    p.add_argument("--closing-axis", default="-x", choices=tuple(CLOSING_AXES),
                   help="tool-frame axis from left finger to right finger (default -x, verified 2026-12-03 15:17)")
    p.add_argument("--ip", default="192.168.58.2", help="Fairino controller IP (default 192.168.58.2)")
    p.add_argument("--sim", action="store_true", help="run on the simulated Fairino FR3")
    p.add_argument("--viewer", action="store_true", help="with --sim: show the MuJoCo viewer")
    p.add_argument("--no-gripper", action="store_true", help="skip connecting to the Halberd BLE gripper")
    p.add_argument("--gripper-name", default="MEGAGRIPPER", help="Halberd BLE name (default MEGAGRIPPER)")
    p.add_argument("--speed", type=int, default=30, help="Fairino global speed override %% (default 30, 1..100)")
    p.add_argument("--joint-speed", type=float, default=0.3, help="MoveJ speed [rad/s] (default 0.3)")
    p.add_argument("--linear-speed", type=float, default=0.02, help="MoveL speed [m/s] (default 0.02)")
    p.add_argument("--finger-speed", type=float, default=150.0, help="finger speed [%%/s] (default 150)")
    p.add_argument("--finger-delay", type=float, default=0.01, help="BLE + servo start delay [s] (default 0.01)")
    p.add_argument("--arm-lag", type=float, default=0.085, help="arm ServoCart lag [s] (default 0.085)")
    p.add_argument("--period", type=float, default=0.008, help="ServoCart period [s] (default 0.008)")
    args = p.parse_args()

    cfg = ScrapeGraspConfig(
        surface_z_offset_m=args.hover_mm / 1000.0,
        closing_axis=args.closing_axis,
        joint_speed=args.joint_speed,
        linear_speed=args.linear_speed,
        finger_speed=args.finger_speed,
        finger_delay=args.finger_delay,
        arm_lag=args.arm_lag,
        period=args.period,
    )

    if args.dry_run:
        plan = _load_target_from_args(args, arm_xy=None, cfg=cfg)
        print_plan(plan, cfg)
        if args.place_xy is not None:
            place_yaw = None if args.place_yaw_deg is None else float(np.radians(args.place_yaw_deg))
            drop = plan_place_object(
                plan.label, args.place_xy, plan.table_z,
                target_yaw=place_yaw, current_closing_dir=plan.closing_dir, cfg=cfg,
            )
            print()
            print_place_plan(drop)
        return

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fairino_check import confirm, connect, print_status, read_status
    from fairino_finger_close import armed, preflight, save_log

    with connect(args.ip, args.sim, args.viewer) as robot:
        sdk = robot.robot
        time.sleep(0.5)
        st = read_status(sdk)
        print_status(st)

        arm_xy = np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
        plan = _load_target_from_args(args, arm_xy=arm_xy, cfg=cfg)
        print()
        print_plan(plan, cfg)

        drop_plan = None
        if args.place_xy is not None:
            place_yaw = None if args.place_yaw_deg is None else float(np.radians(args.place_yaw_deg))
            drop_plan = plan_place_object(
                plan.label, args.place_xy, plan.table_z,
                target_yaw=place_yaw, current_closing_dir=plan.closing_dir, cfg=cfg,
            )
            print()
            print_place_plan(drop_plan)

        q_hover, issues = check_plan_reachability(robot, plan)
        q_place_above = None
        if drop_plan is not None:
            q_place_above, place_issues = check_place_reachability(robot, drop_plan)
            issues += place_issues
        issues += preflight(robot, st)
        if issues:
            print("\nNOT moving, because:")
            for issue in issues:
                print("  -", issue)
            return

        first_jump = float(np.degrees(np.abs(q_hover - robot.get_joint_configuration())).max()) if q_hover is not None else 0.0
        print(f"\nAbout to: set speed {args.speed}%, automatic mode, move above {plan.label} "
              f"(biggest joint change {first_jump:.0f} deg), open fingers,")
        print(f"descend to table_z{f' (+{args.hover_mm:g} mm hover)' if args.hover_mm else ''}, "
              f"compensated mirrored close, lift"
              + (", then bring and drop at --place-xy." if drop_plan else " straight up."))
        print("Area clear? E-stop in hand? Ctrl+C stops.")
        if not confirm(args):
            print("Aborted, nothing was sent.")
            return

        gripper = None
        log: list[tuple] = []
        try:
            if not args.no_gripper and not args.sim:
                from robot.halberd_gripper import HalberdFingers

                print(f"\nConnecting to gripper {args.gripper_name} (BLE scan ~5 s)...")
                gripper = HalberdFingers.connect(args.gripper_name)
                print(f"gripper {args.gripper_name}: left {gripper.left:.0f} %, right {gripper.right:.0f} %")

            close_fn = None
            if args.sim:
                def _sim_close(r, g, pl):
                    _wait_move(
                        r.move_linear_to_tcp_pose(pl.comp.pose_at(pl.comp.duration), linear_speed=cfg.linear_speed),
                        "sim_close",
                        cfg.move_timeout_s,
                    )
                close_fn = _sim_close

            with armed(sdk, args.speed, gripper):
                log = execute_scrape_grasp(robot, plan, gripper=gripper, cfg=cfg, close_fn=close_fn, q_hover=q_hover)
                if drop_plan is not None:
                    execute_place_object(robot, drop_plan, gripper=gripper, cfg=cfg, q_above=q_place_above)
            print("Done.")
        except KeyboardInterrupt:
            print("Stopped by Ctrl+C.")
        finally:
            if log:
                save_log(log, args)
            if gripper is not None:
                gripper.disconnect()


if __name__ == "__main__":
    main()
