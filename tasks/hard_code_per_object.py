"""Per-object hard-coded grasp strategies for the Fairino FR3 + Halberd two-finger gripper.

Flat objects (``bord``/``paper_plate``, ``onderlegger``/``onderleggertje``, ``serviette``/``paper_napkin``)
use a perpendicular-to-surface scrape grasp integrated with ``tasks/finger_compensation.py``:
  1. Move the hand perpendicular to the table, hovering 5 cm above ``table_z``, with:
       - right finger placed ``right_finger_inset_m`` (4 cm) inside the object border,
       - left finger pointing outward from the center (open span from ``ParallelogramFinger`` ~7.9 cm
         -> ~3.9 cm outside the border).
     For round objects (bord, onderlegger) the approach angle is chosen as the border point closest
     to the current arm position. For the rectangular serviette, both fingers align along the short
     (width) axis on whichever side is closest to the arm.
  2. Open both fingers completely (0 %).
  3. Descend vertically (MoveL) until both fingertips touch ``table_z`` (plus optional ``--hover-mm``).
  4. Close both fingers mirrored (0 -> 100 %) while streaming ``FingerCompensation`` poses via
     ``ServoCart`` so the right fingertip stays fixed on the table and the left fingertip scrapes
     along the table toward it.
  5. Lift straight up (MoveL) from the post-close TCP pose, keeping the hand perpendicular to the table.

``cup``/``coffee_cup`` uses a side grasp with the hand parallel to the table (``plan_cup_grasp``):
  hover ``CUP_STANDOFF_M`` in front of the cup -> open fingers -> move straight towards the cup ->
  ``HalberdFingers.grab_cup`` (50 %) -> lift. ``lid`` is still a placeholder.

Step helpers: ``move_to_hover``, ``open_fingers``, ``descend_to_table``, ``compensated_close``,
``approach_cup``, ``grab_cup``, ``lift``; flows: ``execute_scrape_grasp``, ``execute_cup_grasp``.

Run from the repo root:
    uv run python -m tasks.hard_code_per_object --object bord --xy 0.30 -0.40 --table-z 0.0 --dry-run
    uv run python -m tasks.hard_code_per_object --from-json logs/objects.json --hover-mm 20
    uv run python -m tasks.hard_code_per_object --camera zed --object bord --hover-mm 20
"""

from __future__ import annotations

import argparse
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
    """Full opening distance between left and right fingertips at 0 % [m] (~0.079 m)."""
    f = finger or ParallelogramFinger()
    return 2.0 * float(f.tip(0.0)[0])


def canonical_label(label: str) -> str:
    """Normalize Dutch or English object labels to canonical vision.api labels."""
    key = label.strip().lower()
    if key not in LABEL_ALIASES:
        raise ValueError(f"Unknown object label {label!r}. Expected one of {sorted(LABEL_ALIASES)}.")
    return LABEL_ALIASES[key]


@dataclass(frozen=True)
class ScrapeGraspConfig:
    """Geometry, timing, and motion parameters for the perpendicular-to-surface scrape grasp.

    Defaults for ``closing_axis``, ``finger_speed``, ``finger_delay``, ``arm_lag``, ``period``,
    and ``linear_speed`` match the hardware-verified values in ``scripts/fairino_finger_close.py``.
    """

    right_finger_inset_m: float = 4.0 * CM  # right finger placed this far INSIDE the object border
    open_finger_span_m: float = field(default_factory=default_open_span_m)  # ~7.9 cm from firmware calib
    hover_height_m: float = 5.0 * CM        # hover height above touch_z before descending
    lift_height_m: float = 10.0 * CM        # vertical lift distance after closing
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
    joint_speed: float = 0.3                # rad/s for move_to_tcp_pose / move_to_joint_configuration
    linear_speed: float = 0.02              # m/s for vertical descend / lift (MoveL)
    move_timeout_s: float = 60.0            # seconds per arm motion


@dataclass(frozen=True)
class ScrapeGraspPlan:
    """Planned fingertip positions, 4x4 TCP poses, and FingerCompensation trajectory (base frame, m)."""

    label: str
    center_xy: np.ndarray        # (2,) object center in robot base frame [m]
    table_z: float               # table surface height [m]
    outward_dir: np.ndarray      # (2,) unit vector from center toward border (right -> left finger)
    right_finger_xy: np.ndarray  # (2,) target right fingertip XY [m]
    left_finger_xy: np.ndarray   # (2,) target left fingertip XY [m]
    T_hover: np.ndarray          # (4, 4) TCP pose hovering above touch_z
    T_touch: np.ndarray          # (4, 4) TCP pose with fingertips at touch_z
    T_lift: np.ndarray           # (4, 4) TCP pose lifted vertically from post-close pose
    comp: FingerCompensation     # mirrored-close arm compensation trajectory starting at T_touch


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
    if cfg.closing_axis not in _CLOSING_AXIS_TO_Y_OFFSET:
        raise ValueError(f"closing_axis must be one of {tuple(_CLOSING_AXIS_TO_Y_OFFSET)}, got {cfg.closing_axis!r}")

    r_xy = np.asarray(right_finger_xy, dtype=float).reshape(2)
    l_xy = np.asarray(left_finger_xy, dtype=float).reshape(2)
    left_to_right = r_xy - l_xy
    span = float(np.linalg.norm(left_to_right))
    if span < 1e-6:
        raise ValueError("right_finger_xy and left_finger_xy must be distinct points")

    yaw_y = float(np.arctan2(left_to_right[1], left_to_right[0])) + _CLOSING_AXIS_TO_Y_OFFSET[cfg.closing_axis]
    y_axis = np.array([np.cos(yaw_y), np.sin(yaw_y), 0.0], dtype=float)
    z_axis = np.array([0.0, 0.0, -1.0], dtype=float)
    x_axis = np.cross(y_axis, z_axis)  # right-handed: det([x, y, z]) == +1

    mid_xy = 0.5 * (r_xy + l_xy)
    T = np.eye(4, dtype=float)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = [mid_xy[0], mid_xy[1], float(tip_z) + cfg.tcp_to_fingertip_z_m]
    return T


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
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> ScrapeGraspPlan:
    """Plan hover, touch, compensated-close, and lift poses for a detected object in robot base frame."""
    canon = canonical_label(label)
    c_xy = np.asarray(center_xy, dtype=float).reshape(2)
    a_xy = None if arm_xy is None else np.asarray(arm_xy, dtype=float).reshape(2)

    if canon in ROUND_SCRAPE_DIAMETERS_M:
        half_extent = 0.5 * ROUND_SCRAPE_DIAMETERS_M[canon]
        outward_dir = _choose_round_outward_dir(c_xy, a_xy)
    elif canon == "paper_napkin":
        if yaw is None:
            raise ValueError("serviette / paper_napkin requires `yaw` (orientation of its long side in radians)")
        half_extent = 0.5 * SERVIETTE_WIDTH_M
        outward_dir = _choose_short_axis_outward_dir(c_xy, float(yaw), a_xy)
    elif canon in ("lid", "coffee_cup"):
        raise NotImplementedError(
            f"Parallel-to-surface grasp for {canon!r} is not implemented yet."
        )
    else:
        raise ValueError(f"Unsupported object label: {canon!r}")

    # Right finger sits `right_finger_inset_m` inside the border; left finger is `open_finger_span_m`
    # further outward along `outward_dir` (outside the object border).
    right_finger_xy = c_xy + (half_extent - cfg.right_finger_inset_m) * outward_dir
    left_finger_xy = right_finger_xy + cfg.open_finger_span_m * outward_dir

    touch_z = float(table_z) + cfg.surface_z_offset_m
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
        right_finger_xy=right_finger_xy,
        left_finger_xy=left_finger_xy,
        T_hover=T_hover,
        T_touch=T_touch,
        T_lift=T_lift,
        comp=comp,
    )


# ---------------------------------------------------------------------------
# Cup: side grasp, hand parallel to the table
# ---------------------------------------------------------------------------
CUP_GRASP_HEIGHT_M = 7.0 * CM       # fingertips this far above table_z (hard-coded, not from vision)
CUP_STANDOFF_M = 10.0 * CM          # hover this far back from the cup, at grasp height
LID_CLOSE_PCT = 52.0                # lid: both fingers close to this % (not fully closed)
LID2_CLOSE_SPEED = 20.0             # lid v2: closing speed [%/s] (slow grab)


@dataclass(frozen=True)
class CupGraspPlan:
    """Side grasp of a cup: hover in front of it, move straight in, close, lift (base frame, m)."""

    label: str
    center_xy: np.ndarray        # (2,) cup centre [m]
    table_z: float               # table surface height [m]
    approach_dir: np.ndarray     # (2,) unit vector from hover pose toward the cup
    T_hover: np.ndarray          # (4, 4) TCP pose CUP_STANDOFF_M back from the cup, at grasp height
    T_grasp: np.ndarray          # (4, 4) TCP pose with the fingertips around the cup
    T_lift: np.ndarray           # (4, 4) T_grasp lifted by cfg.lift_height_m


def side_tcp_pose(center_xy, z: float, approach_dir, cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> np.ndarray:
    """4x4 TCP pose with the hand horizontal: TCP +z along ``approach_dir``, fingers closing sideways.

    ``cfg.closing_axis`` (tool frame) is put horizontal, perpendicular to the approach. The fingertips
    (``cfg.tcp_to_fingertip_z_m`` beyond the TCP along +z) end up at ``center_xy``, height ``z``.
    """
    a = np.asarray(approach_dir, dtype=float).reshape(2)
    a = a / np.linalg.norm(a)
    z_axis = np.array([a[0], a[1], 0.0])
    side = np.array([-a[1], a[0], 0.0])
    axis = cfg.closing_axis
    if axis not in CLOSING_AXES:
        raise ValueError(f"closing_axis must be one of {tuple(CLOSING_AXES)}, got {axis!r}")
    sign = -1.0 if axis.startswith("-") else 1.0
    if axis.endswith("x"):
        x_axis = sign * side
        y_axis = np.cross(z_axis, x_axis)
    else:
        y_axis = sign * side
        x_axis = np.cross(y_axis, z_axis)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x_axis, y_axis, z_axis
    c = np.asarray(center_xy, dtype=float).reshape(2)
    T[:3, 3] = [c[0], c[1], float(z)] - cfg.tcp_to_fingertip_z_m * z_axis
    return T


def plan_cup_grasp(
    center_xy,
    table_z: float,
    arm_xy=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> CupGraspPlan:
    """Plan a side grasp: approach horizontally from the arm side, fingertips ``CUP_GRASP_HEIGHT_M`` above the table."""
    c_xy = np.asarray(center_xy, dtype=float).reshape(2)
    # approach from the side facing the arm (default: from robot -x, like the flat objects)
    approach = -_choose_round_outward_dir(c_xy, None if arm_xy is None else np.asarray(arm_xy, float))
    grasp_z = float(table_z) + CUP_GRASP_HEIGHT_M
    T_grasp = side_tcp_pose(c_xy, grasp_z, approach, cfg)
    T_hover = side_tcp_pose(c_xy - CUP_STANDOFF_M * approach, grasp_z, approach, cfg)
    T_lift = T_grasp.copy()
    T_lift[2, 3] += cfg.lift_height_m
    return CupGraspPlan("coffee_cup", c_xy, float(table_z), approach, T_hover, T_grasp, T_lift)


def plan_grasp(label: str, center_xy, table_z: float, yaw: float | None = None, arm_xy=None,
               cfg: ScrapeGraspConfig = ScrapeGraspConfig()):
    """Cup -> ``plan_cup_grasp``; flat objects -> ``plan_scrape_grasp``."""
    if canonical_label(label) == "coffee_cup":
        return plan_cup_grasp(center_xy, table_z, arm_xy, cfg)
    return plan_scrape_grasp(label, center_xy, table_z, yaw=yaw, arm_xy=arm_xy, cfg=cfg)


def plan_from_seen_object(
    obj,
    arm_xy=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> ScrapeGraspPlan:
    """Plan a grasp (cup or flat object) directly from a ``vision.api.SeenObject``."""
    return plan_grasp(obj.label, obj.position[:2], obj.table_z, yaw=obj.yaw, arm_xy=arm_xy, cfg=cfg)


def check_plan_reachability(robot, plan) -> tuple[np.ndarray | None, list[str]]:
    """Verify IK + joint soft limits for hover, the full compensated close, and lift (read-only).

    Returns ``(q_hover, problems)``. Mirrors the reachability check in ``scripts/fairino_finger_close.py``.
    """
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fairino_teach import limit_problems, soft_limits

    problems: list[str] = []
    q_ref = robot.get_joint_configuration()
    limits = soft_limits(robot.robot)
    if limits is None:
        problems.append("could not read the joint soft limits")

    q = q_hover = robot.inverse_kinematics(plan.T_hover, q_ref)
    if isinstance(plan, CupGraspPlan):
        checks = [("hover", plan.T_hover), ("grasp", plan.T_grasp), ("lift", plan.T_lift)]
    else:
        checks = (
            [("hover", plan.T_hover)]
            + [(f"close t={t:.2f}s", plan.comp.pose_at(t)) for t in np.linspace(0.0, plan.comp.duration, 11)]
            + [("lift", plan.T_lift)]
        )
    for name, T in checks:
        q = robot.inverse_kinematics(T, q if q is not None else q_ref)
        if q is None:
            problems.append(f"{name}: no IK solution")
        elif limits:
            problems += [f"{name}: {p}" for p in limit_problems(np.degrees(q), limits)]
    return q_hover, problems


def _wait_move(action, step_name: str, timeout_s: float) -> None:
    """Wait for an airo-robots AwaitableAction and raise if it did not succeed."""
    status = action.wait(timeout=timeout_s)
    ok = getattr(status, "name", status) == "SUCCEEDED"
    if not ok:
        raise RuntimeError(f"Arm move {step_name!r} did not succeed (status={status!r})")


def _check_sdk(err, what: str) -> None:
    if err not in (0, None):
        raise RuntimeError(f"{what} returned error code {err}")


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


# ---------------------------------------------------------------------------
# Step helpers (each does one part of a grasp)
# ---------------------------------------------------------------------------
def move_to_hover(robot, plan, cfg: ScrapeGraspConfig = ScrapeGraspConfig(), q_hover: np.ndarray | None = None) -> None:
    """Joint move to ``plan.T_hover`` (or to ``q_hover`` if the IK solution is already known)."""
    if q_hover is not None:
        action = robot.move_to_joint_configuration(q_hover, joint_speed=cfg.joint_speed)
    else:
        action = robot.move_to_tcp_pose(plan.T_hover, joint_speed=cfg.joint_speed)
    _wait_move(action, "hover", cfg.move_timeout_s)


def open_fingers(gripper, percent: float = 0.0) -> None:
    """Open both fingers (0 % = fully open) at full speed and wait until they are there."""
    if gripper is not None:
        gripper.set_speed(100)
        gripper.set_both(percent, percent)


def release_left_then_right(gripper) -> None:
    """Release: left finger fully open first, then the right finger (each waits until it is there).

    Left/right as the user sees the gripper, which is mirrored vs the firmware axes: the finger the
    user calls "left" is ``HalberdFingers`` right (axis 1), so that one opens first (tested 2026-12-03).
    """
    if gripper is not None:
        gripper.set_speed(100)
        gripper.open_right()
        gripper.open_left()


def release_lid(gripper) -> None:
    """Lid release: left then right fully open (``release_left_then_right``), then the user's LEFT finger
    (= ``HalberdFingers`` right, mirrored) closes to 50 % and opens again, both at max speed."""
    release_left_then_right(gripper)
    if gripper is not None:
        gripper.set_speed(400)  # firmware max (MAX_SPEED_PCT_S) for both the close and the open
        gripper.set_right(50)
        gripper.open_right()
        gripper.set_speed(100)


def release_both_fast(gripper) -> None:
    """Release: both fingers open at the same time at max speed."""
    if gripper is not None:
        gripper.set_speed(400)  # firmware max (MAX_SPEED_PCT_S)
        gripper.set_both(0.0, 0.0)
        gripper.set_speed(100)


def descend_to_table(robot, plan: ScrapeGraspPlan, cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> None:
    """Straight down (MoveL) from hover until both fingertips touch the table (``plan.T_touch``)."""
    _wait_move(
        robot.move_linear_to_tcp_pose(plan.T_touch, linear_speed=cfg.linear_speed),
        "touch_surface",
        cfg.move_timeout_s,
    )
    time.sleep(0.3)


def approach_cup(robot, plan: "CupGraspPlan", cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> None:
    """Horizontal straight move (MoveL) from the hover pose until the open fingers surround the cup."""
    _wait_move(
        robot.move_linear_to_tcp_pose(plan.T_grasp, linear_speed=cfg.linear_speed),
        "approach_cup",
        cfg.move_timeout_s,
    )


def grab_cup(gripper) -> None:
    """Close the fingers around the cup (``HalberdFingers.grab_cup``)."""
    if gripper is not None:
        gripper.grab_cup()


def lift(robot, cfg: ScrapeGraspConfig = ScrapeGraspConfig(), rotation: np.ndarray | None = None) -> None:
    """Lift ``cfg.lift_height_m`` straight up (MoveL) from where the TCP is now.

    ``rotation`` (3x3) overrides the hand orientation, e.g. to stay exactly perpendicular to the table.
    """
    T = np.asarray(robot.get_tcp_pose(), dtype=float).copy()
    if rotation is not None:
        T[:3, :3] = rotation
    T[2, 3] += cfg.lift_height_m
    _wait_move(robot.move_linear_to_tcp_pose(T, linear_speed=cfg.linear_speed), "lift", cfg.move_timeout_s)


# ---------------------------------------------------------------------------
# Full flows
# ---------------------------------------------------------------------------
def execute_scrape_grasp(
    robot,
    plan: ScrapeGraspPlan,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
    q_hover: np.ndarray | None = None,
) -> list[tuple]:
    """Flat objects: hover -> open fingers -> descend to table -> compensated close -> lift.

    Returns the ServoCart close log (empty if a custom ``close_fn`` was used).
    """
    move_to_hover(robot, plan, cfg, q_hover)
    open_fingers(gripper, plan.comp.start)
    descend_to_table(robot, plan, cfg)
    log: list[tuple] = []
    if close_fn is not None:
        close_fn(robot, gripper, plan)
    else:
        log = compensated_close(robot, gripper, plan, cfg)  # arm compensates while both fingers close
    lift(robot, cfg, rotation=plan.T_touch[:3, :3])
    return log


def execute_cup_grasp(
    robot,
    plan: "CupGraspPlan",
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    q_hover: np.ndarray | None = None,
) -> list[tuple]:
    """Cup: hover -> open fingers -> move towards cup -> grab cup -> lift."""
    move_to_hover(robot, plan, cfg, q_hover)
    open_fingers(gripper)
    approach_cup(robot, plan, cfg)
    grab_cup(gripper)
    lift(robot, cfg, rotation=plan.T_grasp[:3, :3])
    return []


def execute_plan(robot, plan, gripper=None, cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
                 close_fn: Callable | None = None, q_hover: np.ndarray | None = None) -> list[tuple]:
    """Run the right flow for ``plan`` (cup or flat object)."""
    if isinstance(plan, CupGraspPlan):
        return execute_cup_grasp(robot, plan, gripper, cfg, q_hover)
    return execute_scrape_grasp(robot, plan, gripper, cfg, close_fn, q_hover)


def pick_object(
    robot,
    obj_or_label,
    center_xy=None,
    table_z: float | None = None,
    yaw: float | None = None,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_fn: Callable | None = None,
):
    """Read current arm XY, plan the per-object grasp (cup or flat), and execute it."""
    arm_xy = np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
    if isinstance(obj_or_label, str):
        if center_xy is None or table_z is None:
            raise ValueError("center_xy and table_z are required when passing a label string")
        plan = plan_grasp(obj_or_label, center_xy, table_z, yaw=yaw, arm_xy=arm_xy, cfg=cfg)
    else:
        plan = plan_from_seen_object(obj_or_label, arm_xy=arm_xy, cfg=cfg)

    execute_plan(robot, plan, gripper=gripper, cfg=cfg, close_fn=close_fn)
    return plan


def print_plan(plan, cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> None:
    """Human-readable summary of a ScrapeGraspPlan (incl. FingerCompensation profile) or CupGraspPlan."""
    if isinstance(plan, CupGraspPlan):
        print(f"Object:       {plan.label}")
        print(f"Center XY:    {np.round(plan.center_xy, 4)} m   (table_z={plan.table_z:.4f} m, grasp {CUP_GRASP_HEIGHT_M * 100:g} cm above)")
        print(f"Approach dir: {np.round(plan.approach_dir, 4)}   (closing_axis={cfg.closing_axis})")
        print(f"TCP hover:    {np.round(plan.T_hover[:3, 3] * 1000, 1)} mm")
        print(f"TCP grasp:    {np.round(plan.T_grasp[:3, 3] * 1000, 1)} mm")
        print(f"TCP lift:     {np.round(plan.T_lift[:3, 3] * 1000, 1)} mm")
        return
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
        print(f"  [{i}] {o.label:15s} conf={o.confidence:.2f}  pos=({x:.3f}, {y:.3f}, {z:.3f}) m  {yaw_s}")


def _load_target_from_args(args, arm_xy=None, cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> ScrapeGraspPlan:
    if args.camera:
        from vision.api import ObjectLocator

        seg_kw = {"conf": args.conf} if args.seg == "yoloe" else None
        with ObjectLocator(args.camera, calib=args.calib, seg=args.seg, seg_kw=seg_kw) as locator:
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
    return plan_grasp(args.object, args.xy, args.table_z, yaw=yaw, arm_xy=arm_xy, cfg=cfg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--object", help="object label (bord/paper_plate, onderlegger/onderleggertje, serviette/paper_napkin)")
    p.add_argument("--xy", type=float, nargs=2, metavar=("X", "Y"), help="object center XY in robot base frame [m]")
    p.add_argument("--table-z", type=float, default=0.0, help="table surface z [m] (default 0.0)")
    p.add_argument("--yaw-deg", type=float, default=None, help="long-axis yaw [deg] (required for serviette)")
    p.add_argument("--from-json", type=Path, default=None, help="load SeenObject from logs/objects.json")
    p.add_argument("--camera", default=None, help="live camera spec (e.g. 'zed' or 'zed:wendyos-hackathon-device-16.local')")
    p.add_argument("--calib", default=None, help="camera calibration file (default: vision/calib/table.json)")
    p.add_argument("--seg", default="yoloe", choices=("yoloe", "background"), help="vision segmenter (default yoloe)")
    p.add_argument("--conf", type=float, default=0.15, help="YOLOE confidence threshold (default 0.15)")
    p.add_argument("--dry-run", action="store_true", help="print the planned poses and exit without connecting")
    p.add_argument("--hover-mm", type=float, default=0.0,
                   help="extra mm above table_z for touch pose (first test on real arm: 20)")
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

        q_hover, issues = check_plan_reachability(robot, plan)
        issues += preflight(robot, st)
        if issues:
            print("\nNOT moving, because:")
            for issue in issues:
                print("  -", issue)
            return

        if isinstance(plan, CupGraspPlan):
            print(f"\nAbout to: set speed {args.speed}%, automatic mode, move in front of the cup (hand horizontal),")
            print("open fingers, move straight towards the cup, grab cup (50 %), and lift straight up.")
        else:
            print(f"\nAbout to: set speed {args.speed}%, automatic mode, move above {plan.label}, open fingers,")
            print(f"descend to table_z{f' (+{args.hover_mm:g} mm hover)' if args.hover_mm else ''}, "
                  f"compensated mirrored close, and lift straight up.")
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
                # sim/fairino/fake_sdk.py does not simulate ServoCart: step linearly to the post-close pose.
                def _sim_close(r, g, pl):
                    _wait_move(
                        r.move_linear_to_tcp_pose(pl.comp.pose_at(pl.comp.duration), linear_speed=cfg.linear_speed),
                        "sim_close",
                        cfg.move_timeout_s,
                    )
                close_fn = _sim_close

            with armed(sdk, args.speed, gripper):
                log = execute_plan(robot, plan, gripper=gripper, cfg=cfg, close_fn=close_fn, q_hover=q_hover)
            print("Scrape grasp done.")
        except KeyboardInterrupt:
            print("Stopped by Ctrl+C.")
        finally:
            if log:
                save_log(log, args)
            if gripper is not None:
                gripper.disconnect()


if __name__ == "__main__":
    main()
