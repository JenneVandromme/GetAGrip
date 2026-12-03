"""Per-object hard-coded grasp strategies for the Fairino FR3 + Halberd two-finger gripper.

Flat objects (``bord``/``paper_plate``, ``onderlegger``/``onderleggertje``, ``serviette``/``paper_napkin``)
use a perpendicular-to-surface scrape grasp:
  1. Open both fingers completely.
  2. Move the hand perpendicular to the table, hovering 5 cm above the surface, with:
       - right finger placed ``right_finger_inset_m`` (4 cm) inside the object border,
       - left finger pointing outward from the center (open span ~7 cm -> ~3 cm outside the border).
     For round objects (bord, onderlegger) the approach angle is chosen as the border point closest
     to the current arm position. For the rectangular serviette, both fingers align along the short
     (width) axis on whichever side is closest to the arm.
  3. Descend vertically until both fingertips touch the table surface (``table_z``).
  4. Keep the right finger still while closing the left finger to a full close
     (delegates to ``tasks.finger_compensation`` if available, otherwise ``HalberdFingers.close_left()``).
  5. Lift straight up while keeping the hand perpendicular to the surface.

``lid`` and ``cup``/``coffee_cup`` (parallel-to-surface grasp) are placeholders to be implemented later.

Run from the repo root (use ``--dry-run`` to inspect poses without moving, or ``--sim``):
    uv run python -m tasks.hard_code_per_object --object bord --xy 0.30 -0.40 --table-z 0.0 --dry-run
    uv run python -m tasks.hard_code_per_object --from-json logs/objects.json --sim --no-gripper
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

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


def canonical_label(label: str) -> str:
    """Normalize Dutch or English object labels to canonical vision.api labels."""
    key = label.strip().lower()
    if key not in LABEL_ALIASES:
        raise ValueError(f"Unknown object label {label!r}. Expected one of {sorted(LABEL_ALIASES)}.")
    return LABEL_ALIASES[key]


@dataclass(frozen=True)
class ScrapeGraspConfig:
    """Geometry and motion parameters for the perpendicular-to-surface scrape grasp."""

    right_finger_inset_m: float = 4.0 * CM  # right finger placed this far INSIDE the object border
    open_finger_span_m: float = 7.0 * CM    # distance between left & right fingertips when fully open
    hover_height_m: float = 5.0 * CM        # hover height above table_z before descending
    lift_height_m: float = 10.0 * CM        # vertical lift height above table_z after closing
    surface_z_offset_m: float = 0.0         # fine adjustment on table_z (e.g. +0.001 m clearance)
    tcp_to_fingertip_z_m: float = 0.0       # vertical distance from TCP to fingertips (0 if TCP is at tips)
    finger_yaw_offset_rad: float = 0.0      # extra rotation around world z if gripper is rotated on flange
    joint_speed: float = 0.3                # rad/s for move_to_tcp_pose (MoveJ)
    linear_speed: float = 0.05              # m/s for vertical descend / lift (MoveL)
    move_timeout_s: float = 60.0            # seconds per arm motion


@dataclass(frozen=True)
class ScrapeGraspPlan:
    """Planned fingertip positions and 4x4 TCP poses (robot base frame, metres)."""

    label: str
    center_xy: np.ndarray        # (2,) object center in robot base frame [m]
    table_z: float               # table surface height [m]
    outward_dir: np.ndarray      # (2,) unit vector from center toward border (right -> left finger)
    right_finger_xy: np.ndarray  # (2,) target right fingertip XY [m]
    left_finger_xy: np.ndarray   # (2,) target left fingertip XY [m]
    T_hover: np.ndarray          # (4, 4) TCP pose hovering above surface
    T_touch: np.ndarray          # (4, 4) TCP pose with fingertips touching surface
    T_lift: np.ndarray           # (4, 4) TCP pose lifted vertically after grasp


def tcp_pose_from_fingers(
    right_finger_xy: np.ndarray,
    left_finger_xy: np.ndarray,
    tip_z: float,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> np.ndarray:
    """Compute a 4x4 top-down TCP pose (hand perpendicular to table) from desired left/right fingertip XY.

    Convention (matches ``robot.transforms.top_down_quat``):
      - TCP +z points straight down ``[0, 0, -1]`` (perpendicular to the table surface).
      - TCP +y points from ``right_finger_xy`` toward ``left_finger_xy`` (plus ``cfg.finger_yaw_offset_rad``).
      - TCP origin sits at the midpoint of the two fingertips, ``cfg.tcp_to_fingertip_z_m`` above ``tip_z``.
    """
    r_xy = np.asarray(right_finger_xy, dtype=float).reshape(2)
    l_xy = np.asarray(left_finger_xy, dtype=float).reshape(2)
    diff = l_xy - r_xy
    span = float(np.linalg.norm(diff))
    if span < 1e-6:
        raise ValueError("right_finger_xy and left_finger_xy must be distinct points")

    yaw = float(np.arctan2(diff[1], diff[0])) + cfg.finger_yaw_offset_rad
    y_axis = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=float)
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
    """Plan hover, touch, and lift poses for a detected object in the robot base frame."""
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
    T_lift = tcp_pose_from_fingers(right_finger_xy, left_finger_xy, touch_z + cfg.lift_height_m, cfg)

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
    )


def plan_from_seen_object(
    obj,
    arm_xy=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
) -> ScrapeGraspPlan:
    """Plan a scrape grasp directly from a ``vision.api.SeenObject``."""
    return plan_scrape_grasp(
        label=obj.label,
        center_xy=obj.position[:2],
        table_z=obj.table_z,
        yaw=obj.yaw,
        arm_xy=arm_xy,
        cfg=cfg,
    )


def _wait_move(action, step_name: str, timeout_s: float) -> None:
    """Wait for an airo-robots AwaitableAction and raise if it did not succeed."""
    status = action.wait(timeout=timeout_s)
    # Check against ACTION_STATUS_ENUM.SUCCEEDED if airo_robots is available, or status name.
    ok = getattr(status, "name", status) == "SUCCEEDED"
    if not ok:
        raise RuntimeError(f"Arm move {step_name!r} did not succeed (status={status!r})")


def _default_close_left(robot, gripper, plan: ScrapeGraspPlan) -> None:
    """Close the left finger while keeping the right finger still.

    Uses ``tasks.finger_compensation`` if present in the repo; otherwise closes only the left
    servo on ``HalberdFingers`` (which leaves the independent right servo stationary).
    """
    try:
        from tasks import finger_compensation  # type: ignore[import-not-found]
    except ImportError:
        finger_compensation = None

    if finger_compensation is not None and hasattr(finger_compensation, "close_left_keep_right_still"):
        finger_compensation.close_left_keep_right_still(robot, gripper)
        return

    if gripper is not None:
        gripper.close_left()


def execute_scrape_grasp(
    robot,
    plan: ScrapeGraspPlan,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_left_fn: Callable | None = None,
) -> None:
    """Execute a planned scrape grasp on a Fairino arm (+ optional HalberdFingers gripper)."""
    # 1. Open both fingers completely before approaching.
    if gripper is not None:
        gripper.open()

    # 2. Move hand perpendicular to surface, hovering 5 cm above the table.
    _wait_move(
        robot.move_to_tcp_pose(plan.T_hover, joint_speed=cfg.joint_speed),
        "hover",
        cfg.move_timeout_s,
    )

    # 3. Descend vertically until both fingertips touch the table surface.
    _wait_move(
        robot.move_linear_to_tcp_pose(plan.T_touch, linear_speed=cfg.linear_speed),
        "touch_surface",
        cfg.move_timeout_s,
    )

    # 4. Keep right finger still while closing left finger to full close.
    if close_left_fn is not None:
        close_left_fn(robot, gripper, plan)
    else:
        _default_close_left(robot, gripper, plan)

    # 5. Lift vertically, keeping the hand perpendicular to the surface.
    _wait_move(
        robot.move_linear_to_tcp_pose(plan.T_lift, linear_speed=cfg.linear_speed),
        "lift",
        cfg.move_timeout_s,
    )


def pick_object(
    robot,
    obj_or_label,
    center_xy=None,
    table_z: float | None = None,
    yaw: float | None = None,
    gripper=None,
    cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
    close_left_fn: Callable | None = None,
) -> ScrapeGraspPlan:
    """Read current arm XY, plan the per-object scrape grasp, and execute it."""
    arm_xy = np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
    if isinstance(obj_or_label, str):
        if center_xy is None or table_z is None:
            raise ValueError("center_xy and table_z are required when passing a label string")
        plan = plan_scrape_grasp(obj_or_label, center_xy, table_z, yaw=yaw, arm_xy=arm_xy, cfg=cfg)
    else:
        plan = plan_from_seen_object(obj_or_label, arm_xy=arm_xy, cfg=cfg)

    execute_scrape_grasp(robot, plan, gripper=gripper, cfg=cfg, close_left_fn=close_left_fn)
    return plan


def print_plan(plan: ScrapeGraspPlan) -> None:
    """Human-readable summary of a ScrapeGraspPlan."""
    print(f"Object:       {plan.label}")
    print(f"Center XY:    {np.round(plan.center_xy, 4)} m   (table_z={plan.table_z:.4f} m)")
    print(f"Outward dir:  {np.round(plan.outward_dir, 4)}")
    print(f"Right finger: {np.round(plan.right_finger_xy, 4)} m")
    print(f"Left finger:  {np.round(plan.left_finger_xy, 4)} m")
    print(f"TCP hover:    {np.round(plan.T_hover[:3, 3], 4)} m")
    print(f"TCP touch:    {np.round(plan.T_touch[:3, 3], 4)} m")
    print(f"TCP lift:     {np.round(plan.T_lift[:3, 3], 4)} m")


def _load_target_from_args(args, arm_xy=None, cfg: ScrapeGraspConfig = ScrapeGraspConfig()) -> ScrapeGraspPlan:
    if args.from_json:
        from vision.api import load_json

        objs = load_json(args.from_json)
        if args.object:
            want = canonical_label(args.object)
            objs = [o for o in objs if canonical_label(o.label) == want]
        if not objs:
            raise SystemExit(f"No matching object found in {args.from_json}")
        return plan_from_seen_object(objs[0], arm_xy=arm_xy, cfg=cfg)

    if not args.object or args.xy is None:
        raise SystemExit("Provide either --from-json <path> or --object <name> --xy <x> <y>")
    yaw = None if args.yaw_deg is None else float(np.radians(args.yaw_deg))
    return plan_scrape_grasp(args.object, args.xy, args.table_z, yaw=yaw, arm_xy=arm_xy, cfg=cfg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--object", help="object label (bord/paper_plate, onderlegger/onderleggertje, serviette/paper_napkin)")
    p.add_argument("--xy", type=float, nargs=2, metavar=("X", "Y"), help="object center XY in robot base frame [m]")
    p.add_argument("--table-z", type=float, default=0.0, help="table surface z [m] (default 0.0)")
    p.add_argument("--yaw-deg", type=float, default=None, help="long-axis yaw [deg] (required for serviette)")
    p.add_argument("--from-json", type=Path, default=None, help="load SeenObject from logs/objects.json")
    p.add_argument("--dry-run", action="store_true", help="print the planned poses and exit without connecting")
    p.add_argument("--ip", default="192.168.58.2", help="Fairino controller IP (default 192.168.58.2)")
    p.add_argument("--sim", action="store_true", help="run on the simulated Fairino FR3")
    p.add_argument("--viewer", action="store_true", help="with --sim: show the MuJoCo viewer")
    p.add_argument("--no-gripper", action="store_true", help="skip connecting to the Halberd BLE gripper")
    p.add_argument("--gripper-name", default="MEGAGRIPPER", help="Halberd BLE name (default MEGAGRIPPER)")
    p.add_argument("--speed", type=int, default=10, help="Fairino global speed override %% (default 10, 1..100)")
    p.add_argument("--joint-speed", type=float, default=0.3, help="joint speed [rad/s] (default 0.3)")
    p.add_argument("--linear-speed", type=float, default=0.05, help="linear speed [m/s] (default 0.05)")
    args = p.parse_args()

    cfg = ScrapeGraspConfig(joint_speed=args.joint_speed, linear_speed=args.linear_speed)

    if args.dry_run:
        plan = _load_target_from_args(args, arm_xy=None, cfg=cfg)
        print_plan(plan)
        return

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fairino_check import confirm, connect, print_status, problems_before_moving, read_status, set_manual

    with connect(args.ip, args.sim, args.viewer) as robot:
        sdk = robot.robot
        time.sleep(0.5)
        st = read_status(sdk)
        print_status(st)
        issues = problems_before_moving(st)
        if issues:
            print("\nNOT moving, because:")
            for issue in issues:
                print("  -", issue)
            return

        arm_xy = np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
        plan = _load_target_from_args(args, arm_xy=arm_xy, cfg=cfg)
        print()
        print_plan(plan)

        print(f"\nAbout to: set speed {args.speed}%, switch to automatic mode, and execute scrape grasp.")
        print("Area clear? E-stop in hand? Ctrl+C stops.")
        if not confirm(args):
            print("Aborted, nothing was sent.")
            return

        if sdk.SetSpeed(args.speed) != 0:
            raise SystemExit("SetSpeed failed, nothing moved.")
        if st["mode"] != 0 and (err := sdk.Mode(0)) != 0:
            raise SystemExit(f"Switching to automatic mode was refused (error {err}). Nothing moved.")

        gripper = None
        try:
            if not st["enabled"] and sdk.RobotEnable(1) != 0:
                raise RuntimeError("RobotEnable(1) failed")
            if not args.no_gripper and not args.sim:
                from robot.halberd_gripper import HalberdFingers

                gripper = HalberdFingers.connect(args.gripper_name)
            execute_scrape_grasp(robot, plan, gripper=gripper, cfg=cfg)
            print("Scrape grasp done.")
        except KeyboardInterrupt:
            sdk.StopMotion()
            print("Stopped by Ctrl+C.")
        except Exception:
            sdk.StopMotion()
            raise
        finally:
            if gripper is not None:
                gripper.disconnect()
            set_manual(sdk)


if __name__ == "__main__":
    main()
