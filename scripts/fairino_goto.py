"""Move the Fairino FR3 arm to objects detected by vision and pick them up with MEGAGRIPPER.

Flat objects (paper_plate, onderleggertje, paper_napkin) default to Wolf's edge-inset
scrape grasp + mirrored ``FingerCompensation`` ``ServoCart`` close (``--closing-axis -x``).
``coffee_cup`` defaults to a top-down rim grasp.

Examples:
    # Dry-run in sim from a vision JSON file (plans IK + checks safety, zero motion):
    uv run python scripts/fairino_goto.py --sim --objects-json logs/objects.json --dry-run

    # Watch the scrape + compensated close in MuJoCo sim viewer:
    uv run python scripts/fairino_goto.py --sim --viewer --x 0.35 --y 0.05 --z 0.004 --label paper_napkin

    # Real robot: dry-run first from vision JSON, then live (asks 'yes' before moving):
    uv run python scripts/fairino_goto.py --objects-json logs/objects.json --dry-run
    uv run python scripts/fairino_goto.py --objects-json logs/objects.json --gripper MEGAGRIPPER

    # Live ZED camera + Fairino + Halberd BLE gripper:
    uv run python scripts/fairino_goto.py --camera zed:wendyos-hackathon-device-16.local --gripper MEGAGRIPPER
"""

from __future__ import annotations

import _common

_common.ensure_mjpython()

import argparse  # noqa: E402
import contextlib  # noqa: E402

import numpy as np  # noqa: E402
from fairino_check import add_target_args  # noqa: E402

from robot.fairino_arm import FairinoArm, FairinoSafetyLimits  # noqa: E402
from tasks.fairino_move import CLOSING_AXES, MoveParams, move_to_object, target_from_xyz  # noqa: E402
from vision.api import LABELS, ObjectLocator, SeenObject, load_json  # noqa: E402


def _load_objects(args, arm: FairinoArm) -> list[SeenObject]:
    cam_spec = args.camera
    if cam_spec is None and args.objects_json is None and args.x is None and args.sim:
        from sim.fairino.sim_objects import load_sim_objects, spawn_demo_set

        if not load_sim_objects():
            print("[SIM] No objects on simulated table — spawning default challenge set...")
            spawn_demo_set()
        cam_spec = "sim"

    if args.objects_json:
        objs = load_json(args.objects_json)
    elif cam_spec:
        if args.park_joints is not None:
            print(f"Parking arm at {args.park_joints} deg out of camera view...")
            arm.move_to_joints(np.radians(args.park_joints))
        with ObjectLocator(cam_spec, calib=args.calib, seg=args.seg) as locator:
            objs = locator.get_objects()
    elif args.x is not None and args.y is not None:
        table_z = 0.0 if args.table_z is None else args.table_z
        z_top = args.z if args.z is not None else table_z + 0.05
        yaw = None if args.yaw is None else float(np.radians(args.yaw))
        objs = [target_from_xyz(args.x, args.y, z_top, yaw_rad=yaw, table_z=table_z, label=args.label or "object")]
        return objs
    else:
        raise SystemExit("Provide one of: --objects-json <path>, --camera <spec>, or --x X --y Y")

    if args.label:
        objs = [o for o in objs if o.label == args.label]
    if not objs:
        raise SystemExit("No matching objects found.")
    return objs if args.all else objs[:1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_target_args(p)
    src = p.add_argument_group("target source")
    src.add_argument("--objects-json", default=None, help="vision output JSON (from scripts/locate_objects.py)")
    src.add_argument("--camera", default=None, help="live camera spec (e.g. zed, zed:<host>)")
    src.add_argument("--calib", default="vision/calib/table.json", help="camera calibration file for --camera")
    src.add_argument("--seg", default="yoloe", choices=["yoloe", "background"], help="segmenter for --camera")
    src.add_argument("--label", default=None, help=f"filter or label name ({', '.join(LABELS)})")
    src.add_argument("--all", action="store_true", help="visit all matching objects (default: highest-confidence only)")
    src.add_argument("--x", type=float, default=None, help="manual object top-centre x [m] in robot base frame")
    src.add_argument("--y", type=float, default=None, help="manual object top-centre y [m] in robot base frame")
    src.add_argument("--z", type=float, default=None, help="manual object top-centre z [m] (default: table_z + 0.05)")
    src.add_argument("--yaw", type=float, default=None, help="manual object long-axis yaw [deg]")

    mot = p.add_argument_group("motion & safety")
    mot.add_argument("--strategy", default="auto", choices=["auto", "scrape", "topdown"],
                     help="grasp strategy: auto (scrape for flat objects, topdown for cup) | scrape | topdown")
    mot.add_argument("--go-only", action="store_true", help="stop at grasp pose (do not close, lift, or place)")
    mot.add_argument("--place-x", type=float, default=None, help="optional place target x [m]")
    mot.add_argument("--place-y", type=float, default=None, help="optional place target y [m]")
    mot.add_argument("--approach-height", type=float, default=0.10, help="approach height above grasp [m] (default 0.10)")
    mot.add_argument("--lift-height", type=float, default=0.10, help="lift height above grasp [m] (default 0.10)")
    mot.add_argument("--table-z", type=float, default=None,
                     help="table height in base frame [m] (default: from vision, or 0.0 for --x/--y)")
    mot.add_argument("--table-clearance", type=float, default=0.005, help="min TCP height above table [m] (default 0.005)")
    mot.add_argument("--tool-yaw-deg", type=float, default=0.0, help="extra TCP Z rotation for gripper mount [deg]")
    mot.add_argument("--speed", type=int, default=10, help="global speed override %% (default 10, 1..100)")
    mot.add_argument("--joint-speed", type=float, default=0.3, help="MoveJ joint speed [rad/s] (default 0.3)")
    mot.add_argument("--linear-speed", type=float, default=0.05, help="MoveL linear speed [m/s] (default 0.05)")
    mot.add_argument("--park-joints", type=float, nargs=6, default=None, metavar="J",
                     help="optional 6 joint angles [deg] to park out of camera view")
    mot.add_argument("--pause-at-grasp", action="store_true", help="wait for Enter at grasp pose before closing")
    mot.add_argument("--dry-run", action="store_true", help="plan IK & check safety limits only, move nothing")
    mot.add_argument("--yes", action="store_true", help="real robot: skip typed 'yes' confirmation")

    grp = p.add_argument_group("gripper & compensated close")
    grp.add_argument("--gripper", default=None, help="Halberd BLE gripper name (e.g. MEGAGRIPPER)")
    grp.add_argument("--closing-axis", default="-x", choices=list(CLOSING_AXES),
                     help="TCP axis from left to right finger (default -x, verified on real arm)")
    grp.add_argument("--finger-speed", type=float, default=150.0, help="finger close speed %%/s (default 150)")
    grp.add_argument("--arm-lag", type=float, default=0.085, help="arm ServoCart lag [s] (default 0.085)")
    grp.add_argument("--finger-delay", type=float, default=0.01, help="BLE finger delay [s] (default 0.01)")
    grp.add_argument("--open-span-mm", type=float, default=70.0, help="open fingertip span [mm] (default 70)")
    grp.add_argument("--inset-mm", type=float, default=40.0, help="fixed-tip inset inside border [mm] (default 40)")
    args = p.parse_args()

    if (args.place_x is None) != (args.place_y is None):
        p.error("--place-x and --place-y must be given together")
    place_xy = None if args.place_x is None else (args.place_x, args.place_y)

    limits = FairinoSafetyLimits(
        z_min=(-0.25 if args.table_z is None else args.table_z + args.table_clearance)
    )
    params = MoveParams(
        strategy=args.strategy,
        approach_height=args.approach_height,
        lift_height=args.lift_height,
        table_clearance=args.table_clearance,
        tool_yaw_deg=args.tool_yaw_deg,
        closing_axis=args.closing_axis,
        right_inset_m=args.inset_mm / 1000.0,
        open_span_m=args.open_span_mm / 1000.0,
        finger_speed=args.finger_speed,
        arm_lag=args.arm_lag,
        finger_delay=args.finger_delay,
    )

    with contextlib.ExitStack() as stack:
        arm = stack.enter_context(
            FairinoArm(
                ip=args.ip,
                sim=args.sim,
                viewer=args.viewer,
                speed_pct=args.speed,
                joint_speed=args.joint_speed,
                linear_speed=args.linear_speed,
                limits=limits,
                dry_run=args.dry_run,
                confirm=not args.yes,
            )
        )
        objs = _load_objects(args, arm)

        # Tighten z_min from vision table_z (which can be negative, e.g. -0.070 m) so we never dip into the table.
        min_table_z = min(o.table_z for o in objs)
        table_floor = min_table_z if args.table_z is None else max(args.table_z, min_table_z)
        arm.limits.z_min = table_floor + args.table_clearance

        gripper = None
        if not args.dry_run and (args.sim or args.gripper):
            from robot.gripper_node import connect_gripper

            gripper = stack.enter_context(connect_gripper(args.gripper or "MEGAGRIPPER", sim=args.sim))

        def on_at_grasp(_arm, obj):
            try:
                input(f"At grasp pose for '{obj.label}'. Press Enter to continue ... ")
            except EOFError:
                pass

        for i, obj in enumerate(objs, 1):
            x, y, z = obj.position
            print(f"\n[{i}/{len(objs)}] Target '{obj.label}' at ({x:.3f}, {y:.3f}, {z:.3f}) m (table_z={obj.table_z:.3f})")
            res = move_to_object(
                arm,
                obj,
                params=params,
                gripper=gripper,
                on_at_grasp=(on_at_grasp if args.pause_at_grasp and not args.dry_run else None),
                place_xy=place_xy,
                go_only=args.go_only,
            )
            print(
                f"  done [{res.strategy}]: phases={res.reached_phases}, "
                f"grasp_xyz={np.round(res.T_grasp[:3, 3], 3).tolist()}, t={res.duration_s:.2f}s"
            )

        if args.sim and args.viewer:
            try:
                input("[SIM] done. Press Enter to close the viewer ... ")
            except EOFError:
                pass


if __name__ == "__main__":
    main()
