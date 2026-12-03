"""Move the Fairino FR3 arm to objects detected by vision (or given by --x/--y/--z).

Examples:
    # Dry-run in sim from a vision JSON file (plans IK + checks safety, zero motion):
    uv run python scripts/fairino_goto.py --sim --objects-json logs/objects.json --dry-run

    # Move in MuJoCo sim viewer to a manual target pose:
    uv run python scripts/fairino_goto.py --sim --viewer --x 0.38 --y 0.05 --z 0.08 --go-only

    # Real robot: dry-run first from vision JSON, then live (asks 'yes' before moving):
    uv run python scripts/fairino_goto.py --objects-json logs/objects.json --dry-run
    uv run python scripts/fairino_goto.py --objects-json logs/objects.json --pause-at-grasp

    # Live ZED camera + Fairino + optional Halberd BLE gripper:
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
from tasks.fairino_move import MoveParams, move_to_object, target_from_xyz  # noqa: E402
from vision.api import LABELS, ObjectLocator, SeenObject, load_json  # noqa: E402


def _load_objects(args, arm: FairinoArm) -> list[SeenObject]:
    if args.objects_json:
        objs = load_json(args.objects_json)
    elif args.camera:
        if args.park_joints is not None:
            print(f"Parking arm at {args.park_joints} deg out of camera view...")
            arm.move_to_joints(np.radians(args.park_joints))
        with ObjectLocator(args.camera, calib=args.calib, seg=args.seg) as locator:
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
    mot.add_argument("--go-only", action="store_true", help="stop at grasp pose (do not lift or place)")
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
    mot.add_argument("--pause-at-grasp", action="store_true", help="wait for Enter at grasp pose")
    mot.add_argument("--gripper", default=None, help="optional Halberd BLE gripper name (e.g. MEGAGRIPPER)")
    mot.add_argument("--dry-run", action="store_true", help="plan IK & check safety limits only, move nothing")
    mot.add_argument("--yes", action="store_true", help="real robot: skip typed 'yes' confirmation")
    args = p.parse_args()

    if (args.place_x is None) != (args.place_y is None):
        p.error("--place-x and --place-y must be given together")
    place_xy = None if args.place_x is None else (args.place_x, args.place_y)

    limits = FairinoSafetyLimits(
        z_min=(-0.25 if args.table_z is None else args.table_z + args.table_clearance)
    )
    params = MoveParams(
        approach_height=args.approach_height,
        lift_height=args.lift_height,
        table_clearance=args.table_clearance,
        tool_yaw_deg=args.tool_yaw_deg,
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
        if args.gripper and not args.dry_run:
            from robot.halberd_gripper import HalberdFingers

            gripper = stack.enter_context(HalberdFingers.connect(args.gripper))

        def on_before(_arm, _obj):
            if gripper is not None:
                gripper.open()

        def on_at_grasp(_arm, obj):
            if gripper is not None:
                gripper.close()
            if args.pause_at_grasp and not args.dry_run:
                try:
                    input(f"At grasp pose for '{obj.label}'. Press Enter to continue ... ")
                except EOFError:
                    pass

        def on_at_place(_arm, _obj):
            if gripper is not None:
                gripper.open()

        for i, obj in enumerate(objs, 1):
            x, y, z = obj.position
            print(f"\n[{i}/{len(objs)}] Target '{obj.label}' at ({x:.3f}, {y:.3f}, {z:.3f}) m (table_z={obj.table_z:.3f})")
            res = move_to_object(
                arm,
                obj,
                params=params,
                on_before_approach=on_before,
                on_at_grasp=on_at_grasp,
                place_xy=place_xy,
                on_at_place=on_at_place,
                go_only=args.go_only,
            )
            print(f"  done: phases={res.reached_phases}, grasp_xyz={np.round(res.T_grasp[:3, 3], 3).tolist()}, t={res.duration_s:.2f}s")

        if args.sim and args.viewer:
            try:
                input("[SIM] done. Press Enter to close the viewer ... ")
            except EOFError:
                pass


if __name__ == "__main__":
    main()
