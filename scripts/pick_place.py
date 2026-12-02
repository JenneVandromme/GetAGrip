"""Pick-and-place demo. Same script for the sim and the real robot.

SIM (object spawned for you, pose = ground truth unless you pass --x/--y):
    uv run python scripts/pick_place.py --object cube --viewer
    uv run python scripts/pick_place.py --object flat --fingertip cad/out/flat_ribbed.stl --viewer

REAL (measure the object pose in the robot base frame, or use vision_demo.py):
    uv run python scripts/pick_place.py --backend real --robot-ip 172.16.0.2 --dry-run \\
        --x 0.5 --y 0.0 --yaw 0 --width 0.05 --height 0.05 --place-x 0.45 --place-y 0.25
    (remove --dry-run when the printed plan looks right; add --no-rt on a non-RT kernel)
"""

import _common

_common.ensure_mjpython()

import argparse  # noqa: E402

import numpy as np  # noqa: E402

from experiments.logger import ExperimentLogger  # noqa: E402
from robot.factory import add_robot_args, make_robot  # noqa: E402
from sim.objects import PRESETS, get_object  # noqa: E402
from sim.scene import FingertipConfig, SceneConfig  # noqa: E402
from tasks.pick_place import GraspParams, PickTarget, pick_and_place  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(ap)
    ap.add_argument("--object", default="cube", choices=list(PRESETS), help="sim object preset (also used as size default)")
    ap.add_argument("--mass", type=float, help="sim: override object mass [kg]")
    ap.add_argument("--friction", type=float, help="sim: override object sliding friction")
    ap.add_argument("--x", type=float, help="object x [m] in robot base frame (required for real)")
    ap.add_argument("--y", type=float, help="object y [m]")
    ap.add_argument("--yaw", type=float, default=0.0, help="finger closing direction [deg]")
    ap.add_argument("--width", type=float, help="object width across the fingers [m]")
    ap.add_argument("--height", type=float, help="object height [m]")
    ap.add_argument("--place-x", type=float, default=0.45)
    ap.add_argument("--place-y", type=float, default=0.25)
    ap.add_argument("--no-place", action="store_true", help="only pick and lift")
    ap.add_argument("--force", type=float, default=20.0, help="grasp force [N]")
    ap.add_argument("--grasp-speed", type=float, default=0.05, help="finger speed [m/s]")
    ap.add_argument("--fingertip", help="sim: STL from cad/out/ to use as fingertips")
    ap.add_argument("--fingertip-name", default=None, help="label for the log (default: STL name or 'stock')")
    ap.add_argument("--log", default=None, help="append the result to this CSV (e.g. logs/real_trials.csv)")
    ap.add_argument("--ask-result", action="store_true", help="real: ask 'success? y/n' afterwards and log it")
    args = ap.parse_args()

    obj = get_object(args.object)
    if args.mass:
        obj.mass = args.mass
    if args.friction:
        obj.friction = (args.friction, *obj.friction[1:])
    width = args.width or obj.grasp_width
    height = args.height or obj.height

    scene = None
    if args.backend == "sim":
        sx = args.x if args.x is not None else 0.5
        sy = args.y if args.y is not None else 0.0
        scene = SceneConfig(
            objects=[(obj, (sx, sy, None), np.radians(args.yaw) - np.pi / 2)],
            fingertip=FingertipConfig(args.fingertip) if args.fingertip else None,
            place_target=(args.place_x, args.place_y, args.table_z),
            table_z=args.table_z,
        )
    elif args.x is None or args.y is None:
        ap.error("--backend real needs --x and --y (object position in the robot base frame)")

    params = GraspParams(grasp_force=args.force, grasp_speed=args.grasp_speed, table_z=args.table_z)

    with make_robot(args, scene=scene) as robot:
        if args.backend == "sim":
            from sim.targets import target_from_sim

            robot.env.wait(0.3)
            target = target_from_sim(robot.env, obj)
        else:
            target = PickTarget(args.x, args.y, args.table_z + height / 2, height, width, np.radians(args.yaw), args.object)
        print(f"Target: {target}")
        robot.move_home()
        res = pick_and_place(robot, target, None if args.no_place else (args.place_x, args.place_y), params)
        robot.move_home()
        print(f"Result: grasp_reported={res.grasp_reported} width={res.width_after_grasp:.4f} "
              f"held_after_move={res.still_grasped_after_move} time={res.duration:.1f}s {res.error}")

        success = res.grasp_reported and res.still_grasped_after_move and not res.error
        if args.backend == "sim":
            p, _ = robot.env.object_pose(f"obj_{obj.name}")
            placed = np.linalg.norm(p[:2] - [args.place_x, args.place_y]) < 0.03
            success = success and (args.no_place or placed)
            print(f"Sim ground truth: object at {np.round(p, 3)} -> success={success}")
        if args.ask_result:
            success = input("Was it a success? [y/n]: ").strip().lower().startswith("y")
        if args.log:
            ft = args.fingertip_name or (args.fingertip and _common.Path(args.fingertip).stem) or "stock"
            ExperimentLogger(args.log).log(
                backend=args.backend, fingertip=ft, object=args.object, trial=0, success=success,
                duration_s=round(res.duration, 2), error=res.error,
                params={"force": args.force, "grasp_speed": args.grasp_speed, "width": width, "speed": robot.speed_factor},
            )
            print(f"Logged to {args.log}")
        if args.viewer:
            input("Done. Press Enter to close the viewer ...")


if __name__ == "__main__":
    main()
