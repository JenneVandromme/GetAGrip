"""Detect object -> grasp pose (x, y, yaw, width) -> pick it with the Robot interface.

SIM (fully self-contained: rendered overhead camera + ArUco markers in the scene):
    uv run python scripts/vision_demo.py                       # detect + print vs ground truth
    uv run python scripts/vision_demo.py --execute --viewer    # ... and pick & place it

REAL (after scripts/calibrate_camera.py):
    uv run python scripts/vision_demo.py --backend real --camera 0 --object-height 0.05 --dry-run --execute
    uv run python scripts/vision_demo.py --camera 0 --detect-only --show     # just the camera + detection

Tuning colours: --color red|green|blue|yellow|orange|purple|any. Edit vision/detect.py COLOR_RANGES.
"""

import _common

_common.ensure_mjpython()

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from vision.calibration import DEFAULT_CALIB, MarkerRef, TableCalibration, calibrate  # noqa: E402
from vision.detect import draw_detections, make_detector, to_table  # noqa: E402
from vision.grasp import grasp_from_detection  # noqa: E402

# Markers in the sim scene (robot frame) and the overhead camera pose (see sim/scene.py).
SIM_MARKERS = [(0, (0.3, 0.3), 0.06), (1, (0.3, -0.3), 0.06), (2, (0.75, -0.3), 0.06), (3, (0.75, 0.3), 0.06)]
SIM_CAMERA_XY, SIM_CAMERA_HEIGHT = (0.5, 0.0), 1.0


def sim_marker_refs() -> dict[int, MarkerRef]:
    refs = {}
    for mid, (x, y), s in SIM_MARKERS:
        h = s / 2  # sim markers: top towards +x  -> TL corner at (+x, +y)
        refs[mid] = MarkerRef((x, y), [(x + h, y + h), (x + h, y - h), (x - h, y - h), (x - h, y + h)])
    return refs


def main() -> None:
    from robot.factory import add_robot_args, make_robot

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(ap)
    ap.add_argument("--camera", default=None, help="'sim' (default for sim), camera index, 'realsense', 'zed' (USB) or 'zed:<host>'")
    ap.add_argument("--calib", default=str(DEFAULT_CALIB))
    ap.add_argument("--detector", default="color", help="color | yolo (needs --extra detector)")
    ap.add_argument("--color", default="any")
    ap.add_argument("--object-height", type=float, default=None, help="real: object height [m] (sim: ground truth)")
    ap.add_argument("--objects", default="cube,cylinder,flat", help="sim: objects to scatter")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--execute", action="store_true", help="pick & place the first detection")
    ap.add_argument("--place-x", type=float, default=0.45)
    ap.add_argument("--place-y", type=float, default=0.25)
    ap.add_argument("--detect-only", action="store_true", help="no robot at all: camera + detection only")
    ap.add_argument("--show", action="store_true", help="show the annotated image in a window")
    ap.add_argument("--save", default="logs/vision_last.png")
    args = ap.parse_args()
    camera_spec = args.camera or ("sim" if args.backend == "sim" else "0")

    if args.detect_only and camera_spec != "sim":
        from vision.camera import open_camera

        calib = TableCalibration.load(args.calib) if Path(args.calib).exists() else None
        det = make_detector(args.detector, **({"color": args.color} if args.detector == "color" else {}))
        with open_camera(camera_spec) as cam:
            while True:
                img = cam.read()
                dets = det.detect(img)
                if calib:
                    dets = [to_table(d, calib, args.object_height or 0.0) for d in dets]
                cv2.imshow("detections (q to quit)", draw_detections(img, dets))
                if cv2.waitKey(30) & 0xFF == ord("q"):
                    return

    # ------------------------------------------------------------------ scene / robot
    scene, sim_objs = None, []
    if args.backend == "sim":
        from sim.objects import get_object
        from sim.scene import SceneConfig

        rng = np.random.default_rng(args.seed)
        slots = [(0.45, -0.15), (0.6, 0.05), (0.42, 0.12), (0.62, -0.2)]
        for i, name in enumerate(args.objects.split(",")):
            o = get_object(name)
            x, y = slots[i % len(slots)]
            sim_objs.append((o, (x + rng.uniform(-0.03, 0.03), y + rng.uniform(-0.03, 0.03), None), rng.uniform(-np.pi, np.pi)))
        scene = SceneConfig(objects=sim_objs, aruco_markers=SIM_MARKERS, place_target=(args.place_x, args.place_y, 0))

    with make_robot(args, scene=scene) as robot:
        # Capture pose: get the arm out of the camera view (sim: rotate base 90 deg).
        if args.backend == "sim":
            robot.env.wait(0.3)
            q_clear = robot.kin.home.copy()
            q_clear[0] = np.pi / 2
            robot.move_joints(q_clear)
            from vision.camera import SimCamera

            cam = SimCamera(robot.env)
            img = cam.read()
            calib = calibrate(img, sim_marker_refs(), camera_xy=SIM_CAMERA_XY, camera_height=SIM_CAMERA_HEIGHT)
            print(f"Sim calibration from rendered markers: RMS {calib.rms_error_mm:.2f} mm")
        else:
            from vision.camera import open_camera

            if not Path(args.calib).exists():
                raise SystemExit(f"No calibration at {args.calib}. Run scripts/calibrate_camera.py first.")
            calib = TableCalibration.load(args.calib)
            with open_camera(camera_spec) as cam:
                img = cam.read()

        detector = make_detector(args.detector, **({"color": args.color} if args.detector == "color" else {}))
        dets = detector.detect(img)
        if not dets:
            raise SystemExit("No objects detected. Try --color, better light, or tune COLOR_RANGES.")

        gt = {}
        if args.backend == "sim":
            gt = {o.name: (robot.env.object_pose(f"obj_{o.name}")[0], o) for o, _, _ in sim_objs}
        for d in dets:
            h = args.object_height
            if h is None and gt:  # sim: take the height of the nearest ground-truth object (vision is 2D)
                guess = to_table(d, calib, 0.0)
                name = min(gt, key=lambda n: np.linalg.norm(gt[n][0][:2] - guess.xy))
                h = gt[name][1].height
            to_table(d, calib, h or 0.05)
            d.score = h or 0.05  # stash the height used
        for i, d in enumerate(dets):
            line = f"[{i}] {d.label}: xy=({d.xy[0]:.3f}, {d.xy[1]:.3f}) width={d.width * 1000:.1f}mm " \
                   f"length={d.length * 1000:.1f}mm closing_yaw={np.degrees(d.closing_yaw):.0f}deg"
            if gt:
                name = min(gt, key=lambda n: np.linalg.norm(gt[n][0][:2] - d.xy))
                err = np.linalg.norm(gt[name][0][:2] - d.xy) * 1000
                line += f"   | ground truth {name}: error {err:.1f} mm, true width {gt[name][1].grasp_width * 1000:.0f}mm"
            print(line)

        vis = draw_detections(img, dets)
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.save, vis)
        print(f"Annotated image: {args.save}")
        if args.show:
            _common.show_image("detections", vis, args.save)

        if args.execute:
            from tasks.pick_place import GraspParams, pick_and_place

            target = grasp_from_detection(dets[0], dets[0].score, args.table_z)
            print(f"Picking {target}")
            res = pick_and_place(robot, target, (args.place_x, args.place_y), GraspParams(table_z=args.table_z))
            print(f"Result: grasp={res.grasp_reported} held={res.still_grasped_after_move} {res.error}")
            if args.backend == "sim":
                for name, (_, o) in gt.items():
                    print(f"  {name} now at {np.round(robot.env.object_pose('obj_' + name)[0], 3)}")
            robot.move_home()


if __name__ == "__main__":
    main()
