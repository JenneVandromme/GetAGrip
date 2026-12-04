"""Locate the challenge objects in 3D (robot base frame) from the ZED.

Order on site (camera fixed; ZED on this laptop: --camera zed, see docs/ZED.md; or on the Jetson: zed:<host>):
  1. calibrate:   ChArUco board flat in view: uv run python scripts/calibrate_camera.py --camera zed  (see --help)
  2. background:  clear the table (board may stay), then
                  uv run python scripts/locate_objects.py --camera zed:<host> --background
  3. run:         uv run python scripts/locate_objects.py --camera zed:<host> --show
                  -> prints objects, writes logs/objects.json (schema: vision/api.py) + logs/objects.png
  From Python (arm code): vision.api.ObjectLocator(...).get_objects() -> list[SeenObject]

Segmentation (--seg):
  yoloe       (default) Ultralytics YOLOE open-vocabulary instance segmentation with text prompts
              (vision/learned.py PROMPTS). Splits touching objects. Needs `uv sync --extra detector`
              and `uv run python scripts/fetch_assets.py --yoloe` once with internet. No background needed.
  background  empty-table difference + depth, labels by nearest prototype. Needs step 2; improve labels with
              --enroll <label> (one object alone on the table). Fallback when YOLOE misses objects.

<host> = the Jetson (USB link: wendyos-hackathon-device-16.local or its 169.254.x.x address).
"""

import _common  # noqa: F401

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from vision.api import ObjectLocator, save_json
from vision.calibration import DEFAULT_CALIB
from vision.camera import open_camera
from vision.locate import DEFAULT_BACKGROUND, DEFAULT_PROTOTYPES, Background, draw, enroll


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", required=True, help="zed (USB on this laptop), zed:<host>[:port] (Jetson node) or realsense")
    ap.add_argument("--calib", default=str(DEFAULT_CALIB))
    ap.add_argument("--bg", default=str(DEFAULT_BACKGROUND))
    ap.add_argument("--seg", default="yoloe", choices=["yoloe", "background"])
    ap.add_argument("--weights", default="yoloe-26s-seg.pt")
    ap.add_argument("--conf", type=float, default=0.35, help="YOLOE confidence threshold (default 0.35)")
    ap.add_argument("--frames", type=int, default=3, help="frames to average/stabilize per detection (default 3)")
    ap.add_argument("--background", action="store_true", help="capture the EMPTY table as background, then exit")
    ap.add_argument("--enroll", metavar="LABEL", help="learn the prototype of the single object on the table")
    ap.add_argument("--calib-frames", type=int, default=10, help="frames for --background / --enroll")
    ap.add_argument("--color-thresh", type=float, default=18.0, help="Lab distance to the background = object")
    ap.add_argument("--min-height", type=float, default=0.008, help="height above table = object [m]")
    ap.add_argument("--workspace", type=float, nargs=4, default=[-0.8, 1.0, -1.0, 0.8], metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("--roi", type=float, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                    help="normalized (0..1) object-detection ROI rect (default: vision/calib/roi.json if present)")
    ap.add_argument("--no-roi", action="store_true", help="disable image ROI filter")
    ap.add_argument("--show", action="store_true", help="live window (q quits)")
    ap.add_argument("--out", default="logs/objects.json")
    args = ap.parse_args()

    with open_camera(args.camera) as cam:
        if args.background:
            frames = [cam.read() for _ in range(args.calib_frames)]
            print(f"Saved background {Background.capture(frames).save(args.bg)}")
            return

        (x0, x1, y0, y1) = args.workspace
        roi_arg = False if args.no_roi else (tuple(args.roi) if args.roi is not None else "auto")
        vision = ObjectLocator(cam, calib=args.calib, seg=args.seg,
                               seg_kw={"weights": args.weights, "conf": args.conf}, background=args.bg,
                               frames=1 if args.enroll else args.frames,
                               workspace=((x0, x1), (y0, y1)), min_height=args.min_height,
                               color_thresh=args.color_thresh, roi=roi_arg)

        if args.enroll:
            if args.seg != "background":
                raise SystemExit("--enroll is for --seg background (YOLOE labels come from the text prompts)")
            runs = []
            for _ in range(args.calib_frames):
                vision.get_objects(frames=1)
                runs.append(vision.last_detections)
            print(f"Enrolled {args.enroll}: {enroll(args.enroll, runs, DEFAULT_PROTOTYPES)} -> {DEFAULT_PROTOTYPES}")
            return

        while True:
            t0 = time.time()
            objs = vision.get_objects()
            for i, o in enumerate(objs):
                x, y, z = o.position
                yaw = "round" if o.yaw is None else f"yaw={np.degrees(o.yaw):.0f}deg"
                flag = f"  (model said {o.model_label})" if o.relabelled else ""
                print(f"[{i}] {o.label:15s} conf {o.confidence:.2f}  top=({x:.3f}, {y:.3f}, {z:.3f})  "
                      f"{o.length * 1000:.0f}x{o.width * 1000:.0f}x{o.height * 1000:.0f}mm  {yaw}{flag}")
            save_json(objs, args.out)
            vis = draw(vision.last_image, vision.last_detections)
            if vision.roi is not None:
                vision.roi.draw(vis)
            cv2.imwrite(str(Path(args.out).with_suffix(".png")), vis)
            print(f"-- {len(objs)} objects, {time.time() - t0:.2f}s -> {args.out}")
            if not args.show:
                return
            cv2.imshow("objects (q quits)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return


if __name__ == "__main__":
    main()
