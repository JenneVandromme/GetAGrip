"""Locate the challenge objects in 3D (robot base frame) from the ZED.

Order on site (camera fixed, ZED node running on the Jetson):
  1. calibrate:   uv run python scripts/calibrate_camera.py --camera zed:<host> --sheet-origin X Y --sheet-yaw -90
  2. background:  clear the table (sheet may stay), then
                  uv run python scripts/locate_objects.py --camera zed:<host> --background
  3. run:         uv run python scripts/locate_objects.py --camera zed:<host> --show
                  -> prints objects, writes logs/objects.json + logs/objects.png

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
import json
import time
from pathlib import Path

import cv2
import numpy as np

from vision.calibration import DEFAULT_CALIB, TableCalibration
from vision.camera import open_camera
from vision.locate import DEFAULT_BACKGROUND, DEFAULT_PROTOTYPES, Background, Locator, draw, enroll, to_dict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", required=True, help="zed:<host>[:port] or realsense")
    ap.add_argument("--calib", default=str(DEFAULT_CALIB))
    ap.add_argument("--bg", default=str(DEFAULT_BACKGROUND))
    ap.add_argument("--seg", default="yoloe", choices=["yoloe", "background"])
    ap.add_argument("--weights", default="yoloe-26s-seg.pt")
    ap.add_argument("--conf", type=float, default=0.15, help="YOLOE confidence threshold")
    ap.add_argument("--background", action="store_true", help="capture the EMPTY table as background, then exit")
    ap.add_argument("--enroll", metavar="LABEL", help="learn the prototype of the single object on the table")
    ap.add_argument("--frames", type=int, default=10, help="frames for --background / --enroll")
    ap.add_argument("--color-thresh", type=float, default=18.0, help="Lab distance to the background = object")
    ap.add_argument("--min-height", type=float, default=0.008, help="height above table = object [m]")
    ap.add_argument("--workspace", type=float, nargs=4, default=[0.15, 1.0, -0.6, 0.6], metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("--show", action="store_true", help="live window (q quits)")
    ap.add_argument("--out", default="logs/objects.json")
    args = ap.parse_args()

    with open_camera(args.camera) as cam:
        if args.background:
            frames = [cam.read() for _ in range(args.frames)]
            print(f"Saved background {Background.capture(frames).save(args.bg)}")
            return

        calib = TableCalibration.load(args.calib)
        bg = Background.load(args.bg) if Path(args.bg).exists() else None
        seg = None
        if args.seg == "yoloe":
            from vision.learned import YoloeSegmenter

            seg = YoloeSegmenter(args.weights, conf=args.conf)
        elif bg is None:
            print("WARNING: no background: flat objects (napkin, onderleggertje) will be missed. Run --background.")
        (x0, x1, y0, y1) = args.workspace
        loc = Locator(calib, bg, workspace=((x0, x1), (y0, y1)), min_height=args.min_height,
                      color_thresh=args.color_thresh, segmenter=seg)

        def grab():
            img = cam.read()
            return img, loc.locate(img, cam.read_depth(), cam.K)

        if args.enroll:
            if seg is not None:
                raise SystemExit("--enroll is for --seg background (YOLOE labels come from the text prompts)")
            runs = [grab()[1] for _ in range(args.frames)]
            p = enroll(args.enroll, runs, DEFAULT_PROTOTYPES)
            print(f"Enrolled {args.enroll}: {p} -> {DEFAULT_PROTOTYPES}")
            return

        while True:
            t0 = time.time()
            img, dets = grab()
            res = [to_dict(d, calib.table_z) for d in dets]
            for i, r in enumerate(res):
                print(f"[{i}] {r['label']:15s} score {r['score']:.2f}  xy=({r['x']:.3f}, {r['y']:.3f}) "
                      f"h={r['height'] * 1000:.0f}mm  {r['length'] * 1000:.0f}x{r['width'] * 1000:.0f}mm  "
                      f"closing_yaw={np.degrees(r['closing_yaw']):.0f}deg")
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps({"t": time.time(), "objects": res}, indent=2))
            vis = draw(img, dets)
            cv2.imwrite(str(Path(args.out).with_suffix(".png")), vis)
            print(f"-- {len(res)} objects, {time.time() - t0:.2f}s -> {args.out}")
            if not args.show:
                return
            cv2.imshow("objects (q quits)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return


if __name__ == "__main__":
    main()
