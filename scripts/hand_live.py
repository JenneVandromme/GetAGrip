"""Live hand detection (MediaPipe, 21 landmarks per hand) on the ZED or any camera. No CUDA needed.

    uv run python scripts/hand_live.py                      # ZED 2i over USB (left image)
    uv run python scripts/hand_live.py --camera 1           # another webcam (OpenCV index)
    uv run python scripts/hand_live.py --stereo             # show the ZED's left AND right image (hands on left)

Keys in the window: m = mirror view, b = boxes/labels, q / Esc = quit.
Needs: `uv sync --extra hands` and the model file (`uv run python scripts/fetch_assets.py`, once, online).
"""

import _common  # noqa: F401

import argparse
import time

import cv2
import numpy as np

from vision.camera import open_camera
from vision.hands import HandDetector, draw_hands


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="zed-uvc",
                    help="zed-uvc (ZED as USB webcam, default), zed-uvc:<index>, an OpenCV index, zed:<host>, replay:<dir>")
    ap.add_argument("--resolution", default="HD720", help="zed-uvc only: VGA | HD720 | HD1080 | 2K (default HD720)")
    ap.add_argument("--fps", type=int, default=30, help="zed-uvc only: requested frame rate (default 30)")
    ap.add_argument("--num-hands", type=int, default=2)
    ap.add_argument("--min-confidence", type=float, default=0.3)
    ap.add_argument("--stereo", action="store_true", help="zed-uvc: also show the right image")
    ap.add_argument("--width", type=int, default=1280, help="window width in pixels (default 1280)")
    args = ap.parse_args()

    kw = {"resolution": args.resolution, "fps": args.fps} if args.camera.startswith("zed-uvc") else {}
    cam = open_camera(args.camera, **kw)
    if args.camera.startswith("zed-uvc"):
        print(f"ZED found as USB camera index {cam.index}")
    det = HandDetector(num_hands=args.num_hands, min_confidence=args.min_confidence)
    mirror, boxes = False, True
    fps, t_prev = 0.0, time.perf_counter()
    win = "hands (q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        while True:
            if args.stereo and hasattr(cam, "read_pair"):
                img, right = cam.read_pair()
            else:
                img, right = cam.read(), None
            if mirror:
                img = cv2.flip(img, 1)
            det.mirrored = mirror
            hands = det(img)
            vis = draw_hands(img, hands, boxes=boxes)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            sides = ", ".join(f"{h.side}" for h in hands) or "none"
            cv2.putText(vis, f"{fps:4.1f} fps | hands: {len(hands)} ({sides}) | m mirror  b boxes  q quit",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            if right is not None:
                vis = np.hstack([vis, cv2.flip(right, 1) if mirror else right])
            scale = args.width / vis.shape[1]
            if scale < 1:
                vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imshow(win, vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("m"):
                mirror = not mirror
            if k == ord("b"):
                boxes = not boxes
    finally:
        det.close()
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
