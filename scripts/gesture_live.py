"""Live hand-gesture recognition: clap, triple tap (on the table), wave left->right / right->left.

    uv run python scripts/gesture_live.py                   # laptop webcam (index 0), mirrored selfie view
    uv run python scripts/gesture_live.py --camera 1        # another webcam
    uv run python scripts/gesture_live.py --camera zed-uvc  # the ZED over USB

Recognised gestures are printed in the terminal and shown big in the window.
Keys: m = mirror on/off (left/right is as seen in the window), q / Esc = quit.
Logic: vision/gestures.py. Needs `uv sync --extra hands` + model (`scripts/fetch_assets.py`).
"""

import _common  # noqa: F401

import argparse
import time

import cv2

from vision.camera import open_camera
from vision.gestures import GestureRecognizer
from vision.hands import HandDetector, draw_hands

NAMES = {"clap": "CLAP", "triple_tap": "TRIPLE TAP", "wave_left_to_right": "WAVE LEFT -> RIGHT",
         "wave_right_to_left": "WAVE RIGHT -> LEFT"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help="OpenCV index (default 0 = laptop cam), zed-uvc, replay:<dir>")
    ap.add_argument("--no-mirror", action="store_true", help="don't mirror the image (default: selfie view)")
    args = ap.parse_args()

    cam = open_camera(args.camera)
    det = HandDetector(num_hands=2, min_confidence=0.5)
    rec = GestureRecognizer()
    mirror = not args.no_mirror
    banner, t_banner = "", -10.0
    win = "gestures (q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print("Show your hands. Gestures: clap, triple tap, wave left->right.")
    try:
        while True:
            img = cam.read()
            if mirror:
                img = cv2.flip(img, 1)
            det.mirrored = mirror
            t = time.perf_counter()
            hands = det(img, t)
            for g in rec.update(hands, t, img.shape[1]):
                banner, t_banner = NAMES.get(g, g), t
                print(f"[{time.strftime('%H:%M:%S')}] gesture: {banner}", flush=True)
            vis = draw_hands(img, hands, boxes=False)
            cv2.putText(vis, f"hands: {len(hands)}  {rec.debug}  | m mirror  q quit", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            if t - t_banner < 1.5:
                h, w = vis.shape[:2]
                (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 5)
                org = ((w - tw) // 2, h // 2)
                cv2.rectangle(vis, (org[0] - 20, org[1] - th - 20), (org[0] + tw + 20, org[1] + 20), (0, 0, 0), -1)
                cv2.putText(vis, banner, org, cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 5, cv2.LINE_AA)
            cv2.imshow(win, vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("m"):
                mirror = not mirror
    finally:
        det.close()
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
