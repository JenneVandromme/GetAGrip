"""Live hand detection (MediaPipe, 21 landmarks per hand) on the 3D ZED stream or any camera.

    uv run python scripts/hand_live.py                      # ZED 3D stream on this laptop (RGB + depth)
    uv run python scripts/hand_live.py --camera zed:wolf.local  # ZED served by zed_node/
    uv run python scripts/hand_live.py --camera zed-uvc     # ZED as 2D USB webcam (macOS / no CUDA)
    uv run python scripts/hand_live.py --camera 0           # laptop webcam

Keys in the window: d = depth panel, m = mirror view, b = boxes/labels, q / Esc = quit.
Needs: `uv sync --extra hands` and the model file (`uv run python scripts/fetch_assets.py`, once, online).
"""

import _common  # noqa: F401

import argparse
import time

import cv2
import numpy as np
from zed_live import depth_panel

from vision.camera import open_camera, supports_depth
from vision.hands import HandDetector, draw_hands, hand_camera_xyz


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="zed",
                    help="zed (USB 3D, default), zed:<host>, zed-uvc (2D USB), OpenCV index, replay:<dir>")
    ap.add_argument("--resolution", default="HD720", help="zed / zed-uvc: VGA | HD720 | HD1080 | 2K (default HD720)")
    ap.add_argument("--fps", type=int, default=30, help="zed / zed-uvc: requested frame rate (default 30)")
    ap.add_argument("--num-hands", type=int, default=2)
    ap.add_argument("--min-confidence", type=float, default=0.3)
    ap.add_argument("--stereo", action="store_true", help="zed-uvc: also show the right image")
    ap.add_argument("--depth", action="store_true", help="show side-by-side depth panel when depth is available")
    ap.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout [s] for zed:<host>")
    ap.add_argument("--width", type=int, default=1280, help="window width in pixels (default 1280)")
    args = ap.parse_args()

    kw = {}
    if args.camera.startswith("zed:"):
        kw["timeout"] = args.timeout
    elif args.camera == "zed" or args.camera.startswith("zed-uvc"):
        kw.update(resolution=args.resolution, fps=args.fps)
    cam = open_camera(args.camera, **kw)
    if args.camera.startswith("zed-uvc"):
        print(f"ZED found as USB camera index {cam.index}")
    det = HandDetector(num_hands=args.num_hands, min_confidence=args.min_confidence)
    mirror, boxes, show_depth = False, True, args.depth
    fps, t_prev = 0.0, time.perf_counter()
    win = "hands (q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        while True:
            try:
                if args.stereo and hasattr(cam, "read_pair"):
                    img, right = cam.read_pair()
                else:
                    img, right = cam.read(), None
            except Exception as e:
                print(f"read error: {e}", flush=True)
                time.sleep(0.2)
                continue
            depth = cam.read_depth() if supports_depth(cam) else None
            K = getattr(cam, "K", None)
            if mirror:
                img = cv2.flip(img, 1)
                if depth is not None:
                    depth = cv2.flip(depth, 1)
            det.mirrored = mirror
            hands = det(img)
            vis = draw_hands(img, hands, boxes=boxes, depth=depth, K=K)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            sides = ", ".join(f"{h.side}" for h in hands) or "none"
            tip_txt = ""
            if hands and depth is not None and K is not None:
                tip_xyz = hand_camera_xyz(hands[0], depth, K, index=8)
                if tip_xyz is not None:
                    tip_txt = f" | tip=({tip_xyz[0]:+.2f},{tip_xyz[1]:+.2f},{tip_xyz[2]:.2f})m"
            cv2.putText(vis, f"{fps:4.1f} fps | hands: {len(hands)} ({sides}){tip_txt} | d depth  m mirror  b boxes  q quit",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
            if right is not None:
                vis = np.hstack([vis, cv2.flip(right, 1) if mirror else right])
            elif show_depth and depth is not None:
                vis = np.hstack([vis, depth_panel(depth)])
            scale = args.width / vis.shape[1]
            if scale < 1:
                vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imshow(win, vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("d"):
                show_depth = not show_depth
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
