"""Live ZED feed + optional YOLOE segmentation + depth panel (no table calibration needed).

    uv run python scripts/zed_live.py                         # zed:wolf.local + live YOLOE segmentation
    uv run python scripts/zed_live.py --camera zed            # ZED plugged into this laptop over USB
    uv run python scripts/zed_live.py --no-seg --depth        # raw RGB + depth colormap

Keys in the window: s = toggle YOLOE segmentation, d = toggle depth panel, r = draw/save ROI, q / Esc = quit.
"""

import _common  # noqa: F401

import argparse
import time

import cv2
import numpy as np

from vision.camera import open_camera
from vision.locate import filter_segments_by_depth
from vision.overlay import detections_to_segments, draw_segments
from vision.roi import DEFAULT_ROI, load_optional_roi, parse_roi, select_roi_interactive

def depth_panel(depth: np.ndarray, min_m: float = 0.3, max_m: float = 2.0) -> np.ndarray:
    """Colourised depth map [m] with invalid pixels blacked out."""
    norm = np.nan_to_num(np.clip((depth - min_m) / (max_m - min_m), 0.0, 1.0), nan=0.0)
    col = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    col[~np.isfinite(depth)] = 0
    return col


def open_live_camera(spec: str, timeout: float):
    kw = {"timeout": timeout} if spec.startswith("zed:") else {}
    return open_camera(spec, **kw)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="zed:wolf.local", help="zed:wolf.local (default), zed (USB), 0, ...")
    ap.add_argument("--no-seg", action="store_true", help="start without YOLOE segmentation (toggle with 's')")
    ap.add_argument("--depth", action="store_true", help="show side-by-side depth panel (toggle with 'd')")
    ap.add_argument("--weights", default="yoloe-26s-seg.pt")
    ap.add_argument("--conf", type=float, default=0.35, help="YOLOE confidence threshold (default 0.35)")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLOE inference size")
    ap.add_argument("--roi", type=float, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                    help="normalized (0..1) object-detection ROI rect (default: vision/calib/roi.json if present)")
    ap.add_argument("--no-roi", action="store_true", help="disable image ROI filter")
    ap.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout [s] for zed:<host>")
    args = ap.parse_args()

    roi = None if args.no_roi else (parse_roi(args.roi) if args.roi is not None else load_optional_roi())

    seg_kw = {"weights": args.weights, "conf": args.conf, "imgsz": args.imgsz}

    def make_pipeline(cam):
        """(live detector, raw segmenter): the calibrated pipeline shared with the perception node when a table
        calibration exists, else just the segmenter (raw masks, no 3D)."""
        from vision.live import open_live_detector

        live = open_live_detector(cam, roi=roi, seg_kw=seg_kw)
        if live is not None:
            return live, None
        from vision.learned import YoloeSegmenter

        return None, YoloeSegmenter(**seg_kw)

    use_seg = not args.no_seg
    show_depth = args.depth
    live = segmenter = None

    win = f"ZED live ({args.camera}) [s: seg, d: depth, r: roi, q: quit]"
    with open_live_camera(args.camera, args.timeout) as cam:
        if use_seg:
            live, segmenter = make_pipeline(cam)
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1600 if show_depth else 1280, 450 if show_depth else 720)
        while True:
            t0 = time.time()
            try:
                img = cam.read()
            except Exception as e:
                print(f"read error: {e}", flush=True)
                time.sleep(0.2)
                continue
            t1 = time.time()
            depth = cam.read_depth() if hasattr(cam, "read_depth") else None
            dets = []
            if use_seg and live is not None:  # same path as the perception node: Locator + tracking + colour rule
                if depth is not None or getattr(cam, "is_fairino_sim", False):
                    dets = detections_to_segments(live.update(img, depth, getattr(cam, "K", None)), img.shape[:2])
            elif use_seg and segmenter is not None:
                dets = segmenter.segment(img, roi=roi)
                if dets and depth is not None:
                    dets = filter_segments_by_depth(dets, depth, getattr(cam, "K", None))
            t2 = time.time()

            vis = draw_segments(img, dets, depth) if use_seg else img.copy()
            if roi is not None:
                roi.draw(vis)
            if show_depth and depth is not None:
                vis = np.hstack([vis, depth_panel(depth)])

            seg_info = f"{len(dets)} objs  seg {t2 - t1:.1f}s" if use_seg else "seg OFF"
            hud = f"{args.camera}  read {t1 - t0:.1f}s  {seg_info}  [s: seg, d: depth, r: roi, q: quit]"
            cv2.putText(vis, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(vis, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(win, vis)

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord("d"):
                show_depth = not show_depth
                cv2.resizeWindow(win, 1600 if show_depth else 1280, 450 if show_depth else 720)
            if k == ord("r"):
                new_roi = select_roi_interactive(img)
                if new_roi is not None:
                    roi = new_roi
                    if live is not None:
                        live.locator.set_roi(new_roi)
                        live.reset()
                    roi.save(DEFAULT_ROI)
                    print(f"Saved object ROI {roi.rect} -> {DEFAULT_ROI}", flush=True)
            if k == ord("s"):
                use_seg = not use_seg
                if use_seg and live is None and segmenter is None:
                    live, segmenter = make_pipeline(cam)


if __name__ == "__main__":
    main()
