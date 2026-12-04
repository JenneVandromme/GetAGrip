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
from vision.roi import DEFAULT_ROI, load_optional_roi, parse_roi, select_roi_interactive

COLORS = {
    "coffee_cup": (255, 255, 0),
    "paper_plate": (0, 255, 0),
    "paper_napkin": (0, 165, 255),
    "onderleggertje": (255, 0, 255),
}


def draw_segmentation(img: np.ndarray, dets: list[tuple[str, float, np.ndarray]],
                      depth: np.ndarray | None) -> np.ndarray:
    """Overlay translucent YOLOE masks, contours, label/confidence, and median depth."""
    if not dets:
        return img.copy()
    overlay = img.copy()
    for lbl, _, mask in dets:
        overlay[mask] = COLORS.get(lbl, (0, 255, 255))
    vis = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    for idx, (lbl, sc, mask) in enumerate(dets):
        col = COLORS.get(lbl, (0, 255, 255))
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, col, 2)
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        d_txt = ""
        if depth is not None:
            vals = depth[mask]
            vals = vals[np.isfinite(vals)]
            if len(vals) > 0:
                d_txt = f" {np.median(vals):.2f}m"
        pos = (max(10, int(xs.mean()) - 70), max(25, int(ys.mean())))
        txt = f"{idx}:{lbl} {sc:.2f}{d_txt}"
        cv2.putText(vis, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(vis, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis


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

    def make_seg():
        from vision.learned import YoloeSegmenter

        return YoloeSegmenter(weights=args.weights, conf=args.conf, imgsz=args.imgsz)

    use_seg = not args.no_seg
    show_depth = args.depth
    segmenter = make_seg() if use_seg else None

    win = f"ZED live ({args.camera}) [s: seg, d: depth, r: roi, q: quit]"
    with open_live_camera(args.camera, args.timeout) as cam:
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
            dets = segmenter.segment(img, roi=roi) if use_seg and segmenter is not None else []
            if dets and depth is not None:
                dets = filter_segments_by_depth(dets, depth, getattr(cam, "K", None))
            t2 = time.time()

            vis = draw_segmentation(img, dets, depth) if use_seg else img.copy()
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
                    roi.save(DEFAULT_ROI)
                    print(f"Saved object ROI {roi.rect} -> {DEFAULT_ROI}", flush=True)
            if k == ord("s"):
                use_seg = not use_seg
                if use_seg and segmenter is None:
                    segmenter = make_seg()


if __name__ == "__main__":
    main()
