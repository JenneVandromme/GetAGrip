"""Why does the scan see nothing? One frame, every YOLOE segment, and which filter drops it.

    uv run python scripts/vision_debug.py --camera zed [--conf 0.05]

Needs the camera free (stop perception_node first). Writes logs/vision_debug.jpg.
"""

from __future__ import annotations

try:
    import _common  # noqa: F401
except ImportError:
    from scripts import _common  # noqa: F401

import argparse

import cv2
import numpy as np

from vision.calibration import DEFAULT_CALIB, TableCalibration
from vision.camera import open_camera
from vision.learned import YoloeSegmenter
from vision.locate import Locator


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--camera", default="zed")
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--out", default=str(_common.REPO_ROOT / "logs" / "vision_debug.jpg"))
    a = p.parse_args()

    calib = TableCalibration.load(DEFAULT_CALIB)
    cam = open_camera(a.camera)
    for _ in range(5):  # let exposure settle
        img = cam.read()
    depth, K = cam.read_depth(), cam.K
    seg = YoloeSegmenter(conf=a.conf)
    loc = Locator(calib, segmenter=seg, workspace=((-0.8, 0.8), (-1.0, 0.8)))

    print(f"image {img.shape[1]}x{img.shape[0]}, calib image_size {calib.image_size}")
    ok = np.isfinite(depth) & (depth > 0)
    print(f"depth valid {ok.mean():.0%}, median {np.nanmedian(np.where(ok, depth, np.nan)):.3f} m")
    P, plane_xy = loc.geometry(depth, K)
    hgt = P[..., 2] - calib.table_z
    h, w = hgt.shape
    centre = hgt[h // 3: 2 * h // 3, w // 3: 2 * w // 3]
    print(f"height above table, image centre: median {np.nanmedian(centre) * 1000:+.0f} mm "
          f"(table ~0; far off -> calibration/camera moved)")
    ws = loc._in_workspace(P, plane_xy)
    print(f"pixels in workspace: {ws.mean():.0%}")

    segs = seg.segment(img)
    print(f"\nYOLOE raw segments at conf>={a.conf}: {len(segs)}")
    vis = img.copy()
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    for lbl, sc, m in segs:
        m_ws = m & ws
        d = loc.measure(m_ws, lbl, sc, lab, P, plane_xy, hgt) if m_ws.any() else None
        mh = np.nanmedian(np.where(m, hgt, np.nan)) * 1000 if m.any() else float("nan")
        xy = np.nanmedian(plane_xy[m], axis=0) if m.any() else (np.nan, np.nan)
        why = "KEPT" if d is not None else ("outside workspace" if not m_ws.any() else "measure() rejected (size/height/depth)")
        if d is not None and sc < 0.35:
            why = "kept by locator, but DROPPED by node conf 0.35"
        print(f"  {lbl:16s} conf {sc:.2f}  px {int(m.sum()):6d}  xy ({xy[0]:+.2f},{xy[1]:+.2f})  "
              f"h {mh:+.0f} mm  -> {why}")
        if d is None and m_ws.any():  # re-measure with every bound off, to see which one failed
            import vision.locate as vl
            keep = (vl.fits_object_bounds, loc.min_area_m2, loc.min_depth_coverage, loc.max_height)
            vl.fits_object_bounds = lambda *_a, **_k: True
            loc.min_area_m2, loc.min_depth_coverage, loc.max_height = 0.0, 0.0, 9.0
            try:
                r = loc.measure(m_ws, lbl, sc, lab, P, plane_xy, hgt)
            finally:
                vl.fits_object_bounds, loc.min_area_m2, loc.min_depth_coverage, loc.max_height = keep
            if r is None:
                print("      still rejected with bounds off -> tiny blob / centre outside workspace / < 0.15 m from base")
            else:
                print(f"      measured: area {r.area_m2 * 1e4:.0f} cm2, {r.length * 1000:.0f}x{r.width * 1000:.0f} mm, "
                      f"top {r.height * 1000:.0f} mm, depth {r.depth_coverage:.0%}, centre ({r.xy[0]:+.3f},{r.xy[1]:+.3f})")
                print(f"      limits {lbl}: height {vl.HEIGHT_RANGE.get(lbl)}  size (area m2 lo,hi, min short, max long) "
                      f"{vl.SIZE_RANGE.get(lbl)}  depth>={loc.min_depth_coverage}  max_h {loc.max_height}")
        ys, xs = np.nonzero(m)
        col = (0, 255, 0) if d is not None else (0, 0, 255)
        vis[m] = (0.6 * vis[m] + 0.4 * np.array(col)).astype(np.uint8)
        cv2.putText(vis, f"{lbl} {sc:.2f}", (int(xs.mean()), int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    cv2.imwrite(a.out, vis)
    print(f"\nannotated image: {a.out}")
    cam.close()


if __name__ == "__main__":
    main()
