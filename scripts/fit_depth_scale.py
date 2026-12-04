"""Fit a ZED depth correction so depth agrees with the arm-based camera calibration (table.json).

    uv run python scripts/fit_depth_scale.py --camera zed          # measure only
    uv run python scripts/fit_depth_scale.py --camera zed --save   # write depth_scale/offset into table.json

Uses every table pixel inside the detection ROI (vision/calib/roi.json): depth the ZED measures vs the depth the table plane should have from
T_base_cam + table_z. Flat things on the table are fine; the camera must be free (stop perception_node).
Rerun after every new calibrate_click / calibrate_camera (they reset the correction to none).
"""

from __future__ import annotations

try:
    import _common  # noqa: F401
except ImportError:
    from scripts import _common  # noqa: F401

import argparse

import numpy as np

from vision.calibration import DEFAULT_CALIB, TableCalibration
from vision.camera import open_camera
from vision.locate import Locator
from vision.roi import load_optional_roi


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="zed")
    p.add_argument("--calib", default=str(DEFAULT_CALIB))
    p.add_argument("--save", action="store_true", help="write the fit into the calibration file")
    a = p.parse_args()

    cal = TableCalibration.load(a.calib)
    print(f"current correction: depth * {cal.depth_scale:.4f} {cal.depth_offset * 1000:+.1f} mm")
    raw = TableCalibration.load(a.calib)
    raw.depth_scale, raw.depth_offset = 1.0, 0.0
    cam = open_camera(a.camera)
    for _ in range(5):
        cam.read()
    depths = []
    for _ in range(7):
        cam.read()
        depths.append(cam.read_depth())
    cam.close()
    with np.errstate(invalid="ignore"):
        D = np.nanmedian(np.stack(depths), axis=0)

    loc = Locator(raw)
    T = np.asarray(raw.T_base_cam, float)
    R, t = T[:3, :3], T[:3, 3]
    K = np.asarray(cam.K, float)
    h, w = D.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays_b = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1) @ R.T
    expected = (raw.table_z - t[2]) / rays_b[..., 2]  # optical-axis depth where the ray meets the table plane
    P, plane_xy = loc.geometry(D, K)
    with np.errstate(invalid="ignore"):
        near = np.abs(P[..., 2] - raw.table_z) < 0.08
    m = loc._in_workspace(P, plane_xy) & np.isfinite(D) & (D > 0) & (expected > 0) & near
    roi = load_optional_roi()  # fit only where the objects are: the error grows with range, a whole-field fit overshoots there
    if roi is not None:
        m &= roi.mask(D.shape)
    x, y = expected[m], D[m]
    if x.size < 5000:
        raise SystemExit(f"only {x.size} table pixels found: camera moved, or calibration far off?")
    for _ in range(4):  # robust line fit: measured = a * expected + b
        a_, b_ = np.polyfit(x, y, 1)
        r = y - (a_ * x + b_)
        keep = np.abs(r) < 2.5 * r.std()
        x, y = x[keep], y[keep]
    scale, offset = 1.0 / a_, -b_ / a_
    res = (y * scale + offset) - x
    print(f"{x.size} table pixels, expected depth {x.min():.2f}..{x.max():.2f} m")
    print(f"raw: measured = {a_:.4f} * expected {b_ * 1000:+.1f} mm   ->  "
          f"correction: depth * {scale:.4f} {offset * 1000:+.1f} mm  (residual {res.std() * 1000:.1f} mm)")
    for lo, hi in ((0.5, 0.75), (0.75, 0.9), (0.9, 1.1), (1.1, 1.5)):
        b = (x > lo) & (x < hi)
        if b.sum() > 500:
            print(f"  {lo:.2f}-{hi:.2f} m: raw error {np.median(y[b] - x[b]) * 1000:+6.1f} mm -> "
                  f"corrected {np.median(res[b]) * 1000:+5.1f} mm")
    if a.save:
        cal.depth_scale, cal.depth_offset = float(scale), float(offset)
        print(f"saved to {cal.save(a.calib)}")
    else:
        print("not saved (add --save)")


if __name__ == "__main__":
    main()
