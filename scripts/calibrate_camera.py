"""Calibrate the camera against the team's ChArUco board (calib.io 5x7, 40 mm checkers, ArUco 4x4).

Lay the board flat on the table in view (whole board visible), then one of:

  A. No robot (robot frame := board frame: origin = board centre, +X right / +Y up the page with the
     calib.io text on the left, z up). Positions come out relative to the board:
        uv run python scripts/calibrate_camera.py --camera zed
  B. Board pose measured in the robot base frame (centre X Y, angle of the board's +X in degrees;
     -90 = top of the page pointing away from the robot):
        uv run python scripts/calibrate_camera.py --camera zed --board-origin 0.50 0.00 --board-yaw -90
  C. TCP touched on 2+ board corners (ids: see vision/calib/table_check.png; 0 = top-right, 23 = bottom-left),
     XY read with scripts/fairino_check.py; the board pose is fitted:
        uv run python scripts/calibrate_camera.py --camera zed --corner 0 0.561 0.103 --corner 23 0.459 -0.097

--table-z Z: z of the board surface in the robot frame (default 0 = the board's own plane).
--camera: zed (USB), zed:<host> (Jetson node), or "replay:data/<session>/board_*.npz" (recorded frames).
Corner pixels are averaged over --frames frames. Saves vision/calib/table.json and table_check.png
(green = detected corners, magenta = all 24 corners re-projected through the solved camera pose).
"""

import _common  # noqa: F401

import argparse

import cv2
import numpy as np

from vision.calibration import DEFAULT_CALIB, calibrate_board, detect_board, draw_board, fit_board_pose
from vision.camera import open_camera


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="zed")
    ap.add_argument("--board-origin", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"))
    ap.add_argument("--board-yaw", type=float, default=0.0, help="angle of the board's +X in the robot frame [deg]")
    ap.add_argument("--corner", type=float, nargs=3, action="append", metavar=("ID", "X", "Y"),
                    help="robot XY of a touched board corner (repeat, >= 2)")
    ap.add_argument("--table-z", type=float, default=0.0)
    ap.add_argument("--frames", type=int, default=10, help="average corner pixels over N frames")
    ap.add_argument("--out", default=str(DEFAULT_CALIB))
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    origin, yaw = np.array(args.board_origin), np.radians(args.board_yaw)
    if args.corner:
        origin, yaw, rms = fit_board_pose({int(i): (x, y) for i, x, y in args.corner})
        print(f"Board pose from {len(args.corner)} touched corners: origin {np.round(origin, 4)} m, "
              f"yaw {np.degrees(yaw):.2f} deg, fit RMS {rms * 1000:.1f} mm")
        if rms > 0.003:
            print("WARNING: touched corners don't fit the board geometry (> 3 mm): wrong ids or TCP offset?")
    elif not np.any(origin) and yaw == 0:
        print("No board pose given: the robot frame is the BOARD frame (origin = board centre).")

    with open_camera(args.camera) as cam:
        frames = [(cam.read(), cam.read_depth()) for _ in range(args.frames)]
        K = getattr(cam, "K", None)
    img, depth = frames[-1]
    per_id: dict[int, list] = {}
    for f, _ in frames:
        for i, uv in detect_board(f).items():
            per_id.setdefault(i, []).append(uv)
    found = {i: np.mean(v, axis=0) for i, v in per_id.items() if len(v) >= max(1, len(frames) // 2)}
    jitter = max((np.max(np.linalg.norm(np.array(v) - np.mean(v, 0), axis=1)) for v in per_id.values()), default=0)
    print(f"Board corners: {len(found)}/24 (over {len(frames)} frames, max pixel jitter {jitter:.2f} px)")

    cal, rep = calibrate_board(img, K, origin, yaw, args.table_z, found=found)
    path = cal.save(args.out)
    print(f"Saved {path}: {cal.n_points} corners, homography RMS {cal.rms_error_mm:.2f} mm")
    if K is None:
        print("WARNING: camera has no intrinsics (K): no camera pose, vision.api / locate_objects need one.")
    else:
        T = rep["T_base_cam"]
        print(f"Camera pose: position {np.round(T[:3, 3], 3)} m, viewing direction {np.round(T[:3, 2], 2)}, "
              f"reprojection RMS {rep['rms_px']:.2f} px")
        if depth is not None:  # ZED depth vs the calibrated board plane at each detected corner
            T_cb = np.linalg.inv(T)
            errs = []
            for i in found:
                pc = T_cb @ [*rep["robot_xy"][i], args.table_z, 1]
                u, v = (np.asarray(K) @ pc[:3])[:2] / pc[2]
                if 0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]:
                    errs.append((depth[int(round(v)), int(round(u))] - pc[2]) * 1000)
            errs = np.array(errs)[np.isfinite(errs)]
            if len(errs):
                print(f"ZED depth - calibrated plane at the corners: median {np.median(errs):+.1f} mm, "
                      f"spread {np.ptp(errs):.1f} mm ({len(errs)} corners with depth)")
    if cal.rms_error_mm > 3 or rep.get("rms_px", 0) > 1.5:
        print("WARNING: large error: board flat and fully visible? camera steady?")

    check = draw_board(img, rep, K)
    cv2.imwrite(str(path.with_name("table_check.png")), check)
    print(f"Check image: {path.with_name('table_check.png')}")
    if args.show:
        cv2.imshow("calibration (green = detected, magenta = re-projected)", check)
        cv2.waitKey(0)


if __name__ == "__main__":
    main()
