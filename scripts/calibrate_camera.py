"""Calibrate camera pixels -> table/robot coordinates with the ArUco sheet.

Option A, sheet pose measured (sheet top edge pointing AWAY from the robot = yaw -90):
    uv run python scripts/calibrate_camera.py --camera 0 --sheet-origin 0.50 0.00 --sheet-yaw -90

Option B, touch-off with the robot (most accurate). Hand-guide the TCP onto each marker centre:
    uv run python scripts/calibrate_camera.py --camera 0 --touch --backend real --robot-ip 172.16.0.2 --no-rt

Optional parallax correction for tall objects: add --camera-xy X Y --camera-height H (camera
position above the table, robot frame, metres).

Saves vision/calib/table.json and a preview image vision/calib/table_check.png.
"""

import _common  # noqa: F401

import argparse
import json

import cv2
import numpy as np

from vision.calibration import DEFAULT_CALIB, MarkerRef, calibrate, camera_pose_from_markers, detect_markers, draw_markers, markers_from_sheet
from vision.camera import open_camera


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help="camera index, 'realsense', 'zed' (USB), 'zed:<host>', or an image file path")
    ap.add_argument("--layout", default="vision/markers_A4.json", help="sheet layout from make_marker_sheet.py")
    ap.add_argument("--sheet-origin", type=float, nargs=2, metavar=("X", "Y"), help="sheet centre in robot frame [m]")
    ap.add_argument("--sheet-yaw", type=float, default=-90.0, help="sheet +X axis angle in robot frame [deg]")
    ap.add_argument("--touch", action="store_true", help="record marker centres by touching them with the TCP")
    ap.add_argument("--backend", default="real", choices=["real", "sim"])
    ap.add_argument("--robot-ip", default="172.16.0.2")
    ap.add_argument("--no-rt", action="store_true")
    ap.add_argument("--camera-xy", type=float, nargs=2)
    ap.add_argument("--camera-height", type=float)
    ap.add_argument("--table-z", type=float, default=0.0)
    ap.add_argument("--out", default=str(DEFAULT_CALIB))
    ap.add_argument("--show", action="store_true", help="show the detection in a window")
    args = ap.parse_args()

    K, depth = None, None
    if args.camera.lower().endswith((".png", ".jpg", ".jpeg")):
        img = cv2.imread(args.camera)
    else:
        with open_camera(args.camera) as cam:
            img = cam.read()
            K = getattr(cam, "K", None)  # RGB-D cameras (zed:<host>, realsense): also solve the full camera pose
            depth = cam.read_depth() if hasattr(cam, "read_depth") else None
    found = detect_markers(img)
    print(f"Detected markers: {sorted(found)}")

    if args.touch:
        from robot.real_backend import RealBackend

        robot = RealBackend(args.robot_ip, realtime=not args.no_rt, dry_run=True)  # read-only
        refs = {}
        for mid in sorted(found):
            input(f"Hand-guide the TCP (fingertips closed) onto the CENTRE of marker {mid}, then press Enter ...")
            pos = robot.kin.fk(np.asarray(robot._robot.read_once().q))[0]
            refs[mid] = MarkerRef(center=(float(pos[0]), float(pos[1])))
            print(f"  marker {mid}: {np.round(pos, 4)}")
        json.dump({str(k): v.center for k, v in refs.items()}, open("vision/calib/touched_markers.json", "w"), indent=2)
    else:
        if args.sheet_origin is None:
            ap.error("give --sheet-origin X Y (and --sheet-yaw), or use --touch")
        layout = json.loads(open(args.layout).read())
        refs = markers_from_sheet(layout, tuple(args.sheet_origin), np.radians(args.sheet_yaw))

    extra = {"table_z": args.table_z}
    if args.camera_xy and args.camera_height:
        extra.update(camera_xy=tuple(args.camera_xy), camera_height=args.camera_height)
    cal = calibrate(img, refs, use_corners=not args.touch, **extra)
    if K is not None:
        T, rms_px = camera_pose_from_markers(img, refs, K, args.table_z)
        cal.T_base_cam = T.tolist()
        print(f"Camera pose (PnP): position {np.round(T[:3, 3], 3)} m in the robot frame, reprojection RMS {rms_px:.2f} px")
        if depth is not None:  # ZED depth vs PnP: the table should be where the markers say it is
            T_cb = np.linalg.inv(T)
            errs = []
            for ref in refs.values():
                pc = T_cb @ [*ref.center, args.table_z, 1]
                u, v = (K @ pc[:3])[:2] / pc[2]
                d = depth[int(round(v)), int(round(u))] if 0 <= v < depth.shape[0] and 0 <= u < depth.shape[1] else np.nan
                errs.append((d - pc[2]) * 1000)
            print(f"Depth check at marker centres (ZED depth - PnP depth): {np.round(errs, 1)} mm")
    path = cal.save(args.out)
    print(f"Saved {path}: {cal.n_points} points, RMS error {cal.rms_error_mm:.2f} mm")
    if cal.rms_error_mm > 3:
        print("WARNING: RMS > 3 mm. Is the sheet flat, printed at 100 %, and its pose correct?")

    check = draw_markers(img)
    for mid, ref in refs.items():  # reproject the reference centres: should hit the marker centres
        u, v = cal.table_to_pixel([ref.center])[0]
        cv2.drawMarker(check, (int(u), int(v)), (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
    cv2.imwrite(str(path.with_name("table_check.png")), check)
    if args.show:
        cv2.imshow("calibration (magenta = reprojected reference)", check)
        cv2.waitKey(0)


if __name__ == "__main__":
    main()
