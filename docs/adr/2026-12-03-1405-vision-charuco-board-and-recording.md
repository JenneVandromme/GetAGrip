# ChArUco board calibration, no-robot frame, ZED recording + replay

Status: Accepted (synthetic + photo of the real board; not yet on a live ZED frame)
Area: vision
Branch: vision/board-recording   Owner: vision session

## Context
The printed A4 marker sheet is dropped: the team has a calib.io ChArUco board (5x7, 40 mm checkers, 30 mm
markers, ArUco DICT_4X4). The robot is not available for calibration today; the goal now is real ZED data
to develop on tonight.

## Decision
- `vision/calibration.py`: board = `cv2.aruco.CharucoBoard((7, 5), 0.04, 0.03, DICT_4X4_50)`. OpenCV sees
  the "5x7" board as 7 wide x 5 high (checked on a photo of the real board: 5x7 finds 0 corners, 7x5 all 24).
- Page frame (calib.io text on the LEFT): origin = board centre, +X right (short side), +Y up the page,
  z up. Corner 0 = top-right, ids run down the right-hand column, 23 = bottom-left.
- `scripts/calibrate_camera.py` (rewritten): homography + camera pose (PnP, IPPE + LM on the subpixel
  ChArUco corners, averaged over `--frames`) in three ways: no robot (robot frame := board frame),
  `--board-origin X Y --board-yaw DEG`, or `--corner ID X Y` x2+ (TCP-touched corners, 2D rigid fit).
  Prints reprojection RMS, ZED depth vs the calibrated plane, writes `table_check.png`.
- Without a robot, all positions (`SeenObject`, objects.json) are in the board frame; once the board's pose
  in the robot frame is known, re-run calibration on the recorded board frames with that pose.
- Recording: `scripts/record_zed.py --tag <scenario>` -> `data/<session>/<tag>_NNNN.npz` (+ jpg),
  same layout as zed_node's /frame.npz (color BGR, depth uint16 mm, K, ts); `data/` is gitignored.
  `open_camera("replay:<dir|file|glob>")` = `ReplayCamera`, so every vision script runs on recordings.
- Removed: `scripts/make_marker_sheet.py`, `vision/markers_A4.*`, the Franka-only `--touch`.
  `aruco_markers.make_marker_sheet` / `markers_from_sheet` stay for the MuJoCo sim test.

## Consequences / open questions
- Board squares are 40 mm: at ~1 m with HD720 that is ~28 px per square; the synthetic render at that
  scale finds 20/24 corners. Keep the board closer to the camera or use HD1080/HD2K for calibration frames.
- Depth was saved as mm (rounded); NaN -> 0 -> NaN on load.
- The board must lie flat (the photo shows the print curling at the edges).

## Log
- 2026-12-03 14:05: photo of the real board: 24/24 corners, homography 1.1 mm RMS. Synthetic e2e through the
  real scripts (record_zed from replay -> calibrate_camera -> --background -> locate_objects): camera pose
  within 6 mm, depth vs plane median -0.4 mm, 4 objects within a few mm. Full suite passes.
