# Camera calibration by touching the board (manual, ~3 minutes)

Status: Accepted (simulated hand + synthetic camera; not yet on the real arm + ZED)
Area: vision
Branch: vision/touch-calib   Owner: vision session

## Context
`calibrate_camera.py` option C needed XY typed in by hand, assumed a horizontal board at a typed `--table-z`, and
accepted just 2 corners. The robot cannot carry the board, the wrist has no flat part and there is no printer
(automatic hand-eye / marker variants were tried in the unmerged `vision/handeye` worktree: unproven, dropped).

## Decision
`scripts/calibrate_touch.py`: board flat on the table, the camera photographs it, the script asks for the tool tip
on N (default 8) well-spread corners (farthest-point choice, numbered picture `vision/calib/touch_targets.png`), reads
the TCP XYZ at each Enter (arm only read, `--drag` for hand-guiding). 3D rigid fit (`vision.calibration.fit_rigid`)
board -> robot per position (prints per-corner error, board tilt, surface z); all detected corners mapped to robot
coordinates; ONE PnP over all of them gives `T_base_cam` (`camera_pose_from_points`, any layout, so several board
positions work: `--positions N`). `table_z` = touched board height. Writes `vision/calib/table.json` + check image.
Self-check printed: the touched points (not the board model) reprojected through the solved camera.

## Findings (sim, 1.5 mm noise per axis on each touch, camera 0.8 m away at 45 deg)
- Table-plane error within 15 cm of one board: mean 1.8 mm, max 3.7 mm. Two positions, +-30 cm: mean 1.6 mm, max 5.3 mm.
- Camera POSITION is off by 8-12 mm (rotation error x 0.8 m lever arm): not the metric, error is smallest near the board.
- Evaluate on the plane the calibration uses: a 4 mm height mismatch alone gives ~4 mm lateral error at 45 deg view.
- Real errors are dominated by how well the tip is placed and by the TCP tool offset (wrong length = table_z error).

## Open
- Real run: touch accuracy with the real tool, ZED rectification at the image edges, board flatness (print curls).
- Validate by touching 3 corners that were not used and comparing with the system's position.
