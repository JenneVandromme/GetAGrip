# Point with the index finger, the arm moves above that spot (table-plane calibration)

Status: Accepted
Area: vision / arm
Branch: F_HandDetection   Owner: hand-detection session (Jenne)

## Context
- Hand landmarks come from `vision/hands.py` on the ZED over USB (no CUDA, so no depth).
- Without depth a pixel is only a ray. For fingertip touches ON THE TABLE (one plane) the pixel -> table
  mapping is a homography, which needs only >= 4 point pairs and no camera intrinsics.

## Decision
- `vision/hand_point.py`: `HandPointCalibration` (pixel <-> robot TCP pairs, homography to robot x/y,
  least-squares table plane for z, fit + leave-one-out error in mm, workspace = convex hull + 5 cm),
  `FingertipAverager` (0.5 s steady fingertip average).
- `scripts/hand_point.py calibrate`: SPACE fingertip, d drag, r record TCP, u undo; saves after each point.
  `test`: SPACE freezes the target, 1.5 s countdown, TCP rises to --hover (5 cm) above the table and moves
  in a straight line (MoveL, keeps the gripper orientation) above the target; Esc stops; b = start pose.
  Default speed 5 cm/s (global speed 100 so the linear speed is exact).
- Dropped for now: fingertip in the air (needs depth: stereo triangulation from the left+right image with
  a per-camera DLT from >= 6 non-coplanar calibration points would work without CUDA).

## Consequences / open questions
- Camera must not move after calibrating; lens distortion of the unrectified ZED image adds error at the
  image edges: spread 6-9 points over the working area and check the leave-one-out error.
- Tested: maths with a synthetic camera (1 px noise -> < 5 mm leave-one-out), hover move on the sim arm
  (arrives within 2 mm, orientation kept < 0.5 deg). Not yet run on the real arm + camera.
- Ideas: a gesture as the "move" signal (e.g. hold still 1 s), 3D pointing via stereo.

## Log
- 2026-12-03 15:32: built; `uv run pytest` 89 passed.
- 2026-12-03: test mode turns the gripper to point down (--keep-orientation to skip), IK-checks moves first and refuses unreachable spots, warns near joint limits. Merged to main.
