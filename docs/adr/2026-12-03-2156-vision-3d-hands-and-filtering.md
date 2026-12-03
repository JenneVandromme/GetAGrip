# 3D ZED hand-detection/pointing pipeline and multi-frame vision stabilization

Status: Accepted (unit-tested with synthetic 3D depth, fake segmenters, and fake cameras; live ZED + Fairino run pending)
Area: vision
Branch: vision/3d-hands   Owner: vision/hand-integration session

## Context
- `ObjectLocator.get_objects()` previously grabbed a single frame with `min_confidence=0.0`, and `YoloeSegmenter` used `conf=0.15`, leaving detections vulnerable to transient false positives and pose jitter.
- `hand_live.py`, `hand_point.py`, and `gesture_live.py` defaulted to 2D cameras (`zed-uvc` / webcam `0`) and relied on a separate 2D homography (`vision/calib/hand_point.json`), whereas Wolf's laptop runs the 3D ZED stream (`zed` via `LocalZedCamera` / `zed:wolf.local` via `zed_node`).
- In `tasks/table_demo.py` (merged from `fix/integration`), opening `--camera zed` and `--gesture-camera zed` independently would fail because `LocalZedCamera` cannot open the same USB ZED twice simultaneously.

## Decision
- **Multi-frame stabilization & confidence gating (`vision/api.py`, `vision/learned.py`)**:
  - Raised default `YoloeSegmenter.conf` and `ObjectLocator.min_confidence` to `0.25` (still configurable; `ObjectLocator` honours explicit `seg_kw["conf"]` when lower).
  - `ObjectLocator.get_objects()` now defaults to `frames=3`: clusters detections across frames by robot-frame XY (`match_radius_m=0.06`), requires majority presence (`min_hits >= n//2 + 1`), takes median XY/height/size, circular mean yaw, and majority label.
  - Added `match_object_at(objs, xy_or_xyz)` in `vision/api.py` (footprint containment first, then nearest centre).
- **3D ZED hand & fingertip localization (`vision/hands.py`, `vision/hand_point.py`, `vision/gestures.py`)**:
  - Added `sample_depth_m`, `pixel_to_camera_3d`, `hand_camera_xyz`, and optional `depth`/`K` display in `draw_hands`.
  - Added `pixel_to_robot_3d(uv, depth, K, table_calib)` in `vision/hand_point.py` (uses ZED depth at the fingertip when valid for zero table-plane parallax, falling back to `TableCalibration` ray-plane intersection on depth holes).
  - `PoseHold` now smooths `GestureEvent.tip` with the median over the last 5 frames of the hold window.
- **Unified 3D ZED defaults & shared camera (`scripts/*.py`, `tasks/table_demo.py`, `Makefile`)**:
  - `hand_live.py`, `gesture_live.py`, `hand_point.py`, `make hands`, and `make gestures` default to `--camera zed` (auto-disabling selfie mirroring on `zed*` cameras, supporting `zed:<host>` timeout/retry and `--depth`).
  - `gesture_live.py` shares its single open `cam` with `ObjectLocator` when `vision/calib/table.json` exists, resolving `POINT` gestures to 3D coordinates and matching `SeenObject`s.
  - `tasks/table_demo.py`: `VisionGestureSource` now supports `TableCalibration` + ZED 3D depth directly (no `hand_point.json` required when `table.json` is present), and `get_objects()` shares `gestures.cam` when `--camera` and `--gesture-camera` target the same ZED.

## Consequences / open questions
- `uv run pytest` passes with synthetic 3D depth/cameras (`--extra hands` / `mediapipe` needed for live hand detection, `--extra zed` on Wolf's laptop for `pyzed`).
- If `tasks/table_demo.py` runs `locate_objects` / `ObjectLocator` on Wolf's laptop, `--camera zed --gesture-camera zed` now opens the ZED only once; when running from a second laptop, point both to `zed:wolf.local`.
- Live verification on Wolf's laptop with the mounted ZED + `vision/calib/table.json` is the next on-site step.

## Log
- 2026-12-03 21:56: implemented multi-frame stabilization, confidence thresholds, 3D ZED hand/pointing helpers, shared ZED camera in `table_demo.py`, and unit tests.
