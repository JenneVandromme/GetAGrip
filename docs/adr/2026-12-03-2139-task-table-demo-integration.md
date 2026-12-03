# Integrate static-pose gestures, fingertip pointing, Fairino workspace, and reachability checks

Status: Accepted (unit-tested with synthetic/fake hardware; live ZED + Fairino verification pending)
Area: task
Branch: fix/integration   Owner: integration fix session

## Context
- `tasks/table_demo.py` previously used `TerminalGesturePlaceholder` expecting `triple_tap`, while
  `vision/gestures.py` (`PoseHold` + static poses `open_palm`, `point`, `thumbs_up`, `thumbs_down`)
  and `vision/hand_point.py` (`HandPointCalibration`) replaced `triple_tap`.
- `vision/locate.py` and `scripts/locate_objects.py` defaulted to `workspace=((0.15, 1.0), (-0.6, 0.6))`,
  which clipped Fairino venue table coordinates (`poses/touch2.json` at `x=+0.093, y=-0.487`,
  `TABLE_SETTING_TARGETS` down to `x=-0.18`).
- `tasks/table_demo.py` executed `execute_grasp` and `execute_place_object` without calling
  `check_plan_reachability` / `check_place_reachability`.

## Decision
- Added `VisionGestureSource` to `tasks/table_demo.py` (`--gesture-camera`, `--hand-calib`,
  `--no-mirror`): uses `HandDetector` + `PoseHold` + `HandPointCalibration` (auto-disabling selfie
  mirroring on `zed*` cameras), keeps `TerminalGesturePlaceholder` as fallback when
  `--gesture-camera` is omitted, and handles `thumbs_down`/`open_palm` cancel during drop selection
  by returning the held object to its prior pose.
- Added `_check_reachability_if_supported` in `tasks/table_demo.py` (`grab_object` / `drop_held_object`)
  so Fairino IK + joint soft limits are verified before commanding motion.
- Widened default workspace in `vision/locate.py` and `scripts/locate_objects.py` to
  `((-0.8, 1.0), (-1.0, 0.8))`.

## Consequences / open questions
- Live hand/gesture runs still require `uv sync --extra hands` (for `mediapipe`) and a calibrated
  `vision/calib/hand_point.json` (`scripts/hand_point.py calibrate`) plus `vision/calib/table.json`
  (`scripts/calibrate_touch.py`).

## Log
- 2026-12-03 21:39: implemented fixes in worktree `fix/integration`; verified `test_table_demo.py`,
  `test_hard_code_per_object.py`, `test_gestures.py`, `test_hand_point.py`, `test_api.py`, `test_locate.py`.
