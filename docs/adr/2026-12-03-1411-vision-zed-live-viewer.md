# Live ZED + YOLOE segmentation viewer (`scripts/zed_live.py`)

Status: Accepted
Area: vision
Branch: vision/zed-live   Owner: zed-live session

## Context
The ZED camera is running on Wolf's laptop (`zed_node/app.py` on `wolf.local` / `10.57.64.226:8554`), and we wanted a one-command live feed with YOLOE segmentation without needing `vision/calib/table.json` (which `scripts/locate_objects.py` requires). Over Wi-Fi, 4.6 MB `.npz` frames occasionally exceed `ZedCamera`'s default 5 s HTTP timeout.

## Decision
- Added `scripts/zed_live.py` (default `--camera zed:wolf.local`, `--timeout 15.0` for `zed:<host>`): displays live RGB with YOLOE mask overlays, contours, confidence, and median mask depth, with live key toggles (`s` segmentation, `d` side-by-side depth, `q`/`Esc` quit) and read-error retry.
- Added `make zed-live` shortcut in `Makefile` (`CAM=zed:wolf.local` default).
- Dropped: modifying `scripts/locate_objects.py` to bypass calibration (keeps the 3D robot-frame pipeline strict).

## Consequences / open questions
- Needs `--extra detector` (`uv sync --extra detector --reinstall-package opencv-contrib-python`) and cached YOLOE weights in `vision/.cache/models/` when segmentation is enabled (`--no-seg` works without them).
- Tested on `zed:wolf.local` from `.claude/worktrees/zed-live`.

## Log
- 2026-12-03 14:11: added `scripts/zed_live.py` and `make zed-live`, verified `--help` and live window on `zed:wolf.local`.
