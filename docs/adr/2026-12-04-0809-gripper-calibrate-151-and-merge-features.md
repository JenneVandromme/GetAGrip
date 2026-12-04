# ADR: Day-2 Halberd Finger Calibration (0–151 deg) and Integration Merge

- **Date**: 2026-12-04 08:09
- **Area**: gripper / integration
- **Branch**: `main`

## Context
After mounting the scooper finger on Day 2 morning, the team measured the Halberd servo endpoints: both fingers are fully open at `0 deg` (verified max opening width clears cup/lid) and fully closed at `151 deg`. The team also approved merging all 9 disjoint overnight feature branches onto `main` before starting Day-2 venue calibration.

## Decision
1. Merge all 9 overnight feature branches cleanly into `main`:
   - `feat/halberd-smart-firmware`
   - `feat/ui-cockpit-bus-audio`
   - `feat/smart-task-orchestration`
   - `feat/morning-preflight-and-vision-bench`
   - `feat/sim-lid-and-full-challenge-choreo`
   - `feat/pitch-metrics-and-reachability`
   - `feat/ipc-blackbox-recorder-and-replay`
   - `feat/vision-lid-and-temporal-tracker`
   - `feat/gesture-rich-commands-and-safety`
2. Update `firmware/halberd/include/fingers_calibration.h` (`LEFT_OPEN_DEG = RIGHT_OPEN_DEG = 0.0f`, `LEFT_CLOSED_DEG = RIGHT_CLOSED_DEG = 151.0f`) and align `tests/test_finger_compensation.py` (`span == 151.0`).
3. Because `tasks/finger_compensation.py` reads `fingers_calibration.h` dynamically (`firmware_servo_span_deg()` -> `phi_open_from_firmware()`), all Fairino compensated-close and cup-width calculations update automatically.

## Consequences
- Firmware compiles cleanly with PlatformIO and is ready to flash via `uv run pio run -d firmware/halberd -t upload`.
- All 9 overnight features and the `0..151 deg` finger span are active on `main` and verified by pytest.
