# ADR: Extended Gesture Commands (Peace/Fist), Vision-Synced GestureFlow, and Operator Fallback CLI

- **Date**: 2026-12-04 01:25
- **Area**: vision / tasks
- **Branch**: `feat/gesture-rich-commands-and-safety`

## Context
1. `vision/gestures.py` recognized four static poses (`open_palm`, `point`, `thumbs_up`, `thumbs_down`), while `tests/test_gestures.py` explicitly asserts that peace and fist return `None` in default mode.
2. `tasks/gesture_flow.py` had a TODO to derive `table_set` automatically from vision detections and lacked direct gesture triggers for the Barista bonus moves (`cap_cup`, `handshake`) or a HUD timeout countdown helper.
3. During live stage demos under harsh venue spotlights, MediaPipe hand tracking can briefly struggle — teams benefit enormously from a zero-latency operator backup console publishing standard `vision/gestures` events onto the IPC bus.

## Decision
1. Add opt-in `extended: bool = False` to `classify_pose()` and `PoseHold` in `vision/gestures.py`:
   - Default `extended=False` preserves 100% compatibility with existing tests and deployments.
   - `extended=True` unlocks `"peace"` (index + middle upright) and `"fist"` (four fingers curled, thumb tucked).
2. Enhance `GestureFlow` in `tasks/gesture_flow.py`:
   - Add `sync_from_objects(present_labels)` to automatically maintain `table_set` from live vision scans.
   - Add `timeout_remaining(t)` for HUD countdown indicators.
   - Map `"peace"` -> `("cap_cup",)` and `"fist"` -> `("handshake",)` in the `listening` state (still strictly gated behind `open_palm` wake so bystanders cannot accidentally trigger motion).
3. Add `scripts/gesture_inject.py`: single-shot and interactive 1-keystroke CLI publishing standard `vision/gestures` payloads onto the IPC bus for hardware-free testing and live demo fallback.

## Consequences
- Zero breaking changes to existing gesture callers or tests.
- Complete file isolation from all other overnight feature branches.
