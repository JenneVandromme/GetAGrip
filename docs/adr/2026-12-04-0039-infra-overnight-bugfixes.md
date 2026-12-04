# Overnight robustness bugfixes across gripper sim, IPC bus, perception node, and table_demo

Status: Accepted (verified via unit + regression tests)
Area: infra / gripper / vision / task
Branch: fix/overnight-bugfixes   Owner: overnight engineering session

## Context
A codebase audit of `main` (`3205927`) found several concrete bugs that could interrupt live hardware or simulator demos:
- `sim/fairino/fake_gripper.py` exposed `is_moving` as a `@property` instead of a method, contradicting `HalberdFingers.is_moving()`, `BusGripperClient.is_moving()`, and `GripperNode.state_dict()` (raising `TypeError` when wrapped).
- `ipc/bus.py` `_deliver_msg` caught any `TypeError` from a 3-arg subscriber callback and re-invoked it as a 1-arg callback, masking real bugs and double-firing handlers; `_disconnect_client` also leaked `_pending_rpc` entries when the caller disconnected.
- `vision/node.py` `PerceptionNode.step_once()` did not catch transient camera read exceptions, crashing the persistent node on a single dropped frame.
- `tasks/perception_client.py` `BusPerceptionClient.sample_hand_y()` made synchronous TCP `get_latest()` calls at 30 Hz despite already maintaining a live subscribed `_last_hands` cache.
- `tasks/table_demo.py`:
  - `set_the_table()` added `PLATE_ON_ONDERLEGGER_Z_M` even when no `onderleggertje` was present at the target.
  - `set_the_table()` and `clean_the_table()` aborted the whole demo on a single object IK/soft-limit `RuntimeError` (unlike `handle_interactive_taps` and `watch_and_move_objects`).
  - `watch_and_move_objects()` constructed a fresh empty `SceneObjectTracker` per move without `set_all_resting(...)`, wiping non-moving objects from the 3D UI on real hardware.
- `scripts/test_grasp_flow.py` bypassed `robot.gripper_node.connect_gripper()` (failing when `gripper_node` held the BLE slot) and skipped `ServoCart` in `--sim` even with a simulated gripper.

## Decision
- Fixed all six issues minimally without changing public interfaces or adding new features.
- Added regression tests in `tests/test_overnight_bugfixes.py`.

## Log
- 2026-12-04 00:39: applied fixes, verified with pytest, merged to `main`.
