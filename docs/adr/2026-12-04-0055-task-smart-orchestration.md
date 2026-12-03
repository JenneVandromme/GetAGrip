# Smart task orchestration: obstacle-aware approach ranking, gripper handshake, async open-palm pause, visual retry, and hybrid sim

Status: Proposed (verified with unit + bus tests)
Area: task
Branch: feat/smart-task-orchestration   Owner: overnight engineering session

## Context
- `tasks/motion_executor.py` chose flat-scrape and horizontal-cup approach angles without checking sibling objects on the table, risking scraping onto an adjacent item or sweeping horizontally through another cup.
- `tasks/handshake.py` did not open/close the Halberd gripper during the handshake (open item from ADR `2026-12-03-2047`).
- `tasks/table_demo.py` had no async `open_palm` pause/resume during `set_table`/`cleanup`, no visual closed-loop verification/retry when a flat scrape misses, and no `--real-gripper` flag for testing the physical BLE gripper alongside the simulated arm.

## Decision
- **2D Obstacle-Aware Planner (`tasks/collision_planner.py`)**: computes exact point/segment clearances against disk (`paper_plate`, `onderleggertje`, `coffee_cup`, `lid`) and OBB (`paper_napkin`) footprints; ranks candidate scrape directions (12 angles for round objects, 2 short-axis sides for napkin) and horizontal cup approach directions before IK validation in `tasks/motion_executor.py`. Ignores `onderleggertje` directly underneath `paper_plate`.
- **Smart Handshake (`tasks/handshake.py`)**: accepts optional `gripper` (opens while offering, soft-closes to 35 % when touched/shaken, opens cleanly on release) + optional polite J5 `friendly_nod()` on completion.
- **Async Safety Pause & Closed-Loop Retry (`tasks/table_demo.py`)**:
  - `OpenPalmPauseMonitor` subscribes to `vision/gestures` on the IPC bus during `set_table` and `cleanup`: `open_palm` pauses cleanly at the next checkpoint, `thumbs_up` resumes, `thumbs_down` aborts cleanly.
  - `--verify-rescan` re-queries `get_objects_fn()` after each `set_table` move and automatically retries once if the object is still sitting at its start pose.
  - `--real-gripper` allows `--sim --real-gripper` hybrid rehearsal (simulated Fairino arm + physical BLE `MEGAGRIPPER`).

## Log
- 2026-12-04 00:55: implemented `collision_planner.py`, updated `motion_executor.py`, `handshake.py`, `table_demo.py`, verified with `tests/test_smart_orchestration.py` and existing task tests.
