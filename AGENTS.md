Instructions for AI coding agents (Claude, Gemini, Cursor, Codex) live in [CLAUDE.md](CLAUDE.md). Read it first.

## Mandatory Architecture & Pipeline Rules (Summary)

1. **Strict 3-Layer Pipeline Split — Never write monolithic scripts mixing camera, state machine, and robot motion:**
   - **Layer 1: Perception** (`vision/`, `vision/node.py`, `tasks/perception_client.py`) — owns camera streams, YOLOE, MediaPipe Hands, `GestureFlow`, and OpenCV HUD overlays. Task scripts must consume `BusPerceptionClient` / `VisionGestureSource` and **never** call `cv2.imshow` or reload YOLOE/MediaPipe inside a task loop.
   - **Layer 2: State Machine** (`tasks/table_demo.py`, `tasks/gesture_flow.py`) — high-level phase transitions (`wait_start` -> `scan_table` -> `set_table` -> `interactive` -> `cleanup` -> `done`), publishing live state on IPC topic `task/state`.
   - **Layer 3: Motion Executor** (`tasks/motion_executor.py`, `tasks/hard_code_per_object.py`, `robot/`) — Fairino IK + soft-limit checks (`_check_reachability_if_supported`), compensated finger close, grasp/place primitives, and `SceneObjectTracker` 3D UI updates.
2. **Use the IPC Bus (`ipc/bus.py`, `127.0.0.1:7667`) & Persistent Nodes to Keep Hardware/Models Warm:**
   - Camera + YOLOE + MediaPipe stay warm in `scripts/perception_node.py` (`vision/scan_objects` RPC, `vision/objects`, `vision/gestures`, `vision/hands` topics).
   - Halberd BLE (`MEGAGRIPPER`) stays connected in `scripts/gripper_node.py` (`gripper/cmd` RPC, `gripper/state` topic). Always acquire the gripper via `robot.gripper_node.connect_gripper()` (attaches to the bus node in `< 2 ms`, falls back to direct BLE).
   - In standalone mode, instantiate `ObjectLocator` / `HandDetector` **once** per session, never inside per-action functions.
3. **Keep `scripts/` Clean:**
   - `scripts/` contains thin CLI entry points for the **Fairino FR3 + Halberd BLE + ZED** venue stack only. Legacy Franka (`pylibfranka`) scripts live in `scripts/legacy_franka/`.
   - Register new runnable nodes or demos in `ui/programs.py`.
