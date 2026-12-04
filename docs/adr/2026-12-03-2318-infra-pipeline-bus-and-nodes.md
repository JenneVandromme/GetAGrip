# Lightweight IPC message bus, persistent perception/gripper nodes, and 3-layer table_demo pipeline

Status: Accepted (verified with unit and pipeline tests)
Area: infra / task / vision / gripper
Branch: infra/pipeline-bus   Owner: pipeline architecture session

## Context
- Every script previously opened hardware and loaded models from scratch in a single process:
  - `--camera zed` locked the USB camera exclusively, preventing simultaneous inspection or fast restarts.
  - `tasks/table_demo.py` smuggled the open camera handle out of `VisionGestureSource` via `gestures_ref` and instantiated a new `ObjectLocator` (reloading YOLOE weights from disk) on every `get_objects()` call.
  - Connecting to `MEGAGRIPPER` over Bluetooth LE took ~5 s of BLE scanning on every script restart.
- `tasks/table_demo.py` (960 lines) mixed OpenCV HUD drawing, MediaPipe hand tracking, YOLOE object detection, state transitions, IK reachability checks, and robot motion in one monolithic file.
- Pre-venue Franka FR3 scripts (`robot_check.py`, `gripper_test.py`, `pick_place.py`, `vision_demo.py`, `view_scene.py`, `evaluate.py`, `compare_results.py`, `export_cad.py`) were mixed in `scripts/` alongside active Fairino FR3 + Halberd scripts.

## Decision
- **Lightweight Python IPC Bus (`ipc/bus.py`)**:
  - Zero-dependency stdlib broker (`BusServer` on `127.0.0.1:7667`, auto-spawned on demand by `connect_bus()`) supporting both **LCM-style Pub/Sub** (`bus.publish`, `bus.subscribe` with wildcards, `bus.wait_for`) **latched topic state** (`bus.get_latest`), and **Request/Reply RPC** (`bus.register_service`, `bus.call`).
  - Added `scripts/bus_monitor.py` (`make bus-monitor`) as a live `lcm-spy` / `ros2 topic echo` equivalent.
- **Persistent Nodes (`vision/node.py`, `robot/gripper_node.py`)**:
  - `scripts/perception_node.py` (`make perception-node`): opens the ZED camera once, keeps YOLOE (`ObjectLocator`) and MediaPipe (`HandDetector` + `PoseHold`) warm in memory, renders a single unified OpenCV HUD (3D object footprints + hand landmarks + gesture progress ring + task prompt), publishes `vision/gestures` and `vision/hands`, and serves `vision/scan_objects` and `vision/set_tracked_objects`.
  - `scripts/gripper_node.py` (`make gripper-node`): keeps the `MEGAGRIPPER` BLE connection open across task restarts, serving `gripper/cmd` and publishing `gripper/state`. `BusGripperClient` and `connect_gripper()` provide a drop-in `HalberdFingers` interface that attaches in < 2 ms when `gripper_node` is running.
- **3-Layer Pipeline Split (`tasks/`)**:
  - `tasks/perception_client.py`: `BusPerceptionClient`, `VisionGestureSource`, and `TerminalGesturePlaceholder`.
  - `tasks/motion_executor.py`: `ObjectPose`, `_check_reachability_if_supported`, `grab_object`, `drop_held_object`, `move_object`.
  - `tasks/table_demo.py`: `TableDemoPipeline` state machine (`wait_start` -> `scan_table` -> `set_table` -> `interactive` -> `cleanup` -> `done`), publishing live transitions on `task/state`, supporting `--bus` (auto-attaching to `perception_node` and `gripper_node`), and caching `ObjectLocator` in standalone mode so YOLOE loads only once.
- **Script Organization & UI**:
  - Moved legacy Franka-only scripts to `scripts/legacy_franka/` (with `_common.py` shim so `make demo`/`eval` still work).
  - Added `Perception node`, `Gripper BLE node`, `IPC Bus monitor`, and `Full table demo -> Bus (fast)` to `ui/programs.py`.

## Alternatives dropped
- **ROS 2 + Docker**: high setup overhead mid-hackathon; USB/CUDA ZED passthrough, Bleak BLE passthrough, and X11/OpenCV GUI forwarding in Docker across macOS/Linux/Windows add major friction.
- **C `liblcm` + `.lcm` codegen**: fire-and-forget UDP multicast lacks native Request/Reply RPC for synchronous object scans and gripper completion ACKs, fragments 720p RGB+depth frames over UDP, fails when offline without a multicast loopback route, and lacks prebuilt Python 3.12 wheels across all three `uv.lock` target platforms (`darwin/arm64`, `win32/AMD64`, `linux/x86_64`).

## Log
- 2026-12-03 23:18: implemented `ipc/bus.py`, `vision/node.py`, `robot/gripper_node.py`, 3-layer `tasks/table_demo.py` split, `scripts/bus_monitor.py`, `scripts/legacy_franka/` cleanup, and verified with `tests/test_bus_pipeline.py` and `tests/test_table_demo.py`.
