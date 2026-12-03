# GetAGrip: notes for AI agents

Hackathon toolkit for Dwengo's "Get a Grip" challenge. Start with `README.md` (repo map, Robot API,
sim notes). Halberd gripper details: `docs/HALBERD.md`. Network / robot laptop: `docs/WORKFLOW.md`.

## Commands
- UI: `python3 launch.py` (stdlib launcher -> uv sync when the lock changed -> `ui/server.py`, stdlib HTTP + SSE,
  three.js vendored). New runnable scripts: add them to `ui/programs.py`. Robot scripts stream telemetry to the
  UI via `fairino_check.connect()` (`ui/telemetry.py`, no-op outside the UI).
  Shells (+ SHELL) live in `ui/termd.py` (port 8766), not in the server: they survive UI restarts.
- Finger close (Wolf): `scripts/fairino_finger_close.py [--sim] [--run]`, `scripts/test_finger_close.py [--sim]`; math in
  `tasks/finger_compensation.py`. `--sim` = fake arm (ServoCart, 85 ms lag) + `sim/fairino/fake_gripper.py`.
- Install: `uv sync --all-extras`. `uv sync` **removes** extras you don't list, so always pass the ones you need.
- Tests: `uv run pytest` (no hardware needed; `tests/test_halberd.py` uses a fake BLE gripper).
- Run scripts with `uv run python scripts/<name>.py`, firmware with `uv run pio ...` (PlatformIO is a dev dependency).
- After changing dependencies, regenerate the pip fallback:
  `uv export --no-hashes --no-dev --no-emit-project -o requirements.txt`.

## Architecture & Pipeline Design Rules (MANDATORY for all agents: Claude, Gemini, etc.)

To keep the project structured and prevent monolithic scripts or hardware lock conflicts, **every agent must follow these rules**:

1. **Strict 3-Layer Pipeline Separation**:
   - **Layer 1 — Perception (`vision/node.py`, `tasks/perception_client.py`)**: Owns camera streams, YOLOE segmentation, MediaPipe hand tracking, `GestureFlow` dialogue, and OpenCV HUD windows. **Never** put `cv2.imshow`, camera loops, or model loading inside task state machines or motion code.
   - **Layer 2 — State Machine (`tasks/table_demo.py` -> `TableDemoPipeline`)**: Pure task orchestration (`wait_start` -> `scan_table` -> `set_table` -> `interactive` -> `cleanup` -> `done`). Consumes `SeenObject` / `GestureEvent` from a perception client (`BusPerceptionClient`, `VisionGestureSource`, or `TerminalGesturePlaceholder`), publishes phase transitions to `task/state`, and delegates all physical motion to Layer 3.
   - **Layer 3 — Motion Executor (`tasks/motion_executor.py`, `tasks/hard_code_per_object.py`)**: Owns `ObjectPose`, Fairino IK & soft-limit pre-checks (`_check_reachability_if_supported`), `grab_object`, `drop_held_object`, `move_object`, and `SceneObjectTracker` (3D UI object telemetry).
2. **IPC Bus (`ipc/bus.py`) & Persistent Nodes (No Cold-Start / Exclusive-Lock Bugs)**:
   - Broker runs on `127.0.0.1:7667` (`ipc/bus.py`, stdlib only, auto-spawned by `connect_bus()`). Supports Pub/Sub (`publish`, `subscribe`, `wait_for`), latched state (`get_latest`), and Request/Reply RPC (`register_service`, `call`).
   - **Perception Node** (`uv run python scripts/perception_node.py --camera zed` / `make perception-node`): opens ZED once, keeps YOLOE + MediaPipe warm, renders one unified HUD window, publishes `vision/gestures` & `vision/hands`, and serves RPCs `vision/scan_objects` (-> `vision/objects`) and `vision/set_tracked_objects`.
   - **Gripper BLE Node** (`uv run python scripts/gripper_node.py --name MEGAGRIPPER` / `make gripper-node`): holds the single BLE connection to `MEGAGRIPPER`, serving RPC `gripper/cmd` and publishing `gripper/state`. Task code must use `robot.gripper_node.connect_gripper()` (`BusGripperClient`, attaches in `< 2 ms` when the node is running, else falls back to direct BLE).
   - **Bus Monitor** (`uv run python scripts/bus_monitor.py [--status]` / `make bus-monitor`): live `lcm-spy` / `ros2 topic echo` inspector for all topics and RPCs.
   - **No per-call model reloads**: Even in standalone (`--camera zed`) mode, keep `ObjectLocator` and `HandDetector` instantiated once for the lifetime of the process—never inside a per-pick callback.
3. **Repo Hygiene (`scripts/` vs `tasks/` vs `ui/programs.py`)**:
   - Put reusable logic in `tasks/`, `vision/`, `robot/`, or `ipc/`; keep `scripts/*.py` as thin CLI entry points.
   - Active scripts in `scripts/` target **Fairino FR3 + Halberd BLE + ZED**. Legacy Franka FR3 (`pylibfranka`) scripts are archived in `scripts/legacy_franka/`—do not add new Franka-Hand scripts.
   - Expose new user-facing scripts or nodes in `ui/programs.py`.
   - ADR: `docs/adr/2026-12-03-2318-infra-pipeline-bus-and-nodes.md`.

## Halberd gripper (Dwengo nRF52840 wrist board, BLE)
- Python API for teammates: `robot/halberd_gripper.py` → `HalberdFingers`
  (`open_left/close_left/open_right/close_right`, `set_left/set_right(0..100)`, `set_both`, `open/close`,
  `set_speed`). 0 % = fully open, 100 % = fully closed. Connects by BLE name `MEGAGRIPPER`.
- Firmware: `firmware/halberd/` (PlatformIO, board `halberd`). `src/main.cpp` exposes AGP profile
  `generic` with **axis 0 = left finger (SERVO_1), axis 1 = right finger (SERVO_2)**, both 0..100 %, and poses
  `open`/`closed`. `HalberdFingers` refuses firmware without these two axes.
- Calibration (servo angle at 0 % and 100 % per finger, pulse range 500-2500 µs): **only** in
  `firmware/halberd/include/fingers_calibration.h`. Values were measured on the real gripper: don't change
  them without re-measuring (`scripts/halberd_calibrate.py`, over USB serial: `l <deg>`, `r <deg>`, `?`).
- Dwengo's board variant + `HalberdGripper` libraries are fetched (pinned, SHA-256 checked) into
  `firmware/halberd/.dwengo/` by `dwengo_core.py` on the first build (needs internet). Not in git.
- Protocol spec: `firmware/halberd/.dwengo/libraries/HalberdGripper/PROTOCOL.md` (after a build).
- Flash: `make flash` (USB, auto-reset) or copy `.pio/build/halberd/firmware.uf2` to the HALBERD drive
  (double-tap the board button). Only ever flash applications, never a bootloader/SoftDevice.
- Factory firmware backup: `firmware/halberd/factory/` (restore: copy `factory_app_only.uf2` to HALBERD).
- Check: `uv run python scripts/halberd_check.py --name MEGAGRIPPER` (no motion); `--move` moves the fingers.

## Fairino arm (venue robot, 192.168.58.2)
- Full guide: `docs/FAIRINO.md` (network, SDK install via `.pth`, scripts, speed, error codes).
  ADR: `docs/adr/2026-12-03-1247-arm-fairino-fr3-control.md`.
- The Franka backend (`robot/real_backend.py`, `pylibfranka`) does not work with it. Use
  `airo_robots.manipulators.hardware.fairino.Fairino` / `scripts/fairino_*.py`.
- Record & replay poses: `scripts/fairino_teach.py record|show|play <name>` (`poses/<name>.json`, committed).
- Finger orientation: `scripts/fairino_fingers.py` (horizontal/vertical/rotate, arrow keys, d = drag; J6 only; mount angle
  `finger_axis_deg` in `sim/fairino/calibration.json`, set with its `calibrate` command).
- Simulator: every `fairino_*.py` script takes `--sim [--viewer]` (`sim/fairino/`, FAIRINO URDF + fake controller).
  Calibrate/validate it against the real arm with `fairino_capture.py` + `fairino_compare.py` (docs/FAIRINO.md §8).
- Motion code must keep the checks in `scripts/fairino_check.py` (`problems_before_moving`, `set_manual`)
  and the typed `yes` before moving. Never command motion without the user's go.

## Hand detection (camera, no CUDA)
- `scripts/hand_live.py` (`make hands`): live MediaPipe Hand Landmarker (21 points/hand, same model as the
  EatingDetection repo) on the ZED **as a USB webcam** (`open_camera("zed-uvc")`, left image of the
  side-by-side stream; works on macOS, no ZED SDK, no depth). API: `vision/hands.py` (`HandDetector`, `Hand`,
  `draw_hands`). Needs `uv sync --extra hands` + model via `scripts/fetch_assets.py`.

- Point with a finger, the arm goes there: `scripts/hand_point.py calibrate|test [--sim]` (fingertip touches on the
  TABLE; pixel -> robot via a homography, `vision/hand_point.py`, file `vision/calib/hand_point.json`, gitignored).
  Camera must stay put after calibrating. ADR `docs/adr/2026-12-03-1532-vision-hand-point.md`.

- Gestures: `scripts/gesture_live.py` (`make gestures`, laptop cam by default). Held static poses (open palm = wake/stop,
  point, thumbs up/down) in `vision/gestures.py` (`classify_pose`, `PoseHold`); dialogue (wake -> robot proposes ->
  confirm) in `tasks/gesture_flow.py` (`GestureFlow`, returns arm actions; arm not wired yet). Clap/tap/wave were
  dropped as unreliable. ADR `docs/adr/*-vision-gesture-dialogue.md`.
- Handshake: `scripts/handshake.py [--sim]` (open palm -> arm offers hand -> drag mode -> shake detected from TCP
  height, `tasks/handshake.py` -> back to start -> gesture dialogue). In --sim the webcam palm drives the TCP
  (`FakeFairinoRPC.sim_drag_to`). Drag feel: `scripts/fairino_drag_feel.py` (payload + friction). ADR `*-arm-handshake.md`.

## Vision -> arm (object positions)
- One interface: `vision/api.py`. `ObjectLocator("zed:<host>").get_objects()` -> `list[SeenObject]`
  (`"zed"` instead of `"zed:<host>"` = ZED on this laptop's USB, needs an NVIDIA GPU + ZED SDK: `docs/ZED.md`)
  (label, confidence, `T_base_object` 4x4, size, yaw or None for round objects, table_z, footprint,
  capture stamp, relabelled). Robot base frame, metres, radians; `T_base_object` origin = top-surface
  centre, z up, x = long axis. Labels: `coffee_cup`, `paper_plate`, `paper_napkin`, `onderleggertje`.
- Arm side: `T_base_grasp = obj.T_base_object @ GRASP[label]` (grasp offsets live in the arm code, not
  in vision) -> airo `move_to_tcp_pose`; or `obj.to_pick_target()` for `tasks/pick_place.py`.
- Other processes: `scripts/locate_objects.py` writes the same data to `logs/objects.json`
  (`vision.api.load_json`, schema 1). Take the picture with the arm parked out of view.
- Needs a camera calibration with the ChArUco board (`scripts/calibrate_camera.py --camera zed`, see its
  `--help`); raw ZED recordings for offline work: `scripts/record_zed.py` -> `--camera "replay:data/..."`;
  ADRs `docs/adr/*-vision-*.md`.

## Working with the hardware
- Moving fingers, flashing and calibrating act on a physical gripper someone may be holding: ask the user
  before commanding motion or flashing, and move in small steps near the ends of travel.
- Only one BLE client can be connected at a time; a connected gripper stops advertising.
- Several teams' grippers are in the same room: never rename ours to a generic name.
- Upload error `could not open port /dev/ttyS0` means the Halberd is not on USB (cable unplugged or charge-only).
- The team router has no internet: downloads (uv, PlatformIO toolchain, Dwengo core, MuJoCo models) happen at home.
# CLAUDE.md

Team repo for the Dwengo **"Get a Grip"** hackathon (two days, on site).
Full challenge context: [`docs/CHALLENGE.md`](docs/CHALLENGE.md). Setup and commands: `README.md`.
Network/robot laptop: `docs/WORKFLOW.md`. Printing: `docs/PRINTING.md`.

## The challenge in one paragraph

Build a physical robotic gripper that can grasp, hold **and release** objects a standard
gripper finds difficult. Start from the supplied gripper kit (several printable designs,
e.g. parallelogram and rotational), design custom fingers or mechanisms, mount it on a
Franka **FR3** arm via the **Halberd wrist** (microcontroller, Bluetooth, Python control from a
PC), and tune the control. Mechanics and control together are what is judged. Each team also
gets an AmazingHand kit and a camera; Hugging Face provides GPUs. The arm trajectory is
**not fixed**: we may program the FR3 motion ourselves (the briefing's "provided trajectory" is
outdated).

## Hardware we have

* **Fairino FR3** robot arm (**not** a Franka; both are called "FR3"). Controlled from Python via
  `airo-robots` + the Fairino SDK: see `docs/FAIRINO.md` and the section "Fairino arm" below.
* **Wendy board** (NVIDIA Jetson Orin Nano, WendyOS) with a **ZED stereo camera**; runs `zed_node/`
  (`wendy run`), reachable over USB-Ethernet as `wendyos-hackathon-device-16.local`.
* **Dwengo** board (Halberd wrist microcontroller, Bluetooth/Python control).
* **Up to 8 servos.**

Most development happens **locally on the laptops** (sim, vision, tests); the boards only run
thin nodes (camera server, servo/gripper firmware). Keep code runnable without them.

## Branches / who works where

* `main`: shared base.
* Vision (object localisation, ZED on USB): merged into main, vision branches deleted (2026-12-03).
  Interface: section "Vision -> arm" above.

**Agents always work in a git worktree placed in `.claude/worktrees/`** (e.g.
`git worktree add .claude/worktrees/<name> -b <branch>`), never directly in the main checkout. This
keeps parallel agents from colliding and the repo clean.

## ADRs: write down all progress and decisions (every agent, every session)

Many of us work in parallel and sessions are kept short, so `docs/adr/` is the shared memory.

* **Start** a session by reading the latest ADRs of your area: `ls docs/adr | tail -20`.
* **Before ending** a turn that decided, found or finished something, write it to an ADR: decisions
  (and the alternatives dropped), findings (hardware facts, measurements, what failed), progress
  and open questions. No ADR = it didn't happen for the next session.
* File name `docs/adr/YYYY-MM-DD-HHMM-<area>-<slug>.md` (local time, `date +%Y-%m-%d-%H%M`), so `ls`
  sorts them chronologically and parallel branches never collide. No numbers, no index file.
  Areas: `vision`, `arm`, `gripper`, `cad`, `sim`, `infra`, `task`, `process`.
* Format: `docs/adr/README.md`. Keep it short.
* Never rewrite an old decision: write a new ADR and set the old one's status to
  `Superseded by <file>`. Progress on the same topic: append a dated line to that ADR's `## Log`.
* Commit the ADR together with the change it describes.

## Unknown until the opening briefing

Test objects, scoring/judging, schedule, deadlines, exact rules. When announced, write them in
`docs/TASK.md` and treat that file as the source of truth over `docs/CHALLENGE.md`.

## Rules for agents working here

* The existing toolkit assumes the **stock Franka Hand + printed fingertips**. The challenge
  is a **kit gripper on the Halberd wrist**. Check `docs/CHALLENGE.md` "What this means for this
  repo" (and `docs/TASK.md` if it exists) before extending Franka-Hand-specific code.
* Keep the single `Robot` API (`robot/`) backend-agnostic: new behaviour goes in `tasks/`, new
  hardware goes in a new backend file. Code must run in sim without the hardware.
* Real-robot safety: keep `--dry-run`, low default speed and `SafetyLimits` intact. Never
  remove the confirmation before the first real motion.
* The venue router has no internet: dependencies and models must be fetchable in advance
  (`uv sync`, `scripts/fetch_assets.py`). Do not add runtime downloads.
* Python 3.12 via `uv`; pin new deps in `pyproject.toml`/`uv.lock` and regenerate
  `requirements.txt` (command in README). Run `uv run pytest` before pushing.

## Hackathon mode (overrides the global "plan first / review" defaults)

Speed beats polish: quick & dirty fixes are fine, good code still matters but efficiency comes first.

* No reviewer agent / subagent reviews. Skip pre-commit unless something breaks.
* Run only the quickest check that proves a change works (one test, one script run).
* Don't propose a plan and wait for a go: pick the simplest approach, do it, say in one line what you did.
  Ask only if truly ambiguous or risky for the hardware.
* No refactors, abstractions or docs unless asked. Don't widen scope.
