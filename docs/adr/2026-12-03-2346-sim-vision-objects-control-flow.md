# Simulated table objects, vision mock, and end-to-end control flow

Status: Accepted (verified in unit + full Fairino MuJoCo sim tests)
Area: sim / vision / task
Branch: sim/vision-objects   Owner: sim control-flow session

## Context
- Testing the full control flow (`tasks/table_demo.py`, `scripts/fairino_goto.py`, `scripts/locate_objects.py`) in `--sim` or G.R.I.P. (`launch.py`) previously failed without a real ZED camera + calibration (`--camera zed`), had no challenge objects in `sim/fairino/` or the 3D UI, and skipped `FakeHalberdFingers` + `ServoCart` `FingerCompensation` in `table_demo --sim`.
- Simulating the real 310 mm Fairino flange+gripper geometry revealed that horizontal radial `coffee_cup` approaches at `r < 0.56 m` (including `TABLE_SETTING_TARGETS["coffee_cup"] = (0.22, -0.36)`) fold `J3` past its `±150°` soft limit, whereas `-Y` / tangential horizontal approaches succeed cleanly across the front table.

## Decision
- **Simulated scene & grasp tracking (`sim/fairino/sim_objects.py`, `scripts/sim_objects.py`)**: spawns `onderleggertje`, `paper_plate`, `paper_napkin`, and `coffee_cup` with measured dimensions at calibrated `table_z` (`poses/touch2.json`), syncs mocap bodies in `sim/fairino/model.py` (`--viewer`) and 30 Hz UDP telemetry (`ui/telemetry.py`), and attaches/releases objects in `SimGraspTracker` based on live Fairino TCP poses + `FakeHalberdFingers` linkage geometry (`ParallelogramFinger`, `closing_axis="-x"`).
- **Mocked vision (`vision/camera.py`, `vision/api.py`, `vision/node.py`)**: `open_camera("sim")` (when `env=None`), `ObjectLocator("sim")`, and `PerceptionNode(camera_spec="sim")` (`scripts/perception_node.py --camera sim`) render overhead RGB-D frames and emit `list[SeenObject]` via `SeenObject.from_detection` (also auto-writing `logs/objects.json` schema 1), matching the real ZED + YOLOE output contract across both IPC bus (`vision/scan_objects`) and standalone modes.
- **Control flow, motion executor & reactive watch mode (`tasks/table_demo.py`, `tasks/motion_executor.py`, `robot/gripper_node.py`, `scripts/fairino_goto.py`)**:
  - Added `--watch` (`watch_and_move_objects`) in `tasks/table_demo.py` to continuously poll vision, publish live `task/state` transitions on the IPC bus, and move any newly spawned or displaced object to `TABLE_SETTING_TARGETS` in `SET_ORDER` (including `paper_plate` stacking on `onderleggertje`).
  - Wired `connect_gripper(..., sim=True)` (`robot/gripper_node.py`) + `ServoCart` `compensated_close` in `--sim`, added horizontal-wrist IK seeds to `FakeFairinoRPC._ik` / `FairinoArm`, and added multi-direction IK reachability fallback (`_resolve_reachable_grasp_plan` in `tasks/motion_executor.py`).
- **G.R.I.P. 3D UI (`ui/server.py`, `ui/programs.py`, `ui/static/*`)**: unifies simulated objects with `OBJECT_MESH_SPECS` (`setSceneObjects`), adds `/api/sim/objects` (`SPAWN SET`, `SCATTER`, `CLEAR`, plus IPC bus gesture forwarding), and supports raycast table clicking (`CLICK: SPAWN` to place objects anywhere on the table, `CLICK: POINT` + `👍 UP` / `👎 CANCEL` to drive interactive gestures).
- Dropped: rigid-body contact-only grasping of 2 mm flat paper items in MuJoCo (unreliable without deformable physics; kinematic pinch/side-squeeze attachment tests actual TCP + finger trajectories accurately).

## Consequences / open questions
- Both `--sim` (CLI + G.R.I.P. web UI) and real hardware share the exact `SeenObject` / `ObjectLocator` and `MoveJ`/`MoveL`/`ServoCart` code paths; multi-direction cup/scrape fallback also hardens real-robot reachability on site.

## Log
- 2026-12-03 23:46: implemented `sim_objects.py`, `"sim"` camera/locator support, `watch_and_move_objects`, IK horizontal seeds + fallback, and G.R.I.P. 3D object spawner.
