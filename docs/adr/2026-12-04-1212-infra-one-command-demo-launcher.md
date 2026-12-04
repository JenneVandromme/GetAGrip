# One-command demo launcher and startup race fixes

Status: Accepted (2026-12-04)
Area: infra

## Context
Launching the full `--bus` demo previously required 3–4 separate terminals in a specific order (`zed_node`, `perception_node --camera zed:127.0.0.1`, `gripper_node`, `table_demo --bus`), had startup races (both nodes racing to bind `:7667`; `gripper_node` scanning BLE for ~5 s before joining the bus; `table_demo --bus` hanging silently if `perception_node` was absent; `--sim --bus` skipping `spawn_demo_set`), and UI `⚡ STACK` / `Makefile` defaulted to `--camera zed` (colliding with `zed_node` on `:8554`) and legacy Franka `make demo`.

## Decision
- Added `scripts/launch_demo.py`: starts/attaches to `ipc.bus` first, seeds the sim 4-object set when empty in `--sim`, auto-selects `--camera zed:127.0.0.1` vs `zed` by probing `http://127.0.0.1:8554/health` (with optional `--zed-node` auto-start), spawns missing `perception_node` and `gripper_node`, waits for `vision/scan_objects` and `gripper/cmd` on the bus (failing fast with log tails if a child dies), then runs `tasks.table_demo --bus`.
- Updated `robot/gripper_node.py` to join the IPC bus before starting the BLE scan so `connect_gripper()` never starts a competing BLE scan.
- Updated `tasks/table_demo.py` to verify `vision/scan_objects` when `--bus` is set and auto-spawn the sim set in `--sim --bus`.
- Registered `launch_demo`, `zed_node`, `demo_showreel`, and `zed:127.0.0.1` variants in `ui/programs.py`, updated `ui/server.py:_launch_demo_stack` to pre-start the bus and probe `:8554`, and wired `make demo` / `make demo-sim` in `Makefile`.

## Verification
- `uv run pytest -q tests/test_launch_demo.py tests/test_bus_pipeline.py tests/test_table_demo.py tests/test_smart_orchestration.py tests/test_overnight_bugfixes.py`: 28 passed.
- `uv run python scripts/launch_demo.py --sim --nodes-only --headless --bus-addr 127.0.0.1:7698` and `--sim --watch --dry-run --yes --headless --bus-addr 127.0.0.1:7698`: both exited 0.
