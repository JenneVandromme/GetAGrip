# Smart Halberd firmware (sensors, RGB LED, anti-stick release, standalone reflex mode) & BLE auto-reconnect

Status: Proposed (ready to flash on site; firmware compiled cleanly for nRF52840, Python side unit-tested)
Area: gripper
Branch: feat/halberd-smart-firmware   Owner: overnight engineering session

## Context
- `firmware/halberd/src/main.cpp` previously ran open-loop position ramps only: no sensor sleeve support (VL53L4CD ToF + analog pressure on `PIN_A0`), no `GRASPED`/`RELEASED` BLE events, no RGB wrist status feedback, no anti-stick release macro for thin paper items, and no standalone handheld demo mode.
- `robot/gripper_node.py` died permanently if the Halberd BLE link dropped or browned out mid-demo.

## Decision
- **Smart Firmware (`firmware/halberd/src/main.cpp`)** — 100 % backward-compatible with `HalberdFingers` (still exposes `generic` profile, axes 0/1 0..100 %, `open`/`closed`, USB serial `l`/`r`/`?`), adding:
  - Auto-detected `HalberdGripperSensor` (VL53L4CD ToF on `Wire1`/`Wire` + pressure on `PIN_A0`) with graceful fallback when unplugged (servos never disabled). Streams `tof` (mm) and `pressure` (V) at 20 Hz and emits native AGP `GRASPED`/`RELEASED` events.
  - Explicit command completion (`setAutoCompleteMotion(false)`) supporting named poses `open`, `closed`, `cup` (50 %), `lid` (52 %), `handshake` (35 %), `release_wiggle` (4-step anti-stick flick), and `grasp_gentle` (pressure-regulated close with `SET_EFFORT` target and graceful 50 % fallback).
  - On-board RGB LED status ring (`LED_R/G/B`): blue breathing = advertising, cyan = connected, amber = moving, emerald = grasped, pulsing green-cyan = pressure hold, magenta breathing = standalone handheld mode, red flash = stop/disconnect.
  - Standalone handheld demo mode toggled via long-press on `PIN_BUTTON1` (>= 1.2 s; exits on any BLE command): auto-catch via ToF if sensor sleeve is present, or 4-grip button cycle otherwise.
  - Verified clean PlatformIO build (`halberd`, RAM 7.6 %, Flash 19.6 %). Not flashed automatically (requires user present with physical hardware).
- **Python Client & Node (`robot/halberd_gripper.py`, `robot/gripper_node.py`)**:
  - Exposed `move_pose`, `release_wiggle`, `grasp_gentle`, `handshake_grip`, `set_effort`, `sensors`, `tof_mm`, `pressure_v`, `is_grasped()` with automatic software fallbacks on older firmware.
  - Added automatic BLE reconnection with exponential backoff in `GripperNode` / `scripts/gripper_node.py` (`connected` + `sensors` + `grasped` published on `gripper/state`).
- **Bench Suite (`scripts/gripper_bench.py`)**: read-only sensor monitor + cycle timing benchmark with CSV + PNG chart export for pitch slides.

## Log
- 2026-12-04 00:45: implemented smart firmware (compiled with `pio run`), updated `halberd_gripper.py` / `gripper_node.py`, added `gripper_bench.py` and `tests/test_halberd_smart.py`.
