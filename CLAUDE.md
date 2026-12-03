# GetAGrip: notes for AI agents

Hackathon toolkit for Dwengo's "Get a Grip" challenge. Start with `README.md` (repo map, Robot API,
sim notes). Halberd gripper details: `docs/HALBERD.md`. Network / robot laptop: `docs/WORKFLOW.md`.

## Commands
- Install: `uv sync --all-extras`. `uv sync` **removes** extras you don't list, so always pass the ones you need.
- Tests: `uv run pytest` (no hardware needed; `tests/test_halberd.py` uses a fake BLE gripper).
- Run scripts with `uv run python scripts/<name>.py`, firmware with `uv run pio ...` (PlatformIO is a dev dependency).
- After changing dependencies, regenerate the pip fallback:
  `uv export --no-hashes --no-dev --no-emit-project -o requirements.txt`.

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

## Working with the hardware
- Moving fingers, flashing and calibrating act on a physical gripper someone may be holding: ask the user
  before commanding motion or flashing, and move in small steps near the ends of travel.
- Only one BLE client can be connected at a time; a connected gripper stops advertising.
- Several teams' grippers are in the same room: never rename ours to a generic name.
- Upload error `could not open port /dev/ttyS0` means the Halberd is not on USB (cable unplugged or charge-only).
- The team router has no internet: downloads (uv, PlatformIO toolchain, Dwengo core, MuJoCo models) happen at home.
