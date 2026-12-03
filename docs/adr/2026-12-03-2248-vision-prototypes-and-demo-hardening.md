# Update object prototypes to measured dimensions and harden table_demo + handshake flow

Status: Accepted (verified in unit tests and MuJoCo sim; live Fairino + ZED run pending on site)
Area: vision / task
Branch: vision/polish-demo   Owner: polish session

## Context
- `vision/locate.py` `PROTOTYPES` still held guessed dimensions from an early photo (`paper_plate` 0.042 m², `paper_napkin` 0.066 m², `onderleggertje` 0.055 m², `coffee_cup` 0.0065 m²), whereas real venue objects (`tasks/hard_code_per_object.py`, ADR `2026-12-03-1511`) are ~2–3× smaller in area.
- `tasks/table_demo.py` matched pointed spots to object centres only with no max distance limit, crashed the entire demo if an interactive point failed IK/joint limits, had no live target preview on `VisionGestureSource`, and had no `--handshake` start or `--yes` flag.
- `ui/programs.py` (`F_UI`) still listed `gesture_live.py` with `"Laptop cam": []` and `"ZED (USB)": ["--camera", "zed-uvc"]` after `gesture_live.py` switched to `--camera zed` by default.

## Decision
- **Measured `PROTOTYPES` (`vision/locate.py`)**: updated to real measured dimensions (`coffee_cup` 0.0038 m², `paper_plate` 0.0257 m², `paper_napkin` 0.0203 m² / aspect 1.91 / circ 0.71, `onderleggertje` 0.0278 m²). Kept `HEIGHT_RANGE` because YOLOE runs on 2D RGB only and stereo depth (`h_top`) is what separates flat `onderleggertje` from taller `paper_plate` / `coffee_cup`.
- **Shared handshake runner (`tasks/handshake.py`, `scripts/handshake.py`)**: extracted `wait_robot_state`, `load_pose_deg`, `sim_offer_pose`, `resolve_offer_joints`, and `run_handshake` into `tasks/handshake.py`.
- **Hardened `tasks/table_demo.py`**:
  - `find_closest_object` checks object footprints first (`contourArea > 1e-6` m²) and supports `max_dist_m` (`0.20` m in interactive mode) to ignore accidental points on empty table.
  - `handle_interactive_taps` catches `RuntimeError` from IK/joint-limit checks on grab and drop so unreachable points prompt again instead of aborting the demo.
  - `VisionGestureSource` adds `set_objects()` (live object overlay + `POINT -> <label>` preview), `wait_for_open_palm()`, and `sample_hand_y()`; added `--handshake` and `--yes` CLI options.
- **Control UI (`ui/programs.py`)**: aligned `gestures` / `hand_point` variants with 3D `zed` defaults and added `Full table demo` (`tasks.table_demo`).

## Consequences / open questions
- All logic works offline/in `--sim` (`FakeFairinoRPC` + MuJoCo). Real `HEIGHT_RANGE` 12 mm boundary between `onderleggertje` and `paper_plate` still needs checking on site with live ZED table frames.

## Log
- 2026-12-03 22:48: updated `PROTOTYPES`, extracted `run_handshake`, hardened `table_demo.py`, updated `ui/programs.py`, and added unit + sim tests.
