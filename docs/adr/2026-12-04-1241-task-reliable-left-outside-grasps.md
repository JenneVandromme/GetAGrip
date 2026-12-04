# Reliable object picking: left claw outside / right inside, vision bias & closed-loop demo fixes

Status: Accepted
Area: task
Branch: main

## Context
Users observed two grasp failure modes on the Fairino FR3 + Halberd gripper:
1. The gripper claw (`left`, `+x_tcp` for `closing_axis="-x"`) must always approach flat objects from outside the border while the fixed (`right`, `-x_tcp`) finger lands inside the border.
2. Picks were sometimes slightly off and landed beside objects or grazed the coffee cup.

Inspection of the pipeline and recorded Day-2 ZED frames (`data/zed_20261204/now_a_*.npz`, `now_b_*.npz`) revealed four concrete root causes:
- **Oblique cup self-occlusion bias (`vision/locate.py`)**: the oblique ZED (~34 deg pitch) sees only the front `~46 mm` arc of a `70 mm` `coffee_cup`, pulling `minAreaRect` center `~11 mm` toward the camera (`-ray`). Because cup lateral clearance at 8 cm grasp height is only `7.15 mm/side`, any off-ray approach fallback (`±15..60 deg`) turned this bias into a lateral hit.
- **Depth-noise jitter on thin sheets (`vision/locate.py`)**: `Locator.measure()` substituted noisy `P[..., :2]` depth points wherever `h > 0` even for `2–4 mm` sheets (`onderleggertje`, `paper_napkin`), stretching napkin width (`128 mm` vs `103 mm` true) and causing `4.25 deg` yaw jitter and `4.4 mm` XY std across static `now_a` frames.
- **Footprint-blind flat scrape planning (`tasks/hard_code_per_object.py`, `tasks/motion_executor.py`, `tasks/fairino_move.py`)**: `plan_from_seen_object()` ignored `SeenObject.footprint` and `ObjectPose` dropped it, so narrowed/folded/occluded edges could leave the right finger outside or the left claw too close to an extended edge. `tasks/fairino_move.py` also still hardcoded `open_span_m=0.07` (real span `~0.0809 m`) and omitted `camera_xy`.
- **Table demo verification & interactive refresh gaps (`tasks/table_demo.py`, `scripts/test_grasp_flow.py`)**: `set_the_table` ran `_verify_object_moved` without parking the arm out of view first and overwrote `current_poses[label] = to_pose` even if verification still failed; `handle_interactive_taps` skipped `refresh_pose`; `refresh_pose` lacked a sibling-object distance guard; `test_grasp_flow.py`'s `run_cup` ignored `plan.squeeze_pct` and `cfg.finger_speed`.
- **Thin-object scrape claw height & close timing (`tasks/finger_compensation.py`, `tasks/hard_code_per_object.py`, `tasks/table_demo.py`, `tasks/fairino_move.py`)**: With `LEFT_CLOSED_DEG = 152` in Halberd firmware, `ParallelogramFinger.phi_open_deg` linearly extrapolated to `158.81 deg` (`+16.43 mm` vertical rise vs `14.22 mm` physical `154.2 deg` stop -> `+2.21 mm` excess upward arm lift during closure). Combined with default `finger_delay = 0.01 s` / `arm_lag = 0.085 s` (hardware measured `0.068 s` / `0.116 s`), the arm began rising ahead of the fingers and could skim 1–3 mm above thin objects (`onderleggertje` 2 mm, `paper_napkin` 4 mm).

## Decision
1. **`vision/locate.py` (`Locator.measure`)**:
   - Compensate oblique self-occlusion on tall cups (`h_top >= 0.045 m`) when depth extent along the camera ray is `< 62 mm` (and lateral width `>= 45 mm`), shifting `(cx, cy)` along `+ray` by `0.5 * min(0.070 - extent_r, 0.024)` (leaves full-disk top views untouched).
   - Restrict `P[..., :2]` parallax substitution to genuinely raised flat objects (`h_top >= 0.012 m`, `h > 0.006 m`) so thin sheets stay on exact `plane_xy`.
2. **`tasks/hard_code_per_object.py`, `tasks/motion_executor.py`, `tasks/fairino_move.py`**:
   - Add `_footprint_edge_extent_m` and propagate `SeenObject.footprint` via `ObjectPose.footprint` (`compare=False`, `repr=False`) into `plan_scrape_grasp` so the right finger stays inside narrowed/occluded edges (`>= 0.50 * half_extent`) and the left claw stays `>= 20 mm` outside observed footprint edges.
   - Fix empty-obstacle `paper_napkin` fallback in `_resolve_reachable_grasp_plan` to always try `[primary_out, -primary_out]`.
   - Update `tasks/fairino_move.py` to use `default_open_span_m()` and `default_camera_xy()`.
3. **`tasks/table_demo.py`, `scripts/test_grasp_flow.py`**:
   - Park the arm before `_verify_object_moved` in `set_the_table`, keep the observed pose instead of `to_pose` when verification fails, run `refresh_pose` in `handle_interactive_taps`, and guard `refresh_pose` against stealing a distant sibling object.
   - Pass `plan.squeeze_pct` and `cfg.finger_speed` to `grab_cup` in `scripts/test_grasp_flow.py`.
4. **`tasks/finger_compensation.py`, `tasks/hard_code_per_object.py` (thin-object table scrape)**:
   - Add optional `z_preload_m: float = 0.0` to `FingerCompensation` (ramped smoothly over the first 25% of finger travel along `+approach_axis` so `T_start == T_touch` holds with zero touchdown plunge or `off_mm` abort risk) and `ScrapeGraspConfig.scrape_preload_m: float = 0.0025` (2.5 mm), enabled on flat scrape plans only when `surface_z_offset_m <= 0.0` (preserving exact `--hover-mm` safety offsets).
   - Sync default `finger_delay = 0.068` and `arm_lag = 0.116` (across `ScrapeGraspConfig`, CLI flags in `hard_code_per_object.py` / `table_demo.py`, and `MoveParams`) to the hardware-measured timings from `2026-12-04-0929`.

## Consequences / open questions
- Verified by unit/regression tests and offline replay on `data/zed_20261204/` (`now_a` napkin yaw std `4.25 -> 0.39 deg`, XY std `4.4 -> 1.3 mm`; `now_b` cup center shifted `+10.7 mm` along `+ray` onto true cylinder axis).
- Real-robot re-test of full 4-object pick-and-place (`table_demo.py`) remains to be confirmed on venue hardware.

## Log
- 2026-12-04 12:41: Implemented across `vision/locate.py`, `tasks/hard_code_per_object.py`, `tasks/motion_executor.py`, `tasks/fairino_move.py`, `tasks/table_demo.py`, `scripts/test_grasp_flow.py`, and regression tests.
- 2026-12-04 12:49: Added `FingerCompensation.z_preload_m` / `ScrapeGraspConfig.scrape_preload_m` (2.5 mm) and hardware timing defaults (`finger_delay=0.068`, `arm_lag=0.116`) to prevent the closing claw from skimming above thin objects (`onderleggertje`, `paper_napkin`).
- 2026-12-04 13:26: Restricted `scrape_preload_m` to `paper_napkin` via `SCRAPE_PRELOAD_SCALE` (`0.0` for `paper_plate` and `onderleggertje`) in `tasks/hard_code_per_object.py` after real-arm runs showed 2.5 mm downward preload caused the fixed non-claw finger to push into the table/plate and intermittently stall servo closure on plate and onderleggertje while working well on napkin.
