# Anti-fold angled lay-down placement for flat objects

Status: Accepted
Area: task
Branch: main

## Context
Flat objects (`onderleggertje`, `paper_plate`, `paper_napkin`) hang downward from the pinched edge along the right-finger direction (`+closing_dir`, toward object center). Lowering straight down onto `place_tcp_xy` lets a hanging napkin or doily buckle/fold backward toward the left finger (`-closing_dir`).

## Decision
Update `plan_place_object` (`tasks/hard_code_per_object.py`) for flat objects so `T_above -> T_release` performs a diagonal anti-fold lay-down sweep:
- `T_above` height is `max(cfg.lift_height_m, 2 * half_extent)` above `release_tcp_z` (object diameter for `onderleggertje` = 18.8 cm / `paper_plate` = 18.1 cm; grasped short-side width for `paper_napkin` = 10.3 cm), clearing the hanging edge above the table.
- `T_above` XY is shifted `+sweep_offset_m` along `+closing_dir` (toward the fixed right finger / hanging direction), where `sweep_offset_m = cfg.place_sweep_ratio * (2 * half_extent)` (`place_sweep_ratio = 0.5` -> 9.4 cm doily, 9.05 cm plate, 5.15 cm napkin; verified inside Fairino FR3's ~0.53 m top-down reach at `TABLE_SETTING_TARGETS`).
- Linear `MoveL` from `T_above` to `T_release` simultaneously lowers to table height and moves in `-closing_dir` (toward the left finger), landing at `place_tcp_xy` at table height so the hanging tail lays flat in `+closing_dir` without folding.
- `check_place_reachability` also validates the midpoint of the diagonal sweep; `drop_held_object` (`tasks/motion_executor.py`) gracefully shortens `place_sweep_ratio` (`0.25 -> 0.0`) only if an already-held drop near the workspace edge exceeds FR3 reach.

## Consequences / open questions
- `T_retreat` still lifts straight up (`lift_height_m`) after opening fingers.
- `place_sweep_ratio` can be tuned on the real arm if flexible napkins/doilies want a larger or smaller sweep angle.

## Log
- 2026-12-04 11:36: Implemented in `tasks/hard_code_per_object.py` and `tasks/motion_executor.py`; verified with `pytest` (unit + full MuJoCo 4-object control-flow sim).
