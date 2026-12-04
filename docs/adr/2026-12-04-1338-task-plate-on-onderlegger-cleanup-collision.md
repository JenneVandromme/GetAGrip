# Fix plate-on-onderleggertje collision check failures during cleanup

Status: Accepted
Area: task
Branch: fix/plate-cleanup-collision

## Context
During `clean_the_table`, returning `paper_plate` from on top of `onderleggertje` could fail with:
`[Error] Could not return 'paper_plate': ... collision check ... . Continuing cleanup.`

Three gaps caused this:
1. Stacking checks (`_is_plate_on_onderlegger`, `check_grasp_plan_collisions`, `check_place_plan_collisions`, `scrape_clearance_m`, `obstacles_3d_from_any`, `drop_held_object`, `table_demo.py`) all hardcoded `<= 0.04 m` (4.0 cm) center-to-center tolerance. Because `set_the_table` updates `current_poses["onderleggertje"]` to `to_pose` without rescanning (`verify_rescan=False` by default), and `clean_the_table`'s `refresh_pose` only updates `paper_plate` (while `onderleggertje` is occluded underneath), any combined placement/vision offset `> 4.0 cm` (even though `ONDERLEGGER_DIAMETER_M / 2 = 9.4 cm` and `BORD_DIAMETER_M / 2 = 9.05 cm`) caused `onderleggertje` NOT to be excluded from `sib_obs`, triggering `touch: collision gripper_fingers vs onderleggertje`.
2. `grab_object` did not exclude the underlying `onderleggertje` from `transit_obs` when picking `paper_plate` (unlike `drop_held_object`), and `clean_the_table` did not compute `place_stack_z_m`.
3. `_resolve_reachable_grasp_plan` skipped `check_place_plan_collisions` for round objects (`paper_plate`, `onderleggertje`), allowing an unplaceable cleanup target (e.g. overlapping `onderleggertje` between `9–18.5 cm`) to be picked up before failing in `drop_held_object`; and `_resolve_place_plan_and_q` for non-round objects lacked the `2 mm` fallback margin used during grasp resolution.

## Decision
- Added `PLATE_ON_ONDERLEGGER_TOL_M = 0.09` (just inside `ONDERLEGGER_DIAMETER_M / 2 = 0.094 m`) and `is_plate_on_onderlegger_xy` in `tasks/hard_code_per_object.py`, and replaced all duplicated `0.04` checks across `tasks/collision_planner.py`, `tasks/path_planner.py`, `tasks/motion_executor.py`, and `tasks/table_demo.py`.
- Excluded underlying `onderleggertje` from `grab_object`'s `transit_obs` when picking `paper_plate`, added `place_stack_z_m` in `clean_the_table`, checked rotated place orientations in `_resolve_reachable_grasp_plan` before grabbing round objects, and added the `0.002 m` tight-clearance fallback in `_resolve_place_plan_and_q` for non-round objects.

## Consequences / open questions
- Verified with `pytest` across `test_path_planner.py`, `test_table_demo.py`, `test_hard_code_per_object.py`, `test_smart_orchestration.py`, and `test_overnight_bugfixes.py`.

## Log
- 2026-12-04 13:38: Implemented shared `is_plate_on_onderlegger_xy` (9 cm tol), pre-grab place-collision check for round objects, `grab_object` doily transit exclusion, and regression tests.
