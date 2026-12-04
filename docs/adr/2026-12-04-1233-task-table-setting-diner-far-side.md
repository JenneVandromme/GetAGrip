# Table setting layout: diner at the far side, napkin right, cup left past the plate top

Status: Accepted
Area: task
Branch: main

## Context
Supersedes `2026-12-04-1218-task-table-setting-layout-far-side.md` (napkin/cup were placed as if the diner sat at the
camera). The diner sits at the FAR side of the table (large +X; camera at x ~ -0.66 looks along +X), facing the camera.
Seen from the diner (facing -X): right = +Y, left = -Y, "top of the plate" = towards the camera (-X).

## Decision
`tasks/table_demo.py` (= the old main layout rotated -90 deg around the plate):
- onderleggertje + plate stack at `PLATE_CENTER_XY = (0.20, -0.45)`
- napkin at (0.20, -0.24), yaw 0 (diner's right, long side along X)
- cup at (0.07, -0.58) (diner's left, 13 cm past the plate towards the camera)
`SET_ORDER` unchanged. Plate x = 0.20 because the sim IK for the stacked plate place fails from x ~ 0.24.
Sim demo spawns for napkin/cup moved to (-0.08, -0.20) / (-0.08, -0.45) (`sim/fairino/sim_objects.py`,
`tests/test_sim_control_flow.py`) so they do not overlap the new targets.

## Consequences / open questions
- Not tried on the real arm; sim IK passes for all four moves.
- `morning_preflight` Lid-on-Cup plan WARNs (no IK for above_cup / lid_release) at the old and the new cup spot: pre-existing.

## Log
- 2026-12-04 12:33: Implemented; `tests/test_table_demo.py`, `tests/test_sim_control_flow.py`, `tests/test_choreography.py` pass, preflight IK passes for all four moves.
