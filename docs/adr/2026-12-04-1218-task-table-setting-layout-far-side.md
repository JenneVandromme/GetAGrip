# Table setting layout: onderleggertje at the far side, napkin left, cup right

Status: Superseded by 2026-12-04-1233-task-table-setting-diner-far-side.md
Area: task
Branch: main

## Context
The set-table targets put the plate stack near the robot and the napkin in front of it. We want a proper table
setting seen from the camera (camera at x ~ -0.66 looking along +X, `vision/calib/table.json`): the onderleggertje
at the far side (opposite the camera = large +X), the plate on top of it, napkin and cup beside it.

## Decision
`tasks/table_demo.py`: `PLATE_CENTER_XY = (0.20, -0.45)` (onderleggertje + plate stack), napkin at (0.20, -0.285)
yaw 0 (left of the plate from the diner's view, long side along X), cup at (0.25, -0.60) (right, slightly further out).
`SET_ORDER` unchanged (onderleggertje, plate, napkin, cup).
Sim IK limit for the stacked plate place is x ~ 0.23 (fails at 0.24), so x = 0.20 keeps ~3 cm margin. Re-check on the
real arm; the sim and the real arm may differ.
Sim demo spawns for napkin/cup (`sim/fairino/sim_objects.py` `DEFAULT_DEMO_SPAWNS`, `tests/test_sim_control_flow.py`)
moved to x = -0.02: the old spawns (x ~ 0.27) sat inside the new target zone and blocked placement.

## Consequences / open questions
- `morning_preflight` Lid-on-Cup plan WARNs (no IK for above_cup / lid_release) at the old and the new cup spot: not caused by this change.
- `test_vision_replay_bench_synthetic_noise_and_recorded_clips` fails (67 mm xy error) with uncommitted vision changes: unrelated.

## Log
- 2026-12-04 12:18: Implemented; `tests/test_table_demo.py`, `tests/test_sim_control_flow.py` pass, preflight IK passes for all four moves.
