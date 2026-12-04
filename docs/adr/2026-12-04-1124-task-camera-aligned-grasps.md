# Camera-aligned grasps to absorb ZED depth noise

Status: Accepted
Area: task
Branch: main

## Context
ZED object detection is accurate laterally (image u/v) but noisy along the camera depth axis (`ray = normalize(obj_xy - cam_xy)`, where `cam_xy = T_base_cam[:2, 3]` from `vision/calib/table.json`, currently `(-0.655, -0.357)` looking roughly along `+X`). Arbitrary / radial approach directions turn depth noise into lateral misses on the cup and edge-inset errors on flat round objects.

## Decision
Align grasp orientations with the horizontal camera depth ray (`ScrapeGraspConfig.camera_xy`, auto-loaded from `vision/calib/table.json` via `default_camera_xy()` and cached by mtime):
- **`coffee_cup`**: approach along the camera depth axis — try `-ray` first (starting behind the cup in camera frame and pushing `cup_overshoot_m = 8 cm` through toward the camera), and fall back to `+ray` (camera side, same depth axis) when `-ray` fails IK reach (necessary on the `+X` half of the table because FR3 wrist reach is ~`0.52 m` and wrist sits `~0.41 m` behind the cup at pre-grasp). `motion_executor._resolve_reachable_grasp_plan` keeps legacy directions only after `[-ray, +ray]` as last-resort IK fallbacks.
- **Round flat objects (`paper_plate`, `onderleggertje`)**: grab a side **perpendicular** to the camera depth ray (so the two fingers are `⊥ ray` and depth noise shifts the disc tangent to the rim, causing `< 5 mm` rim shift for `±3 cm` depth error), preferring the robot-base-facing perpendicular side first and the opposite perpendicular side second.
- **`paper_napkin` (`serviette`)**: unchanged (always scrape along its short axis).

## Consequences / open questions
- Recalibrating the camera (`vision/calib/table.json`) automatically updates grasp directions without code changes.
- `cup_overshoot_m` (8 cm) and `cup_approach_standoff_m` (10 cm) kept unchanged for now; tune on hardware if depth noise exceeds them.
- `check_place_reachability` now accepts an optional `q_seed` and uses `_cup_ik_j6_roll` for rolled `CupPlacePlan`, fixing paired cup pick+place IK validation.

## Log
- 2026-12-04 11:24: Implemented in `tasks/hard_code_per_object.py`, `tasks/collision_planner.py`, `tasks/motion_executor.py`, `scripts/test_grasp_flow.py`, and `tasks/table_demo.py`. Verified with `pytest` (58 unit/demo/choreography tests + full MuJoCo sim control-flow test).
