# Backward mounting-profile exclusion zone (`y > 0`, `z <= 0.02 m`)

Status: Accepted
Area: arm
Branch: main   Owner: arm-safety session

## Context
- On the venue setup, the Fairino FR3 stands on a 4.5 cm mounting profile whose top surface sits at robot base `z = 0.0 m` (`table_z` is ~`-0.072 m`, table/objects are in `y < 0`).
- During a move, a wrist link swung backwards (`y > 0`) and low toward the profile, nearly colliding and requiring an emergency-stop press.
- `WholeBodyCollisionChecker` previously only guarded `z >= table_z` and a 7 cm radius `robot_base` column at `(0, 0)`, and `check_grasp_plan_collisions` / `check_place_plan_collisions` skipped checking when no sibling table obstacles were present.

## Decision
- Added `BACK_PROFILE_EXCLUSION` (`x in [-1.50, 1.50] m`, `y in [0.0, 1.50] m`, `z <= 0.02 m` — profile top `0.0 m` + `2 cm` safety margin) in `tasks/path_planner.py`.
- Enforced `BACK_PROFILE_EXCLUSION` unconditionally (via `check_exclusion: bool = True`) in `WholeBodyCollisionChecker.check_config`, `WholeBodyCollisionChecker.check_tcp_and_held_pose`, `check_joint_segment` (preserving start-escape only when the start pose itself began inside the zone), `_plan_joint_path_single_margin` (always rejecting goals inside the zone), and `plan_cartesian_path` 2D A* detour screening.
- Updated `check_grasp_plan_collisions`, `check_place_plan_collisions`, `tasks/motion_executor.py`, and `scripts/test_grasp_flow.py` to run whole-body checks even when there are zero sibling table obstacles, and updated `attach_palm_listen` in `tasks/table_demo.py` to move via `move_to_joint_safe`.
- Alternatives dropped: narrowing the box to only the profile width (wide slab behind `y > 0` safely protects against all backward low swings without affecting any front `y < 0` or high `z > 0.02` poses).

## Consequences / open questions
- All recorded poses (`demo`, `touch2`, `cup_ready`, `handshake`, `listen`, `touch`) and table-setting targets remain clear (>= 38 mm clearance).
- Scripted `fairino_teach.py play` replays raw joint poses directly and does not invoke `plan_joint_path`.

## Log
- 2026-12-04 12:54: Implemented `BACK_PROFILE_EXCLUSION` across `tasks/path_planner.py`, `tasks/motion_executor.py`, `scripts/test_grasp_flow.py`, `tasks/table_demo.py`, and added `test_backward_profile_exclusion_zone` in `tests/test_path_planner.py`.
- 2026-12-04 13:52: Extended `BACK_PROFILE_Y_MIN_M` from `0.0` to `-0.10` m (covering the table-side half of the ~20 cm mounting profile rail where the wrist collided when going for a napkin near the edge) and added `wrist1_link` to `_SELF_CHECK_DISTAL_LINKS` in `tasks/path_planner.py`.
