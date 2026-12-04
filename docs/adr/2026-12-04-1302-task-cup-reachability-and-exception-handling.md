# Catch airo_robots exceptions in table_demo and harden cup linear reachability

Status: Accepted
Area: task
Branch: main

## Context
During a real-arm `table_demo` run, `approach_cup` (`tasks/hard_code_per_object.py`) raised `airo_robots.exceptions.RobotConfigurationException` on `move_linear_to_tcp_pose(plan.T_grasp)` after `move_to_hover` (`T_pregrasp`) had succeeded. Two gaps caused the crash:
1. `tasks/table_demo.py` only caught `RuntimeError`, whereas `RobotConfigurationException` (and `RobotSafetyViolationException` / trajectory exceptions in `airo_robots.exceptions`) inherit directly from `Exception`.
2. `check_plan_reachability` only checked the `T_pregrasp`, `T_grasp`, `T_lift` endpoints (seeded from exact `T_pregrasp` IK), while `approach_cup` jumped `18 cm` in a single `MoveL` whose `_assert_pose_is_valid` queries `GetInverseKinRef` from the live joint configuration.

## Decision
- **`tasks/table_demo.py`**: Catch `_MOVE_ERRORS` (`RuntimeError` plus `airo_robots.exceptions.{RobotConfigurationException, RobotSafetyViolationException, TrajectoryConstraintViolationException, InvalidTrajectoryException}`) across `set_the_table`, `put_lid_on_cup`, `handle_interactive_taps`, `clean_the_table`, and `watch_and_move_objects` so unreachable moves skip cleanly instead of crashing.
- **`tasks/hard_code_per_object.py` & `tasks/motion_executor.py`**:
  - Sample intermediate Cartesian waypoints in `check_plan_reachability` (`1/3`, `2/3` along `T_pregrasp -> T_grasp`, midpoint along `T_grasp -> T_lift`) and `check_place_reachability` (midpoints on `CupPlacePlan` descent/retreat), and chain `q_gr`/`q_lift` through a midpoint in `_resolve_reachable_grasp_plan` if a direct jump fails IK.
  - Add `_move_linear_checked` for `approach_cup`, `cup_lift`, and `execute_place_cup` (`T_release`, `T_retreat`): keeps the fast single `MoveL` whenever `is_tcp_pose_reachable` passes, and otherwise steps via verified `6–9 cm` Cartesian substeps only if chained IK succeeds (never moving partway if unreachable).

## Consequences / open questions
- Verified with `pytest` (`test_hard_code_per_object.py`, `test_table_demo.py`, `test_sim_control_flow.py`, `test_smart_orchestration.py`, `test_choreography.py`).
- Real-arm validation of a previously marginal cup spot remains to be confirmed on venue hardware.

## Log
- 2026-12-04 13:02: Implemented and verified with unit + MuJoCo sim tests.
