# Whole-body 3D collision checking and tiered path planning for Fairino FR3 + Halberd

Status: Accepted
Area: arm
Branch: main   Owner: path-planning session

## Context
- Previously `tasks/collision_planner.py` only scored 2D fingertip scrape/cup approach angles; transit `MoveJ`/`MoveL` moves went straight from current joints to `T_hover`/`T_pregrasp`, from `T_lift` to `T_above`, and to `park`, sweeping the gripper, wrist, forearm, or held object straight through tall table objects (e.g. a 11 cm `coffee_cup` sitting between the arm and a `paper_plate`).
- The Fairino URDF/SDK ends at the flange and does not model the 210 mm Halberd gripper + fingers or held objects; all planned waypoints must also strictly obey live controller joint soft limits (`GetJointSoftLimitDeg()` with `2 deg` margin) and avoid large wrist flips.

## Decision
- Added `tasks/path_planner.py` (Layer 3) using the calibrated MuJoCo Fairino FR3 model (`sim.fairino.model.Kinematics`, ~22 us/FK):
  - **`WholeBodyCollisionChecker`**: fits exact outer bounding capsules to all moving arm STL meshes (`upperarm`, `forearm`, `wrist1..3`), adds the full 210 mm Halberd gripper housing, palm bar, open/closed parallelogram fingers, and rigid `HeldObject` geometry (hanging flat plate/doily/napkin, horizontal coffee cup extending 8 cm below TCP, or lid). Checks table obstacles (3D cylinders/OBBs), table plane, and self-collision (`gripper`/`held` vs `forearm`, `upperarm`, and `robot_base`).
  - **Tiered joint-space `plan_joint_path`** (for `MoveJ` transits): Tier 0 direct (`< 1 ms`, zero extra waypoints when clear) -> Tier 1 local MuJoCo damped-Jacobian lift/arch/detour (`~5-25 ms`, zero controller RPC calls, preserves elbow/wrist branch and J6-only cup roll) -> Tier 2 seeded 6D BiRRT (RRT-Connect) with greedy shortcutting and tight J5/J6 wrist-corridor bounds. All waypoints clip strictly to live `GetJointSoftLimitDeg()` + `2 deg` margin.
  - **Horizontal-constrained `plan_cartesian_path`** (for `MoveL` cup/lid carries): preserves exact horizontal wrist orientation (`|z_axis[2]| < 1e-6`), searching direct -> elevated arch -> lateral XY detours -> 2D A* with 0-IK pre-screening followed by full-body IK + soft-limit + jump-guard validation.
- Wired into `tasks/hard_code_per_object.py` (optional `q_path` / `transit_poses`), `tasks/motion_executor.py` (whole-body grasp/place validation, collision-free `grab_object`, `drop_held_object` with held-object modeling and round-object drop rotation, `put_lid_on_cup`, `move_to_joint_safe`), `tasks/table_demo.py` (safe `make_park_fn` and interactive drops), `scripts/test_grasp_flow.py` (preserving `big_joint_moves` on every leg), and `scripts/pipeline_steps.py plan`.
- Alternatives dropped: MoveIt/OMPL/Pinocchio (heavy new dependencies, slow/offline venue router); pure RRT without Tier 1 (slower and produces unintuitive swooping trajectories on the real arm).

## Consequences / open questions
- Clear transits incur `< 1 ms` overhead and emit zero extra waypoints; blocked transits typically plan in `14-45 ms` with 1-3 smooth waypoints.
- First real-robot run should still use `--hover-mm 20` and reduced `--speed` to visually confirm obstacle clearances against the physical cup/plate.

## Log
- 2026-12-04 11:33: implemented `tasks/path_planner.py`, wired into motion executor, table demo, `test_grasp_flow.py`, and `pipeline_steps.py`; verified with `tests/test_path_planner.py` + task & MuJoCo sim test suites.
