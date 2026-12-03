# Fairino FR3 movement from vision poses (`robot/fairino_arm.py`, `tasks/fairino_move.py`, `scripts/fairino_goto.py`)

Status: Accepted (verified in MuJoCo Fairino sim; real Fairino hardware test pending)
Area: arm
Branch: arm/fairino-move   Owner: arm movement session

## Context
- `vision/api.py` reports `SeenObject` in `robot_base` frame (`T_base_object`, origin at top-surface centre, `+z` up, `+x` long axis), while Halberd gripper control (`robot/halberd_gripper.py`) is being developed separately by Wolf.
- The existing `Robot` / `tasks/pick_place.py` stack targets the 7-DOF Franka FR3 (`q[6]`, `pylibfranka`), whereas the venue arm is the 6-DOF Fairino FR3 (`airo_robots...Fairino`, `sim/fairino/`).
- Testing `sim/fairino/fake_sdk.py` revealed two issues in its original `_ik`: (1) an unweighted single-seed DLS loop returned wrapped out-of-limit angles (`[-194.8, 331.6, 667.6, ...]`) or `None`, and (2) `GetInverseKinRef`/`MoveCart` read `self.kin.data` without `self._lock`. Also, Fairino FR3 reaches `+X` cleanly around `[az, -90, -90, -90, 90, 0]` (`J3=-90, J5=+90`) whereas `J3=+90, J5=-90` points toward `-X` at `J1=0` (pushing `+X` targets against `J1=±175°`).

## Decision
- Upgraded `sim/fairino/fake_sdk.py` `_ik` to use `mink` with `soft_limits_deg` enforced (`_ik_local` for continuous `MoveL` path steps, multi-seed `+X`/`-X` posture fallback in `_ik`) under `self._lock`.
- Added `robot/fairino_arm.py` (`FairinoArm`, `FairinoSafetyLimits`): wraps `airo_robots...Fairino` (real or `--sim`), preserves `fairino_check.py` pre-move checks, 1 s drift check, joint soft-limit margin (`2°`), workspace box, `--dry-run`, typed `yes` confirmation, `StopMotion()` on error, and guaranteed `set_manual` on exit. Resolves IK across symmetric 180° gripper flips (`allow_flip=True`) and multi-quadrant Fairino seeds.
- Added `tasks/fairino_move.py` (`GRASP[label]`, `compute_grasp_pose`, `move_to_object`): computes `T_base_grasp = obj.T_base_object @ GRASP[label]` clamped above `table_z + table_clearance`, resolves a single orientation shared across `approach` (`MoveJ`) -> `grasp_pose` (`MoveL`) -> `lift` (`MoveL`) -> optional `place_xy` -> `retreat`, with optional gripper hooks (`on_before_approach`, `on_at_grasp`, `on_at_place`).
- Added CLI `scripts/fairino_goto.py` supporting `--objects-json`, `--camera`, or `--x/--y/--z`, `--go-only`, `--pause-at-grasp`, optional `--gripper MEGAGRIPPER`, `--dry-run`, `--sim [--viewer]`.
- Dropped forcing Fairino through the 7-DOF Franka `Robot` base class (`robot/base.py` / `tasks/pick_place.py`) to avoid widening scope or touching Franka code.

## Consequences / open questions
- Per-label `GRASP` offsets (`coffee_cup` `dz=-25 mm`, `paper_plate` `dz=-5 mm`, `paper_napkin`/`onderleggertje` `dz=0`) and `tool_yaw_deg` (0° default) need verification once the physical gripper bayonet orientation and `tool_offset_mm_deg` in `sim/fairino/calibration.json` are measured on the mounted gripper.
- Real-robot check needed: run `uv run python scripts/fairino_goto.py --objects-json logs/objects.json --dry-run` first, then live with `--speed 10` and e-stop in hand.

## Log
- 2026-12-03 15:26: implemented `fake_sdk.py` IK fix, `robot/fairino_arm.py`, `tasks/fairino_move.py`, `scripts/fairino_goto.py`, `tests/test_fairino_move.py`; verified `fairino_goto.py --sim` (dry-run + live sim pick-place) and `test_fairino_move.py` + `test_fairino_sim.py` (8 passed).
- 2026-12-03 15:37: projected `T_base_object` / TCP rotation blocks onto `SO(3)` (`_orthonormalize_se3`) after hitting a `spatialmath.SE3` rejection on 5-decimal-rounded `logs/objects.json` poses with non-zero yaw; re-verified multi-object JSON sim (`coffee_cup` + `paper_napkin`) and `tests/test_fairino_move.py` (3 passed).
- 2026-12-03 15:59: merged `main` (`ce6196f`: touch calibration, hand detection, finger compensation, validated `sim/fairino/calibration.json`); lowered default `FairinoSafetyLimits.z_min` from `0.005` to `-0.25` m (tightened from `obj.table_z + table_clearance`) so the real venue table (`z ≈ -0.070 m`) is within the safety box.
- 2026-12-03 16:08: wired `tasks/fairino_move.py` and `scripts/fairino_goto.py` to Wolf's `FingerCompensation` (`ServoCart`, `--closing-axis -x`) and `tasks/hard_code_per_object.py` edge-inset scrape grasp (`scrape` auto-selected for `paper_plate`, `onderleggertje`, `paper_napkin`; `topdown` for `coffee_cup`); added `ServoMoveStart`/`ServoCart`/`ServoMoveEnd` to `sim/fairino/fake_sdk.py`. Verified `test_fairino_move.py` + `test_fairino_sim.py` + `test_finger_compensation.py` + `test_hard_code_per_object.py` (27 passed) and `fairino_goto.py --sim` scrape run.
