# Simulated cup lid physics & 5-Act Barista & Butler Judge Showreel Choreography

Status: Proposed (verified end-to-end in Fairino MuJoCo sim: lid physically lifts, carries over cup, and snaps onto rim!)
Area: sim / task
Branch: feat/sim-lid-and-full-challenge-choreo   Owner: overnight engineering session

## Context
- PR #13 (`gripper/grab-cup`) added `plan_lid_on_cup` and `execute_lid_on_cup`, but `sim/fairino/sim_objects.py` had no `lid` object or cup-rim stacking support, and there was no unified multi-act showcase runner combining greeting, table setting, lid-on-cup tap seal, interactive gestures, and cleanup with per-act selection for judge Q&A.
- Morning preflight revealed that `plan_lid_on_cup` at `(0.18, -0.58)` (r = 0.607 m) exceeds Fairino FR3's straight-down IK sphere, whereas `(0.14, -0.44)` (r = 0.462 m) succeeds cleanly for BOTH horizontal cup grasp and top-down lid-on-cup.

## Decision
- **Simulated `lid` (`sim/fairino/sim_objects.py`)**: added `lid` (Ø 75 mm, h = 12 mm), centred top-down pinch attachment at 45..75 % in `SimGraspTracker`, cup-rim stacking in `_resting_z_top`, and `spawn_barista_set()`.
- **Barista Showreel (`tasks/choreography.py`, `scripts/demo_showreel.py`)**: 5-Act orchestrator (`greet`, `set_table`, `cap_cup`, `interactive`, `cleanup`) with per-act CLI selection (`--acts`), IPC bus `task/state` announcements, polite J5 bows, IK pre-checks, and a printed timing/success scoreboard.

## Log
- 2026-12-04 01:05: implemented lid sim tracking, `BaristaShowreel`, `demo_showreel.py`, and verified full `cap_cup` execution in Fairino MuJoCo sim via `tests/test_choreography.py`.
