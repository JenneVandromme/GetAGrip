# Arm compensates the parallelogram finger dip (one finger closes, other held closed)

Status: Superseded by 2026-12-03-1329-gripper-mirrored-close-fixed-tip.md
Area: gripper
Branch: gripper/finger-compensation   Owner: gripper session (Wolf)

## Context
- Official Dwengo/Grip-IT parallelogram gripper: per finger a parallelogram with top link L = 30 mm,
  link angle 154.2 deg open -> 65.4 deg closed (Dwengo `parallel_gripper_servo` example; gives its 79 mm
  opening). The finger translates, so its tip moves on a circle: `out = L(cos phi_c - cos phi)`,
  `down = L(sin phi - sin phi_c)`.
- One finger held closed, the other closing: the moving tip starts 14.2 mm above the closed tip, touches
  its level at phi = 114.6 deg (~44 %), dips 2.7 mm below it at phi = 90 deg (~72 %), ends level. With
  the closed finger on the table, that dip pushes into the table.

## Decision
- `tasks/finger_compensation.py` `FingerCompensation(T_start, left=(a,b), right=(a,b), speed)`: gripper
  forward kinematics + inverse for the arm: TCP pose(t) (4x4, base frame) that lifts the arm along the
  table normal so the **lowest fingertip stays at its t = 0 height**. `pose_at(t)`, `waypoints(dt)`.
  Finger % assumed linear in time (firmware ramp) and linear in link angle. Never moves anything:
  an executor streams the poses (e.g. airo `servo_to_tcp_pose`) and starts the finger move at the same time.
- Dropped for now: tilting the gripper so *both* tips stay on the table the whole way (needs ~20-25 deg
  of tilt; only if a task needs the moving tip to scrape the table from fully open).

## Consequences / open questions
- Untested on the real gripper: check that an open tip is ~14 mm higher than a closed one and ~2.7 mm
  lower at mid-travel; our calibration (0..144/145 deg servo) may not hit exactly 154.2/65.4 deg.
- TCP closing/approach axes (default y / z) only matter if the gripper is tilted; verify before tilting.
- BLE latency between `set_left(..., wait=False)` and the arm start is unmeasured.

## Log
- 2026-12-03 13:09: module + `tests/test_finger_compensation.py` pass; profile via `python -m tasks.finger_compensation`.
- 2026-12-03 13:27: `scripts/fairino_finger_close.py` links it to the arm, reusing Jenne's `fairino_check`
  (connect, `problems_before_moving`, `set_manual`, typed `yes`) and `fairino_teach` (pose files, soft limits).
  Flow: touch pose (`poses/touch.json` pose 1, or `--here`) -> MoveJ/MoveL `--approach` mm above -> fingers
  right closed / left open -> MoveL down -> `set_left(100, wait=False)` + own ServoMoveStart/ServoCart(abs,
  base, every `--period` 8 ms)/ServoMoveEnd stream of `pose_at(t - finger_delay)` -> MoveL up -> manual.
  Refuses if FK and measured TCP differ > 1 mm (tool frame) or gripper tilt > 10 deg. CSV log per run in
  `logs/`. Verified only with a fake arm + fake gripper (8.0 ms loop, lift 0 -> 2.72 -> 0 mm).
  Untested on hardware: ServoCart arg order copied from airo (SDK not installed here), BLE delay guessed 30 ms.
