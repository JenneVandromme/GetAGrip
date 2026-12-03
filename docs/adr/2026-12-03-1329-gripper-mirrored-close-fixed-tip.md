# Mirrored close with one fingertip fixed in the world, gripper kept perpendicular

Status: Done
Area: gripper
Branch: gripper/finger-compensation   Owner: gripper session (Wolf)

## Context
- Supersedes `2026-12-03-1309-gripper-finger-compensation.md` (one finger held closed, arm only lifts).
  Team wants: no tilt ever, and one fingertip at exactly the same world point throughout.
- Parallelogram geometry as in that ADR: tip `out = L(cos phi_c - cos phi)`, `down = L(sin phi - sin phi_c)`,
  L = 30 mm, phi 154.2 -> 65.4 deg.

## Decision
- Both fingers move mirrored (same %, same speed), so both tips are always at the same height. The arm
  translates by minus the fixed (right) tip's motion: that tip stays put, the left tip scrapes along the
  table at the same height and meets it when closed. Orientation never changes; the touch pose is snapped
  exactly perpendicular to the table (yaw kept), refused if taught > 5 deg off.
- Full close 0 -> 100 %: arm 39.5 mm sideways toward the right finger's side, up to +16.9 mm (t ~72 %),
  ends +14.2 mm.
- `tasks/finger_compensation.py` (`FingerCompensation(T_start, start, end, speed, fixed)`, `perpendicular`),
  `scripts/fairino_finger_close.py` (Jenne's checks/prompt/pose files; IK + soft limits checked for every
  pose of the plan; ServoCart stream; CSV log). Teach `poses/touch.json` with BOTH fingers OPEN.
- Dropped: tilting to keep both tips down (team: stay perpendicular); one finger held closed (left tip
  can't stay on the table without tilt).

## Consequences / open questions
- `--closing-axis` (TCP axis from left to right finger, default y) sets the sideways direction and is
  unverified: a wrong sign drags the fixed tip 79 mm. First real run: `--run --hover 20`, watch the right tip.
- Still unverified on hardware: geometry (~14 mm open/closed height difference), ServoCart arg order (from airo),
  BLE start delay (30 ms guess: tune `--finger-delay` from the CSV log).

## Log
- 2026-12-03: planner tests pass (fixed tip constant to 1e-12, moving tip at table height); full script run
  against a fake arm + fake gripper: 292 setpoints at 8.0 ms, right tip spread 0.000 mm, TCP y 39.5 / z 16.9 mm.
- 2026-12-03 13:36: `scripts/test_finger_close.py`: guided hardware test, `yes`/`skip` per step:
  1 connect (read only) -> 2 fingers only (measures BLE delay, checks mirrored) -> 3 10 mm sideways nudge in
  the air, user says which way it went, wrong `--closing-axis` flipped for the session -> 4 full close
  `--test-hover` 20 mm above the table -> 5 on the table. `fairino_finger_close.py` split into reusable
  `plan/touch_pose/preflight/armed/go_above/execute`. Both scripts verified against fakes only.
- 2026-12-03 13:45: Fairino SDK installed on Wolf's Linux laptop (`~/bin/fairino-python-sdk`, repo tag V4.0.2, reports SDK:V2.3.2; the
  controller is Robot:V4.0.2; `.pth` in main + worktree `.venv`). Checked: `ServoCart(mode, desc_pos, exaxis, ...,
  cmdT=0.008)`, mode 0 = absolute in base frame, cmdT suggested 0.001..0.016 s: matches our call.
  `robot_state_pkg.tl_cur_pos` exists. Laptop Ethernet (`enp108s0`) still needs the static 192.168.58.10.
- 2026-12-03 13:46: laptop on 192.168.58.10 (nmcli profile `fairino`), ping 0.2 ms. Read-only check OK (manual,
  fault (0,0)). Controller has **tool 1 active, TCP offset z = 210 mm** (FK vs measured TCP 0.006 mm, so taught
  poses map fine). Arm was standing with the gripper horizontal: plan correctly refused (tilt 93 deg).
- 2026-12-03 13:58: `poses/touch.json` taught (TCP at [56, -448, -60] mm, tool 1). Read-only plan passes all
  checks; sideways move with --closing-axis y = base [-0.62, +0.78, 0]. No finger_close log yet = no
  compensated close streamed so far.
- 2026-12-03 14:10: first real runs (14:03 in the air, 14:04 on the table). `--closing-axis y` confirmed
  (moved base [-24.6, +30.9, +14.2] mm as planned). ServoCart loop 8.0 ms. **Arm lags its streamed poses by
  84-88 ms** (shifting the command leaves 0.1 mm residual); reported fingers start ~0-10 ms after the BLE
  command. Fix: `--arm-lag 0.085` (default): finger command sent arm_lag - finger_delay s into the stream, so
  the arm's actual motion lines up with the fingers. Each run prints measured lags + suggested flags.
  New flags for table calibration: `--hover` down to -3 mm, `--link-mm/--phi-open/--phi-closed` (geometry).
- 2026-12-03 14:45: hardware changed, gripper no longer closed fully: team set BOTH closed angles to 150 deg
  (`fingers_calibration.h`, was 144/145; not re-measured). Finger geometry now follows the firmware:
  `ParallelogramFinger` default phi_open = 65.4 + (88.8/144.5) * servo span (157.6 deg at 150), 100 % stays
  tips touching (65.4). Full close now: 40.2 mm sideways, up to +18.6 mm, ends +15.8 mm. `--phi-open` overrides.
- 2026-12-03 14:50: new touch pose `poses/touch2.json` (fingertip [72.4, -418.4, -56.2] mm) is now the default
  `--pose`; the team confirmed it is at table height (the first pose `touch`, [56.2, -448.4, -60.5], was slightly
  above the table). Note: touch2 is 4.3 mm higher in base z than touch, so the table is not level between
  the two spots or the base frame is tilted. Run at 14:47 used touch2.
- 2026-12-03 14:58: team: speed x3 for the test. Defaults now `--speed 30` (was 10; scales MoveJ/MoveL) and
  `--finger-speed 150` %/s (was 50: close in 0.67 s, arm peak ~72 mm/s during the close, lag compensation unchanged).
- 2026-12-03 15:05: "arm too high" on touch2 runs: not a bug. Base z is UP (arm high = +350 mm). touch2 TCP z
  -56.2 is 4.3 mm ABOVE touch (-60.5); the 14:58 run reached exactly the taught pose (measured -56.2, tilt 0.6 deg,
  perpendicular snap changes nothing). touch2 was saved before the arm was lowered to the table (Enter saves
  the current pose). Re-teach; `fairino_teach.py record` now prints the TCP xyz of each saved pose.
- 2026-12-03 15:15: `touch2` re-taught at table height (TCP [93.0, -487.0, -70.2] mm). Run 15:11 worked, but the arm
  moved perpendicular to the fingers: it moved along TCP y as commanded, so after the hardware change the fingers
  close along TCP **x** (gripper presumably remounted 90 deg on the flange). Default `--closing-axis x`; the SIGN
  (x vs -x) is not verified yet: step 3 of test_finger_close.py decides it.
- 2026-12-03 15:20: **verified on the robot**: `--closing-axis -x` (step 3 nudge + runs 15:17 in the air and 15:18 on
  the table at touch2: arm moved [+25.8, +30.8, +15.8] mm = 40.2 mm along -TCP x, right tip stayed in place; team:
  "everything is alright"). Defaults now: touch2, -x, 150 deg fingers, --speed 30, --finger-speed 150, arm lag 85 ms.
- 2026-12-03 15:35: after the close the arm now carries the item: straight up (approach), then `--lift` higher,
  then `--shakes` x right/left `--shake-mm` along the finger line, back to the middle (all MoveL, IK/limits checked
  in `plan`). Team asked 300 mm lift: NOT reachable at touch2 (496 mm from the base axis, gripper straight down,
  210 mm tool): max 125 mm with +/-100 or 175 mm with +/-50; full 300 + 100 needs a touch spot ~300 mm from the
  base axis. Team chose 175 mm / +/-50 (defaults). Arm speed doubled: `--speed 60` (fingers stay 150 %/s).
- 2026-12-03 15:45: team: down/up too slow (was ~1 cm/s: MoveL 0.02 m/s = 1 % vel x 60 % override). Per-move speeds
  now as % of the arm's max with global override 100: `--table-speed 50` (MoveL down to / up from the table) and
  `--move-speed 80` (MoveJ to above, lift, shake). Script warns above 30 % and suggests halving for a first run.
  Replaces `--joint-speed/--linear-speed` in this script. ServoCart close is unaffected (follows the fingers).
- 2026-12-03 15:55: at 150 deg the closed fingers show a small gap again; team decided to keep 150/150 for now
  (re-measure later with `halberd_calibrate.py` if needed).
- 2026-12-03 21:30: runs in the simulator: `--sim` on `fairino_finger_close.py` and `test_finger_close.py` (fake arm
  with ServoCart + the measured 85 ms lag in `sim/fairino/fake_sdk.py`, fake gripper `sim/fairino/fake_gripper.py`).
  Sim run reports arm 88 ms behind its commands, 141 setpoints at 8.0 ms. In the UI (Gripper -> Mirrored finger
  close) the 3D view shows the right tip staying put while the left tip scrapes toward it. NOTE: calibration.json
  `finger_axis_deg` = -35.7 (14:54) contradicts the verified closing axis TCP -x (15:20): re-run
  `fairino_fingers.py calibrate` after the remount. The UI draws the fingers along TCP -x.
