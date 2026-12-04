# Open palm stops the arm immediately; point -> point -> thumbs up moves an object

Status: Accepted (2026-12-04)

## Decision
- **Stop:** `tasks/interrupt.py` `InterruptibleRobot` wraps the arm in `table_demo` (after the handshake; the
  handshake keeps the raw arm). `OpenPalmPauseMonitor` (bus only) calls `stop_now()` on OPEN PALM: `StopMotion` +
  a flag that makes every further move / ServoCart step raise `MotionInterrupted` (a stopped Fairino move reports
  "done", so without the flag the next move would just run). THUMBS UP = retry the interrupted object,
  THUMBS DOWN = abort the phase -> idle (arm to the start pose). Armed during set table, clean up and every
  interactive move. `aborted` resets at the start of every phase/command (it used to stay True forever and skip
  the cleanup). `MotionInterrupted` is not a RuntimeError, so the "skip this object" handlers don't swallow it.
- **Point flow:** point = select the closest object (arm does not move), point again = destination (point again
  to change it), THUMBS UP = pick + place (paired IK check before any motion), THUMBS DOWN / OPEN PALM / 20 s =
  cancel. Was: grab immediately on the first point, then wait for the drop point.

## Known limits
- An interrupted object stays in the gripper. Retry re-runs the whole pick from its old spot (the fingers open
  above it = it drops there, then gets picked again); abort goes home holding it.
- With `--gesture-camera` (no bus) nothing listens during motion: stop only works with `--bus`.
- Not yet run on the real arm (fake-arm + fake-bus tests only).
