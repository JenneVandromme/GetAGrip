# Open palm moves the arm towards the person (listen pose); idle = back to the start pose

Status: Accepted (2026-12-04)

## Decision
Table demo (`tasks/table_demo.py`), after the handshake (the handshake itself is unchanged):
idle (arm at the joint pose where the program started) -> OPEN PALM -> arm MoveJ to `poses/listen.json`
(towards the person) -> THUMBS UP starts (set table / clean up), POINT picks an item, THUMBS DOWN or the 6 s
timeout -> back to idle = arm MoveJ to the start pose. Every wait for a command starts in idle, so after an action
the arm also returns to the start pose before listening again.
Implemented as two hooks on both gesture sources (`on_wake`, `on_idle` in `tasks/perception_client.py`:
`BusPerceptionClient` + `VisionGestureSource`), set by `attach_palm_listen()` only AFTER `run_handshake`.
A cancelled DROP while holding an object does not send the arm home (only cancels after a palm wake do).
Listen pose: `uv run python scripts/fairino_teach.py record listen --drag` (one pose, same >= 10 deg joint-limit
check as the handshake pose). Missing file -> palm dialogue works without moving the arm. `--listen-pose none` = off.

## Open
Start pose should become a hardcoded pose later (now: where the program started). Not yet run on the real arm.
