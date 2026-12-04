# ADR: IPC Bus Blackbox Flight Recorder, Telemetry Analyzer, and Offline Replay

- **Date**: 2026-12-04 01:15
- **Area**: infra / ipc
- **Branch**: `feat/ipc-blackbox-recorder-and-replay`

## Context
The GetAGrip stack communicates over a localhost Pub/Sub + RPC IPC bus (`ipc/bus.py`, `127.0.0.1:7667`) carrying `vision/objects`, `vision/gestures`, `vision/hands`, `gripper/state`, `task/state`, and `task/prompt`. Previously, `scripts/bus_monitor.py` printed live messages to stdout, but nothing persisted session telemetry to disk for post-run debugging, phase-duration measurement, or offline UI/cockpit replay during pitch rehearsals when the robot arm is powered down.

## Decision
1. Add `ipc/recorder.py` (stdlib only, zero extra dependencies):
   - `BusRecorder`: subscribes to `*` (or a glob), snapshots current latched topics, and appends crash-safe JSON Lines (`.jsonl`) with relative monotonic timestamps (`dt`).
   - `load_session()` / `summarize_session()` / `format_session_report()`: tolerates truncated tails after sudden `Ctrl+C`/power loss and extracts phase durations (`task/state`), gesture triggers, detected object labels, and gripper open/close/grasped metrics into a Markdown report.
   - `replay_session()`: replays recorded topics back onto the live IPC bus at arbitrary speed (`--speed`, `--topic`, `--loop`), skipping `$rpc/*` spy envelopes by default.
   - `build_synthetic_demo_events()`: provides a realistic 5-Act Barista Showreel telemetry stream (`wait_start -> scan_table -> set_table -> cap_cup -> interactive -> cleanup -> done`) for hardware-free cockpit testing.
2. Add thin CLI entry points `scripts/bus_record.py` and `scripts/bus_replay.py`.

## Consequences
- Zero runtime overhead on existing nodes (`ipc/bus.py` untouched; recorder acts as a normal subscriber).
- Complete file isolation from all other overnight feature branches.
- Day 2 trials can be recorded passively in the background (`uv run python scripts/bus_record.py`) and turned directly into timing metrics or live pitch-deck replays.
