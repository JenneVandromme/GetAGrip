# Hardware, network and repo workflow facts (day 1)

Status: Accepted
Area: infra
Branch: main   Owner: vision session

## Context
Facts found on 2026-12-03 that every session needs.

## Decision / facts
- Hardware: Franka FR3; Wendy board (Jetson Orin Nano, WendyOS 0.20.2, `hackathon-device-16`) with
  the ZED; Dwengo / Halberd wrist board; up to 8 servos. Development happens locally on the laptops;
  boards only run thin nodes.
- Wendy board on USB-Ethernet: `wendyos-hackathon-device-16.local` / `169.254.230.208`
  (`wendy device list`). The ZED node (`zed_node/`, port 8554, `GET /frame.npz`) was not serving yet
  at 11:30 (another session was setting it up).
- The venue Wi-Fi (10.57.x) has internet (huggingface.co reachable), unlike CLAUDE.md's
  "no internet" assumption. Still fetch models in advance.
- Several agents share the main checkout `~/dev/GetAGrip`: don't switch branches there; use a
  `git worktree` per branch (vision: `../GetAGrip-vision` on `vision/localize`).
- Progress and decisions go to `docs/adr/` (rule in CLAUDE.md).

## Consequences / open questions
- Untracked `main.py` (airo_camera_toolkit ZED test) in the main checkout: owner unknown,
  `airo_camera_toolkit` is not a project dependency.

## Log
- 2026-12-03 11:44: written.
- 2026-12-03 12:47: correction: the arm is a **Fairino FR3**, not a Franka FR3. See `2026-12-03-1247-arm-fairino-fr3-control.md`.
- 2026-12-03 13:08: worktrees now live in `.claude/worktrees/` (CLAUDE.md); vision is at
  `.claude/worktrees/vision-localize`.
