# G.R.I.P. Mission Cockpit: IPC Bus bridge, gripper control pad + sensor sparklines, 1-click stack launch, and offline audio/voice

Status: Proposed (unit-tested with live IPC bus + sim fallback; zero external dependencies)
Area: infra / ui
Branch: feat/ui-cockpit-bus-audio   Owner: overnight engineering session

## Context
- `ui/server.py` previously consumed only UDP arm/finger telemetry and had no visibility into the IPC bus (`task/state`, `vision/gestures`, `gripper/state`), no direct gripper manual control pad, no sensor visualization, no 1-click launch for persistent nodes, and no audio/voice feedback or full-screen judge presentation mode.

## Decision
- **`ui/bus_bridge.py` (`BusBridge`)**: lazily observes the IPC bus (`auto_start=False`) in a background thread, forwards `task/state`, `task/prompt`, `vision/gestures`, `vision/objects`, and `gripper/state` over SSE (`event: bus`), mirrors gripper finger/sensor state into `Twin`, and executes `POST /api/gripper/cmd` via `gripper/cmd` RPC (with a clean 3D hologram sim preview fallback when `gripper_node` is offline).
- **UI Server Endpoints (`ui/server.py`)**: added `GET /api/bus/status`, `POST /api/gripper/cmd`, and `POST /api/stack/launch` (1-click launch of `perception_node` + `gripper_node` matching SIM/REAL mode).
- **Frontend (`ui/static/index.html`, `app.js`, `style.css`, `audio.js`)**:
  - Top-center live pipeline phase stepper (`WAIT -> SCAN -> SET TABLE -> INTERACT -> CLEANUP -> DONE`) + prompt + gesture badge.
  - Header live node health pills (`BUS`, `VISION`, `GRIPPER`), `⚡ STACK`, `🔊 AUDIO`, and `⛶ PRESENT` (or `F` key) full-screen presentation mode.
  - Interactive gripper control pad (L/R sliders, `OPEN / CUP / CLOSE / WIGGLE / BLINK` buttons, `GRASPED` badge, live ToF + Pressure sparkline canvas).
  - 100 % offline procedural WebAudio SFX + browser `speechSynthesis` announcements in `ui/static/audio.js`.

## Log
- 2026-12-04 00:50: implemented `ui/bus_bridge.py`, `ui/static/audio.js`, server & HUD upgrades, and verified with `tests/test_ui_cockpit.py`.
