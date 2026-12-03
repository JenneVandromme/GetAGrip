# The arm is a Fairino FR3: control it from Python via airo-robots + Fairino SDK

Status: Accepted
Area: arm
Branch: F_RobotArmBasics   Owner: arm session (Jenne)

## Context
- The venue arm is a **Fairino FR3** (FAIRINO web app V3.9.5, controller `Robot:V4.0.2`), **not** a
  Franka FR3. `robot/real_backend.py` (pylibfranka) cannot drive it.
- Controller at `192.168.58.2`, no DHCP: laptop needs static `192.168.58.10/24`, no gateway.
  Web app is plain `http://`. SDK ports 20003 (XML-RPC), 20005 (state), 20007 (UDP).
- Fairino Python SDK (github FAIR-INNOVATION/fairino-python-sdk, V2.3.2): `linux/fairino/Robot.py` is
  plain Python + `python-mbedtls`, works on macOS arm64. Not on PyPI: installed via a `.pth` in `.venv`.
- Findings: `Mode(0)` gave undocumented error 123 right after someone hand-guided the arm; fault
  `(1, 17)` = "PTP joint command over limit"; error 14 while a fault is active; `GetLuaListPrepare`
  not supported by this controller; the web-app program `test3.lua` has an empty point table, so it
  never moves. Joint soft limits: J1 ±175, J2 −265..85, J3 ±150, J4 −265..85, J5 ±175, J6 ±175 deg.

## Decision
- Drive the arm with `airo_robots.manipulators.hardware.fairino.Fairino` (+ raw SDK for mode,
  enable, speed, faults). Scripts: `scripts/fairino_check.py`, `fairino_teach.py` (record/replay
  joint poses in `poses/*.json`, the preferred way to program motion), `fairino_lua.py`.
- Every motion: pre-move checks (no program running, not in drag mode, e-stop, no fault, poses inside
  limits, arm not moved by someone else), typed `yes`, then back to manual mode with verification.
- Dropped: Lua programs + web teach points as the main path (points can't be read back from code);
  writing our own XML-RPC client (airo already wraps the SDK).

## Consequences / open questions
- Full guide: `docs/FAIRINO.md`. The MuJoCo sim still models a Franka FR3.
- TODO: `--backend fairino` in `robot/factory.py` so `tasks/` and the demos run on this arm.
- Payload is configured as 0 kg on the controller: set the real gripper mass before drag mode /
  fast motion.

## Log
- 2026-12-03 12:47: verified from a MacBook: read state, fault reset, joint-6 test move, poses
  recorded (`poses/demo.json`). `play` written but not yet confirmed on the robot in this session.
  Merged main into `F_RobotArmBasics`.
