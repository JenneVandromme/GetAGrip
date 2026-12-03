# Fairino FR3 simulator: same scripts with --sim, calibrated against the real controller

Status: Accepted
Area: arm / sim
Branch: F_RobotArmBasics   Owner: arm session (Jenne)

## Context
- The arm is only available part of the day; we want to test motions offline and know how far the sim
  can be trusted. The existing MuJoCo scene (`sim/scene.py`) is a Franka FR3: different kinematics.
- FAIRINO publishes `fairino3_v6.urdf` + STL meshes (frcobot_ros2, no license). Its joint limits equal
  the controller's soft limits. No flange offset in the URDF; datasheet: 100 mm.
- Check against 3 real TCP readings (default calibration: flange 100 mm, tool 210 mm z, no base yaw):
  0.9 / 0.5 / 0.6 mm error (readings rounded to 1 mm).

## Decision
- `sim/fairino/`: model from the URDF (downloaded into `~/.cache/getagrip`, pinned commit, via
  `fetch_assets.py`), `calibration.json` (committed), MoveJ planner, and `fake_sdk.py`: a fake
  `fairino.Robot.RPC`. airo's real `Fairino` driver runs on it, so all `fairino_*.py` scripts take
  `--sim [--viewer]` with the same code path. Arm is kinematic (follows the plan exactly).
- Calibration from real data: `fairino_capture.py` (read-only: ~300 controller FK samples, tool,
  payload, limits) + `fairino_compare.py fk --fit`; `fairino_teach.py play --log` + `fairino_compare.py
  traj --fit` for timing. Fits verified on synthetic data (kinematics recovered exactly; timing within
  0.02 s / 0.06 deg; acc and its speed exponent trade off, so log 3 speeds).
- Dropped: FAIRINO SimMachine (Docker/VMware image from a Lenovo box link, x86, untested on Apple
  Silicon) as the main sim; physics-driven position actuators (wrist was unstable, less exact).

## Consequences / open questions
- TODO with the arm: run the capture + 3-speed `--log` and fit (docs/FAIRINO.md section 8).
- Not simulated: Lua, teach points, ServoJ, force/torque, collision detection, hand guiding.
- Halberd gripper and test objects are not in the Fairino scene yet; `tasks/` doesn't use it yet.

## Log
- 2026-12-03 13:50: sim built and tested headless + viewer (fairino_check --move, teach play --log);
  `uv run pytest` 60 passed. Real-arm capture pending (robot cable was disconnected).
