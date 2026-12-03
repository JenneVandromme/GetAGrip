# `sim/fairino/`: simulated Fairino FR3

A MuJoCo model of the venue arm (FAIRINO FR3) plus a fake controller, so every `scripts/fairino_*.py`
script runs unchanged with `--sim` (and `--viewer`). How to use it and how accurate it is:
[`docs/FAIRINO.md`](../../docs/FAIRINO.md) section 8. Decision record:
[`docs/adr/2026-12-03-1350-arm-fairino-simulator.md`](../../docs/adr/2026-12-03-1350-arm-fairino-simulator.md).

```
scripts/fairino_*.py --sim
        │  (connect() in fairino_check.py swaps the SDK)
        ▼
airo_robots Fairino driver   ← the SAME driver as on the real robot
        │  SDK calls: MoveJ, GetForwardKin, Mode, SetSpeed, robot_state_pkg, ...
        ▼
fake_sdk.py  FakeFairinoRPC  ── planner.py (MoveJ timing)
        │                    ── model.py   (MuJoCo model, FK, calibration)
        ▼
MuJoCo (background thread, real time; optional viewer)
```

| file | what it does |
|---|---|
| `model.py` | Downloads FAIRINO's `fairino3_v6.urdf` + meshes (pinned commit, cached in `~/.cache/getagrip/`, not in git: no license), builds the MuJoCo model, applies `calibration.json`. `Kinematics` = FK in the controller's units (deg in, `[x,y,z,rx,ry,rz]` mm/deg out). |
| `planner.py` | MoveJ profile: all joints start/stop together, trapezoid on the joint with the biggest move, speed = `vel% × SetSpeed%`. |
| `fake_sdk.py` | `FakeFairinoRPC`: answers the SDK calls airo and our scripts use, keeps a `robot_state_pkg` like the real state stream, reproduces the faults we saw on the real controller. Anything else raises `NotImplementedError`. |
| `calibration.json` | Everything that ties the URDF to the REAL controller: flange offset, base height/yaw, joint zero offsets, tool offset, soft limits, MoveJ timing. `fitted` lists what came from real data. Only change it with `scripts/fairino_compare.py ... --fit`. |
| `reference/` | Data captured on the real arm (and sim logs to compare with). See `reference/README.md`. |

Conventions: world frame = the controller's base frame; joint angles in degrees at the API (MuJoCo
uses radians internally); sites `flange` and `tcp` on `wrist3_link`. The arm is kinematic: it
follows the planned path exactly, objects added to the scene still collide with it.

Tests: `tests/test_fairino_sim.py` (FK vs real readings, planner, fake controller faults).
