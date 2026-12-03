# Fairino arm: setup, control from Python, record & replay

> **Read this first.** The robot at the venue is a **Fairino FR3** (Chinese cobot brand
> FAIRINO), **not** a Franka Research 3. Both are called "FR3". The Franka code in
> `robot/real_backend.py` (`pylibfranka`) does **not** work with this arm. Everything in this
> file uses the Fairino Python SDK through [`airo-robots`](https://github.com/airo-ugent/airo-mono)
> (`airo_robots.manipulators.hardware.fairino.Fairino`). A simulated Fairino FR3 runs the same
> scripts with `--sim` (section 8); the older Franka scene in `sim/scene.py` is a different arm.

Verified on 2026-12-03 from a MacBook (Apple Silicon, macOS, Python 3.12), direct Ethernet
cable to the controller. Controller reports `Robot:V4.0.2` (web app shows V3.9.5), SDK `V2.3.2`.

---

## 1. Network

| | |
|---|---|
| Robot controller IP | `192.168.58.2` (Fairino factory default) |
| Your laptop | static `192.168.58.10` / `255.255.255.0`, **no router/gateway** |
| Web app | `http://192.168.58.2` (**http**, not https; port 443 is closed) |
| SDK ports | 20003 (XML-RPC commands), 20005 (state stream, "CNDE"), 20007 (UDP) |

The controller has no DHCP: without a static IP your laptop gets a `169.254.x.x` address and
nothing connects (Safari says "can't connect to server").

```bash
# macOS (the adapter name is what `networksetup -listallhardwareports` shows)
sudo networksetup -setmanual "USB 10/100/1000 LAN" 192.168.58.10 255.255.255.0
ping -c 3 192.168.58.2                                   # expect ~1 ms replies
# undo later:  sudo networksetup -setdhcp "USB 10/100/1000 LAN"
```
Windows: Settings → Network → Ethernet → IP assignment → Manual, IPv4 `192.168.58.10`,
mask `255.255.255.0`, gateway empty. Linux: `nmcli con add type ethernet ifname <if>
con-name fairino ipv4.method manual ipv4.addresses 192.168.58.10/24 ipv4.never-default yes`.

Web app login: ask the organizers.

---

## 2. Install (once per laptop)

`airo-robots` and `python-mbedtls` are already in `pyproject.toml`, so `uv sync` installs them.
The **Fairino SDK is not on PyPI** and must be installed by hand on every machine:

```bash
cd GetAGrip
uv sync
git clone --depth 1 https://github.com/FAIR-INNOVATION/fairino-python-sdk ~/bin/fairino-python-sdk
echo "$HOME/bin/fairino-python-sdk/linux" > .venv/lib/python3.12/site-packages/fairino_sdk.pth
uv run python -c "from fairino import Robot; print('SDK OK', hasattr(Robot, 'RPC'))"   # SDK OK True
```

* Use the **`linux/`** folder of the SDK on **macOS and Linux**: `linux/fairino/Robot.py` is
  plain Python (the `.so`/`.pyd` files next to it are not used). On Windows use `windows\`
  and put the path in `.venv\Lib\site-packages\fairino_sdk.pth`.
* The `.pth` file lives inside `.venv/`, so it's gone after deleting `.venv`: re-run the `echo`.
* Run every command from the repo root (`GetAGrip/`), not from `~`.

---

## 3. The scripts

All three are in `scripts/`, share helpers from `fairino_check.py`, take `--ip` (default
`192.168.58.2`), and **only move after you type `yes`**. Without a moving flag they are read-only.

### `fairino_check.py`: status, fault reset, small test move
```bash
uv run python scripts/fairino_check.py                 # READ ONLY: mode, program, motion state, motors, e-stop, fault, joints, TCP
uv run python scripts/fairino_check.py --reset --manual  # clear resettable faults + back to manual mode (no motion)
uv run python scripts/fairino_check.py --move          # rotate joint 6 by ±10° and back (--degrees, --speed)
```

### `fairino_teach.py`: record poses and replay them (**the recommended way to program moves**)
```bash
uv run python scripts/fairino_teach.py record demo --drag   # hand-guide the arm; Enter = save pose, u = undo, q = finish
uv run python scripts/fairino_teach.py show demo            # READ ONLY: list poses + joint-limit check
uv run python scripts/fairino_teach.py play demo            # MoveJ through all poses in order
uv run python scripts/fairino_teach.py play demo --speed 30 --joint-speed 1.0 --loops 3
```
* Poses are stored as joint angles (degrees) in `poses/<name>.json` and **committed to git**, so
  the whole team can replay them. Edit the JSON by hand if you like.
* `record` only reads the robot. `--drag` turns hand-guiding (drag mode) on and off for you;
  without it, move the arm another way (web app jog / Drag button) and just press Enter.
  `--append` adds to an existing file instead of overwriting it.
* `play` refuses to move if any pose is within 2° of a joint soft limit, and it prints how big
  the first move is (from where the arm is *now* to pose 1).

### `fairino_fingers.py`: put the gripper fingers horizontal / vertical (turns joint 6 only)
```bash
uv run python scripts/fairino_fingers.py                # interactive: UP/DOWN arrow, h, v, d, s, c, :, q (see below)
uv run python scripts/fairino_fingers.py status         # READ ONLY: how much turn is needed for horizontal / vertical
uv run python scripts/fairino_fingers.py horizontal     # or: vertical | rotate -15 | calibrate
```
* **Arrow keys:** tap UP / DOWN = turn +2 / -2 deg (taps add up); **hold** = continuous turn at 30 deg/s
  until you let go (Fairino `StartJOG` on joint 6, with `max_dis` = distance to the J6 limit, so it can
  never run past it). After each hold it prints the measured speed and corrects the next one.
  `--step`, `--jog-speed`; hold detection uses your keyboard's key repeat (`--repeat-gap`, `--release`
  if your repeat rate is very slow). `:` lets you type a command such as `+12.5`. macOS/Linux terminals;
  on Windows (or with `--lines`) it falls back to typed commands + Enter.
* **`d` = drag (hand-guiding) on/off.** In drag mode, `h` / `v` briefly leave drag, turn joint 6 and go
  straight back into drag: drag the arm, let go, press `h`, drag on. Arrow keys leave drag mode (press
  `d` again). A true "gyro" (J6 held while J1-J5 are free) isn't possible through the SDK: drag mode is
  all joints or none. The first `d` warns about the payload: it is configured as 0 kg, so with a
  gripper mounted the arm can sag or drift; set the real mass first (`robot.set_payload`).
* Not yet tested on the real arm: whether the controller accepts `StartJOG` in automatic mode. If it
  refuses, the script retries once in manual mode and switches back afterwards.
* Only joint 6 turns, so the gripper tip stays where it is. Of the two solutions (180 deg apart) it
  takes the smallest turn that stays inside J6's limits.
* Meaning: gripper pointing **sideways** -> horizontal = finger line parallel to the table, vertical =
  finger line upright. Gripper pointing **down/up** (within 45 deg of vertical) -> horizontal = fingers
  side by side as seen from the robot, vertical = finger line pointing away from the base.
* **Calibrate once per gripper mount:** turn the fingers until they look horizontal, then `calibrate`
  (stores `finger_axis_deg` in `sim/fairino/calibration.json`). Until then it assumes the fingers lie
  along the tool X axis.
* Real robot: one `yes` at the start, and every turn over 30 deg asks again. Test it with `--sim --viewer`
  (the sim shows two coloured fingers on the tool).

### `fairino_lua.py`: run a Lua program stored on the controller
```bash
uv run python scripts/fairino_lua.py                         # READ ONLY: which program is loaded
uv run python scripts/fairino_lua.py --show test3.lua        # download to logs/lua/ and print it + its points
uv run python scripts/fairino_lua.py --run test3.lua         # load + run, wait until done
```
Works, but prefer `fairino_teach.py`: Lua programs use **named teach points** that live on the
controller and often can't be read back from code (see §6). `--run` refuses when it can't
check the points unless you add `--allow-unchecked-points`.

---

## 4. Speed

Two knobs, and they **multiply** (Fairino scales each move's speed by the global override):

| flag | meaning | default | range |
|---|---|---|---|
| `--speed` | global speed override, % (same as "Speed" in the web app) | 10 | 1–100 |
| `--joint-speed` (`play` only) | per-move joint speed, rad/s; airo turns it into % of 180°/s | 0.3 | up to 3.14 |

Effective ≈ `speed% × (joint_speed / 3.14)`. Examples:

| flags | ≈ % of max joint speed |
|---|---|
| defaults (`--speed 10 --joint-speed 0.3`) | ~1% (very slow, first tests) |
| `--speed 30 --joint-speed 1.0` | ~10% (comfortable for testing near people) |
| `--speed 100 --joint-speed 3.14` | 100% (~180°/s per joint: absolute max) |

The script prints a warning above ~10%. Raise speed only after a sequence has run cleanly slow.

---

## 5. What `--move` / `play` / `--run` do, in order

1. Read the state stream: `robot_mode`, `program_state`, `robot_state`, `rbtEnableState`,
   `EmergencyStop`, `main_code/sub_code`.
2. **Refuse** if: a program is running/paused, the robot is in drag mode or moving, the e-stop is
   pressed, a fault is active, a pose is out of limits, or the arm moved during a 1 s check
   (= someone else is moving it).
3. Ask for `yes`.
4. `SetSpeed(n)` → `Mode(0)` (automatic, only if not already) → `RobotEnable(1)` (only if off).
5. Move (airo `move_to_joint_configuration` = Fairino `MoveJ`), waiting for each move.
6. Always: `StopMotion()` on Ctrl+C/error, then `Mode(1)` (manual) **and verify it**. If the
   controller refuses (it does while a fault is active) you get a loud `!! WARNING` and the fix:
   `fairino_check.py --reset --manual`.

Mode values: `Mode(0)` = automatic, `Mode(1)` = manual. Code-driven motion needs automatic mode.

### Raw SDK from Python
```python
# in a script placed in scripts/ (so `fairino_check` is importable), run from the repo root
from fairino_check import connect                   # or: from airo_robots.manipulators.hardware.fairino import Fairino
with connect("192.168.58.2") as robot:              # connect() also hides the SDK's Chinese debug prints
    sdk = robot.robot                               # raw fairino.Robot.RPC object
    print(robot.get_joint_configuration())          # radians (airo converts units)
    print(sdk.robot_state_pkg.robot_mode)           # live state struct, see RobotStatePkg in Robot.py
```
airo API: `get_joint_configuration`, `get_tcp_pose` (4×4, metres), `move_to_joint_configuration`,
`move_linear_to_tcp_pose`, `move_to_tcp_pose`, `inverse_kinematics`, `forward_kinematics`,
`start_freedrive`/`stop_freedrive` (note: `stop_freedrive` switches to **automatic**), `set_payload`,
`set_tcp_offset`. Moves return an `AwaitableAction`: call `.wait(timeout=…)` and check it returned
`ACTION_STATUS_ENUM.SUCCEEDED` (a timeout does **not** raise).

---

## 6. Gotchas we hit (and what they mean)

| Symptom | Meaning / fix |
|---|---|
| Lots of Chinese text on every run | The SDK's own `print()` debug output ("connected", "CNDE config OK", "plaintext comms", "socket closed"). Harmless. Our scripts hide it; `FAIRINO_VERBOSE=1` shows it. |
| `Mode(0) automatic returned error code 123` | Not in Fairino's error table. Happened right after someone hand-guided the arm (likely still in drag mode). Our scripts now refuse in drag mode; after that, mode switching from code worked. |
| fault `(1, 17)` | Main 1 = command point error, sub 17 = **"PTP joint command over limit"** (resettable). A target point is outside the joint soft limits or invalid. Clear with `--reset --manual`. |
| `GetActualJointPosRadian returned error code 14` | 14 = "interface execution failed": the controller refuses requests while a fault is active. Reset the fault first. |
| `GetRobotTeachingPoint` → error 143 | 143 = "teaching point information does not exist". |
| `Fault -506: Method 'GetLuaListPrepare' not defined` | SDK V2.3.2 is newer than the controller; listing programs isn't supported. Other calls work. |
| `test3.lua` "runs" but nothing moves | Its points `test1..test8` were never saved: the exported program (`program_test3/test3/web_point.db`) has an **empty** `points` table. Use `fairino_teach.py` instead. |
| Robot left in automatic mode after an error | Old script bug, fixed: `Mode(1)` is now verified. Fix by hand with `fairino_check.py --reset --manual`. |
| Arm pose changed between two runs | Someone else moved it (hand-guiding or another team's program). Find out before moving. |

Lookup tables: SDK return codes <https://fairino-doc-en.readthedocs.io/latest/SDKManual/errcode.html>,
controller fault codes (main/sub) <https://fairino-doc-en.readthedocs.io/latest/CobotsManual/appendix.html>.

Joint soft limits read from this controller (deg): J1 ±175, J2 −265..85, J3 ±150, J4 −265..85,
J5 ±175, J6 ±175.

---

## 7. Safety rules (agreed in the team)

* One person drives the robot at a time; someone else holds the **e-stop**. Say out loud before moving.
* Ask the organizers before driving it from code; it's a shared robot. Never press ▶ in the web
  app unless you know which program is loaded (another team's `bobbyfetch.lua` was loaded).
* New poses: first `play` at default speed. Speed up afterwards.
* **Payload is configured as 0 kg.** With a gripper mounted, set the real mass
  (`robot.set_payload(mass_kg, cog_m)`) or drag mode sags and collision detection is less reliable.
* After you're done: `fairino_check.py` should show `mode: manual`, `fault code: (0, 0)`.

---

## 8. Simulator: the same scripts on a simulated Fairino FR3 (`--sim`)

Every `fairino_*.py` script takes `--sim` (and `--viewer` to watch it in MuJoCo). The real airo
`Fairino` driver then talks to `sim/fairino/fake_sdk.py` instead of the robot, so the code path,
units, pre-move checks and output are the same as on the real arm. In sim the `yes` prompt is
auto-confirmed.

```bash
uv run python scripts/fetch_assets.py                                   # once, with internet: downloads the FR3 model
uv run python scripts/fairino_check.py --sim --move --viewer
uv run python scripts/fairino_teach.py play demo --sim --viewer --speed 30 --joint-speed 1.0
```

| part | what it is | how accurate (and how we know) |
|---|---|---|
| Model | FAIRINO's own `fairino3_v6.urdf` + meshes (github FAIR-INNOVATION/frcobot_ros2, pinned commit). Not committed (no license): cached in `~/.cache/getagrip/` | joint limits identical to the controller's; flange 100 mm + tool 210 mm |
| Kinematics | `sim/fairino/model.py`, calibrated by `sim/fairino/calibration.json` | **validated on the real arm: 304 controller FK samples, mean 0.31 mm / max 0.41 mm, orientation max 0.003 deg** (`reference/real_20261203-142348.json`) |
| MoveJ timing | `sim/fairino/planner.py`: synchronous trapezoid, `vel% × SetSpeed%` | defaults are guesses until fitted from a real `--log` (below) |
| Controller behaviour | `sim/fairino/fake_sdk.py`: modes, enable, speed, state stream, faults `(1,17)` / 14 / 123 as observed | no Lua, teach points, ServoJ, force sensing, hand guiding, collision detection |

The arm is moved **kinematically** (it follows the planned path exactly, like the controller's
tracking); objects added to the scene still collide with it.

### Calibrating the sim against the real arm (do this whenever you have the arm)

```bash
# 1. kinematics: read-only, nothing moves (~10 s). The controller computes FK for ~300 joint sets.
uv run python scripts/fairino_capture.py
uv run python scripts/fairino_compare.py fk sim/fairino/reference/real_<ts>.json          # how good is it?
uv run python scripts/fairino_compare.py fk sim/fairino/reference/real_<ts>.json --fit    # fit + save calibration

# 2. timing: the arm MOVES (same safety as `play`). Log at 3 speeds so the speed scaling is identifiable.
for s in 10 30 60; do uv run python scripts/fairino_teach.py play demo --log --speed $s --joint-speed 1.0; done
uv run python scripts/fairino_compare.py traj sim/fairino/reference/traj_real_demo_*.json          # compare
uv run python scripts/fairino_compare.py traj sim/fairino/reference/traj_real_demo_*.json --fit    # fit + save

# 3. side by side: the same poses in sim, logged the same way
uv run python scripts/fairino_teach.py play demo --sim --log --speed 30 --joint-speed 1.0
```
`fk` reports position error (mm) and orientation error (deg) over all samples; `traj` reports per move
the real vs sim duration and the joint-path RMS. Commit the `reference/*.json` captures and
`calibration.json` so the whole team gets the calibrated sim.

## 9. Not done yet

* `--backend fairino` in `robot/factory.py`, so `pick_place.py` and the other demos can use this arm
  (wrap `airo_robots...Fairino` behind the existing `Robot` API, keep `--dry-run` and the `yes` prompt).
* Halberd gripper over BLE: `uv` already installs `airo-robots[halberd]`; see airo-mono's
  `airo-robots/airo_robots/grippers/hardware/halberd_ble.md`.
* The Fairino sim (`sim/fairino/`) is separate from the Franka scene in `sim/scene.py`: no Halberd gripper or
  test objects on it yet, and `tasks/` / `pick_place.py` don't use it yet.
