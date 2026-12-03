# Get a Grip: FR3 gripper hackathon toolkit

> ⚠ **The venue robot turned out to be a Fairino FR3, not a Franka FR3.** To drive the real arm
> (network setup, SDK install, record & replay poses, speed, error codes) see
> **[docs/FAIRINO.md](docs/FAIRINO.md)**. The Franka parts below (`pylibfranka`, `--backend real`)
> don't apply to it.

A general toolkit for the Dwengo "Get a Grip" challenge (Franka Research 3 + Franka Hand).
Simulate the FR3 in MuJoCo, design parametric fingertips in CadQuery, test them in sim,
and run the same demo scripts on the real robot via `pylibfranka`. No ROS, Docker or WSL.

```
sim/          MuJoCo scene (FR3 + Franka Hand + table + objects), batch evaluation
  fairino/    simulated FAIRINO FR3 (the venue arm) + fake controller: fairino_*.py --sim  -> sim/fairino/README.md
robot/        ONE Robot API: SimBackend + RealBackend (pylibfranka), IK, trajectories, safety
tasks/        backend-agnostic behaviours (pick_and_place)
cad/          parametric fingertips (CadQuery) -> cad/out/*.stl   ⚠ mount dims = placeholders
vision/       cameras, colour detection, ArUco table calibration, grasp from detection
firmware/     Halberd gripper-wrist firmware (PlatformIO, nRF52840, BLE)  -> docs/HALBERD.md
              Python finger control: robot/halberd_gripper.py (HalberdFingers)
experiments/  trial logger (CSV) + comparison table/heatmap
scripts/      everything you run (cross-platform entry points)
tests/        pytest (incl. a fake pylibfranka that checks motion continuity)
docs/         WORKFLOW.md (network, robot laptop, backups), PRINTING.md (Cura), HALBERD.md (gripper wrist)
```

## Install (< 2 min, once, WITH internet)

| | macOS (Apple Silicon) | Windows 10/11 (PowerShell) | Ubuntu |
|---|---|---|---|
| uv | `brew install uv` or `curl -LsSf https://astral.sh/uv/install.sh \| sh` | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| repo | `git clone <url> GetAGrip && cd GetAGrip` | same | same |
| deps | `uv sync --extra sim-extra` | same | same; **robot laptop:** `uv sync --extra robot --extra sim-extra` |
| models | `uv run python scripts/fetch_assets.py` | same | same |
| check | `uv run pytest` (~20 s) | same | same |
| Halberd | `uv run pio run -d firmware/halberd` (first build downloads the toolchain) | same | same + udev rule, see [docs/HALBERD.md](docs/HALBERD.md) |

uv installs Python 3.12 and the exact versions pinned in `uv.lock` for all three OSes.
`fetch_assets.py` caches the Menagerie models in `~/.cache/robot_descriptions`. Run it at
home, because the team router has no internet.

> ⚠ `uv sync` **removes** extras you don't list. Always pass the extras you need
> (`--extra robot`, `--extra sim-extra`, `--extra realsense`, `--extra detector`), or `--all-extras`.

**Fallback without uv** (plain venv + pip, Python 3.11–3.13):
```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # pinned, exported from uv.lock
pip install -e . --no-deps
pip install pylibfranka              # robot laptop only (Linux x86_64)
pip install platformio               # Halberd firmware builds
```
(Regenerate with `uv export --no-hashes --no-dev --no-emit-project -o requirements.txt`.)

**OS notes**
* **macOS:** the MuJoCo viewer needs `mjpython`. Scripts called with `--viewer` re-launch
  themselves under `mjpython` automatically. Manual: `uv run mjpython scripts/xyz.py --viewer`.
  Webcam: allow camera access for Terminal / VS Code in System Settings → Privacy.
* **Windows:** everything works except the real robot. If `uv` is not found, open a new terminal.
* **Linux without a display (SSH):** headless rendering needs `export MUJOCO_GL=egl`
  (or `osmesa`). The viewer needs a desktop session.

## The 10 commands to know

```bash
uv run python scripts/pick_place.py --object cube --viewer          # sim demo (any OS)
uv run python scripts/evaluate.py --trials 10                       # batch sim grasp test -> logs/sim_trials.csv
uv run python scripts/export_cad.py                                 # fingertips -> cad/out/*.stl
uv run python scripts/evaluate.py --fingertips stock,cad/out/vgroove.stl --objects cylinder,sphere
uv run python scripts/compare_results.py logs/sim_trials.csv        # table + heatmap for the pitch
uv run python scripts/vision_demo.py --execute                      # camera -> grasp -> pick (sim)
uv run python scripts/robot_check.py --robot-ip 172.16.0.2          # robot laptop ready?
uv run python scripts/gripper_test.py --backend real --dry-run      # real gripper, no motion
uv run python scripts/pick_place.py --backend real --dry-run --x 0.5 --y 0 --width 0.05 --height 0.05
uv run pytest
uv run python scripts/halberd_check.py --name MEGAGRIPPER              # Halberd gripper over BLE
uv run pio run -d firmware/halberd -t upload                        # flash Halberd firmware (USB)
```
macOS/Linux: `make setup | test | demo | eval | cad | vision | compare | check | firmware | flash | halberd`.

Every script has `--help`. Every robot script takes
`--backend sim|real --robot-ip IP --no-rt --dry-run --yes --speed F --viewer`.

## When the task is announced: do this

1. **Read the rules for: objects, scoring, time limits, allowed modifications** (fingertips only?
   whole gripper? camera allowed?). Write them in `docs/TASK.md`.
2. **Split up** (suggested): ① robot laptop + `robot_check.py` + Desk/FCI, ② fingertip CAD +
   printing, ③ sim objects + evaluation, ④ task logic / vision.
3. **Model the real objects in sim**: add presets to `sim/objects.py` (size, mass, friction guess).
   Run `scripts/evaluate.py --objects <yours>` with the stock fingers to get a baseline.
4. **Measure the Franka Hand mount on day 1** (calipers / official CAD) → `cad/mount_config.py`,
   set `VERIFIED = True`, print `mount_test.stl` and check the fit **before** printing tips.
5. **Pick 2–3 fingertip ideas**, export variants with `--sweep`, compare in sim
   (`evaluate.py --fingertips ... --decompose`), print the best 1–2 and test on the real robot.
6. **Real robot ladder**: `robot_check.py` → `gripper_test.py --dry-run` → `gripper_test.py` →
   `pick_place.py --dry-run` → `pick_place.py --speed 0.1` → faster. Log each real trial:
   `pick_place.py --backend real ... --log logs/real_trials.csv --ask-result --fingertip-name vgroove_v2`.
7. **If the task is not pick-and-place**, write a new file in `tasks/` using only the `Robot`
   API (below). It runs in sim and on the robot unchanged.
8. **Pitch**: `compare_results.py logs/real_trials.csv --backend real` + sim heatmap + photos.

## The Robot API (same for sim and real)

```python
from robot.factory import add_robot_args, make_robot      # or SimBackend / RealBackend directly
from robot.transforms import top_down_quat

with make_robot(args) as robot:                            # args from add_robot_args(parser)
    robot.move_home()
    robot.gripper_open()
    robot.move_to_pose([0.5, 0.0, 0.15], top_down_quat(yaw=0.0))   # joint-space, smooth
    robot.move_to_pose([0.5, 0.0, 0.03], linear=True)              # straight line (approach/lift)
    ok = robot.gripper_grasp(width=0.05, speed=0.05, force=20, epsilon_inner=0.01, epsilon_outer=0.01)
    robot.move_joints([0, 0, 0, -1.57, 0, 1.57, -0.785])
    st = robot.get_state()      # q, tcp_pos, tcp_quat, gripper_width, gripper_is_grasped
```
Frames & units: robot base frame, metres, radians, quaternions (w, x, y, z), TCP = Franka Hand
TCP (0.1034 m from the flange). `top_down_quat(yaw)`: fingers close along direction `yaw`.
Every target passes `SafetyLimits` (workspace box, max force/speed): **set it for the venue table**.

**Real backend safety:** default speed 10 % of the joint limits, grasp force ≤ 70 N, `--dry-run`
plans and prints but never commands, the first real motion asks you to type `yes`, libfranka
reflexes run `automatic_error_recovery()` and raise (no automatic retry), Ctrl+C stops the robot.
`--no-rt` = `RealtimeConfig.kIgnore` (any Ubuntu laptop, **less stable**).
Adding a ROS 2 (`franka_ros2`) backend if required: see `docs/WORKFLOW.md` §5. It is one new file.

## Simulation notes (read before trusting numbers)

* **Two sims.** `sim/scene.py` (below) is the **Franka** FR3 + Franka Hand. The venue arm is a
  **Fairino** FR3: its sim is `sim/fairino/`, used by `scripts/fairino_*.py --sim [--viewer]`
  (FAIRINO's URDF, kinematics within ~1 mm of the real controller, timing calibrated from real logs).
  See [docs/FAIRINO.md](docs/FAIRINO.md) section 8 and [sim/fairino/README.md](sim/fairino/README.md).
* Model: Menagerie **`franka_fr3`** (FR3 arm, no hand) + Menagerie **Franka Hand**
  (`franka_emika_panda/hand.xml`) attached at the flange with −45° (as on the real robot).
* Fingertips from `cad/out/*.stl` replace the stock finger collision geometry
  (`--fingertip` / `--fingertips`). The STL frame: origin = gripping-face centre, −Y = face normal.
* ⚠ **Simulated contact and friction on printed parts are a rough approximation.** Friction values
  are guesses (PLA ≈ 0.3, TPU ≈ 0.9: try `--tip-friction`). Compliance (TPU, fin-ray bending) is
  NOT simulated. Without `--decompose` meshes collide as their convex hull (grooves filled in).
  Use sim to compare *geometry*, catch reach/collision problems and tune the task. Choose the
  final design on the real robot.
* Finger–object friction = √(μ_finger · μ_object), set by explicit contact pairs.
* Gripper: `gripper_grasp` closes until stall, then holds a constant force (like the Franka Hand).
  Printed tips change the width the gripper reports: see `GraspParams.width_offset`.

## Vision calibration (real camera)

1. `uv run python scripts/make_marker_sheet.py` → print `vision/markers_A4.pdf` at **100 %**, check the 100 mm bar.
2. Tape it flat on the table, **top edge pointing away from the robot**; measure where the sheet
   centre cross is in the robot base frame (or use `--touch`).
3. `uv run python scripts/calibrate_camera.py --camera 0 --sheet-origin 0.5 0.0 --sheet-yaw -90`
   → `vision/calib/table.json` (RMS should be < 3 mm; check `vision/calib/table_check.png`).
4. `uv run python scripts/vision_demo.py --backend real --camera 0 --object-height 0.05 --dry-run --execute`.

Colour ranges live in `vision/detect.py`. A learned detector plugs in via
`vision/learned.py` (`uv sync --extra detector`, needs internet for weights).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `import cv2` broken / no `cv2.aruco` | `uv sync --reinstall-package opencv-contrib-python` (clash with `opencv-python` from the detector extra) |
| `pylibfranka is not installed` | expected off the robot laptop; on it: `uv sync --extra robot` |
| `IncompatibleVersionException` | pylibfranka version ≠ robot system version, see `docs/WORKFLOW.md` §1.1 |
| `RealtimeException` / `communication_constraints_violation` | RT kernel, or `--no-rt` + lower `--speed`; never Wi-Fi to the robot |
| Viewer error on macOS | run through the script (auto mjpython) or `uv run mjpython ...` |
| `IKError` | target out of reach or bad orientation. Check x/y/z, `SafetyLimits` |
| Robot in reflex (red lights) | `automatic_error_recovery()` runs automatically; else Desk |
