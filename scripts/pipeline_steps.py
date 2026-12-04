"""Bring up the whole table pipeline one layer at a time at the robot, and see where it breaks.

Read-only steps (safe, run them in order; `all` runs them in order and stops at the first FAIL):
    uv run python scripts/pipeline_steps.py net      # laptop <-> arm network
    uv run python scripts/pipeline_steps.py arm      # Fairino status, faults, mode (no motion)
    uv run python scripts/pipeline_steps.py bus      # IPC broker + perception_node + gripper_node alive?
    uv run python scripts/pipeline_steps.py vision   # one object scan -> table + sanity checks -> logs/objects.json
    uv run python scripts/pipeline_steps.py plan     # IK/reach check of every seen object -> its target (no motion)
    uv run python scripts/pipeline_steps.py all

Steps that MOVE something (each asks first):
    uv run python scripts/pipeline_steps.py gripper  # open / half / open the fingers
    uv run python scripts/pipeline_steps.py grasp --object paper_plate   # one pick from logs/objects.json, 20 mm hover
    uv run python scripts/pipeline_steps.py demo     # full table demo on the bus nodes, 20 mm hover

Before `bus`/`vision`: in two other terminals `make perception-node` and `make gripper-node`.
Without the perception node, `vision --camera zed` opens the camera in this process instead.
"""

from __future__ import annotations

try:
    import _common  # noqa: F401
except ImportError:
    from scripts import _common  # noqa: F401

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = _common.REPO_ROOT
OBJECTS_JSON = REPO / "logs" / "objects.json"
PY = [sys.executable]
GREEN, RED, YELLOW, END = "\033[32m", "\033[31m", "\033[33m", "\033[0m"


class StepFailed(RuntimeError):
    pass


def ok(msg: str) -> None:
    print(f"  {GREEN}OK{END}   {msg}")


def warn(msg: str) -> None:
    print(f"  {YELLOW}WARN{END} {msg}")


def fail(msg: str, fix: str = "") -> None:
    print(f"  {RED}FAIL{END} {msg}" + (f"\n       fix: {fix}" if fix else ""))
    raise StepFailed(msg)


def ask(prompt: str) -> bool:
    return input(f"{prompt} Type 'yes': ").strip().lower() == "yes"


def run(cmd: list[str]) -> int:
    print("  $", " ".join(cmd))
    return subprocess.call(cmd, cwd=REPO)


# ---------------------------------------------------------------- read-only steps
def step_net(a) -> None:
    out = subprocess.run(["ip", "-4", "-br", "addr"], capture_output=True, text=True).stdout
    prefix = ".".join(a.ip.split(".")[:3]) + "."
    mine = [ln.split()[0] + " " + ln.split()[2] for ln in out.splitlines() if prefix in ln]
    if not mine:
        fail(f"no interface on {prefix}0/24", f"sudo ip addr add {prefix}10/24 dev <eth>   (docs/FAIRINO.md)")
    ok("laptop on arm subnet: " + ", ".join(mine))
    if subprocess.call(["ping", "-c1", "-W1", a.ip], stdout=subprocess.DEVNULL) != 0:
        fail(f"arm {a.ip} does not answer ping", "cable / controller powered / IP in docs/FAIRINO.md")
    ok(f"arm {a.ip} answers ping")


def step_arm(a) -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    from fairino_check import connect, print_status, problems_before_moving, read_status

    with connect(a.ip, a.sim, False) as robot:
        st = read_status(robot.robot)
        print_status(st)
        T = np.asarray(robot.get_tcp_pose(), dtype=float)
        ok(f"TCP at x={T[0, 3]:+.3f} y={T[1, 3]:+.3f} z={T[2, 3]:+.3f} m")
        probs = problems_before_moving(st)
        if probs:
            fail("; ".join(probs), "uv run python scripts/fairino_check.py --reset --manual")
        ok("no faults, ready to move")


def step_bus(a) -> None:
    from ipc.bus import connect_bus

    try:
        bus = connect_bus(None, name="pipeline-steps", auto_start=False, connect_timeout=0.5)
    except Exception as exc:
        fail(f"no IPC broker on 127.0.0.1:7667 ({exc})", "make perception-node   (2nd terminal: make gripper-node)")
    with bus:
        svcs = bus.info(timeout=1.0).get("services", {})
        ok(f"broker up, services: {sorted(svcs) or 'none'}")
        bad = False
        if "vision/scan_objects" in svcs:
            ok("perception_node registered")
            hands = bus.get_latest("vision/hands")
            ok(f"vision/hands latched: {'yes' if hands is not None else 'not yet (no frame?)'}")
        else:
            warn("perception_node NOT running  -> make perception-node")
            bad = True
        if "gripper/cmd" in svcs:
            g = bus.get_latest("gripper/state") or {}
            line = f"L={g.get('left', '?')}% R={g.get('right', '?')}% connected={g.get('connected', '?')}"
            (ok if g.get("connected", True) else warn)("gripper_node: " + line)
        else:
            warn("gripper_node NOT running  -> make gripper-node")
            bad = True
        if bad:
            fail("bus nodes missing (see above)")


def _scan(a) -> list:
    if a.camera:
        from vision.api import ObjectLocator

        print(f"  opening camera {a.camera} in-process (slow first time: YOLOE load)...")
        with ObjectLocator(a.camera, frames=a.frames) as loc:
            return loc.get_objects(frames=a.frames)
    from ipc.bus import connect_bus
    from tasks.perception_client import BusPerceptionClient

    with connect_bus(None, name="pipeline-steps", auto_start=False, connect_timeout=0.5) as bus:
        t0 = time.time()
        objs = BusPerceptionClient(bus, frames=a.frames).get_objects(frames=a.frames)
        print(f"  scan took {time.time() - t0:.1f} s")
        return objs


def step_vision(a) -> None:
    from tasks.hard_code_per_object import canonical_label
    from vision.api import save_json
    from vision.calibration import DEFAULT_CALIB, TableCalibration

    if not Path(DEFAULT_CALIB).exists():
        fail(f"{DEFAULT_CALIB} missing", "uv run python scripts/calibrate_camera.py --camera zed")
    calib_z = float(TableCalibration.load(DEFAULT_CALIB).table_z)
    ok(f"camera calibration {Path(DEFAULT_CALIB).name}: table_z={calib_z:+.4f} m")
    print("  (arm parked out of the camera view?)")
    try:
        objs = _scan(a)
    except Exception as exc:
        fail(f"scan failed: {exc}", "is perception_node up? (step bus)  or pass --camera zed")
    if not objs:
        fail("0 objects seen", "objects on the table? lighting? try --conf in perception node; look at its HUD window")
    print(f"\n  {'label':16s} {'conf':>5s} {'x':>7s} {'y':>7s} {'z':>7s} {'yaw°':>6s} {'LxWxH mm':>16s} {'depth':>5s}  age")
    for o in objs:
        x, y, z = o.position
        yaw = "  —  " if o.yaw is None else f"{np.degrees(o.yaw):+6.1f}"
        sz = "x".join(f"{v * 1000:.0f}" for v in o.size)
        rl = f" (model said {o.model_label})" if o.relabelled else ""
        print(f"  {o.label:16s} {o.confidence:5.2f} {x:+7.3f} {y:+7.3f} {z:+7.3f} {yaw:>6s} {sz:>16s}"
              f" {o.depth_coverage:5.0%}  {o.age:.1f}s{rl}")
    print()
    labels = [canonical_label(o.label) for o in objs]
    dups = {lb for lb in labels if labels.count(lb) > 1}
    if dups:
        warn(f"seen more than once: {sorted(dups)} (the demo takes the closest one)")
    for want in ("onderleggertje", "paper_plate", "paper_napkin", "coffee_cup"):
        if want not in labels:
            warn(f"{want} not seen")
    for o in objs:
        x, y, _ = o.position
        r = float(np.hypot(x, y))
        if abs(o.table_z - calib_z) > 0.01:
            warn(f"{o.label}: table_z {o.table_z:+.3f} vs calib {calib_z:+.3f} (>10 mm off)")
        if not 0.2 < r < 0.85:
            warn(f"{o.label}: {r:.2f} m from the base: outside the usual reach (0.2..0.85 m) -> calibration?")
        if o.depth_coverage < 0.5:
            warn(f"{o.label}: only {o.depth_coverage:.0%} valid depth -> height/position unsure")
    path = save_json(objs, OBJECTS_JSON)
    ok(f"{len(objs)} object(s), saved to {path.relative_to(REPO)}")
    print("  CHECK BY EYE: put the TCP tip on one object (drag mode) and compare with `arm` step x/y.")


def step_plan(a) -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    from fairino_check import connect
    from tasks.hard_code_per_object import ScrapeGraspConfig, canonical_label
    from tasks.motion_executor import ObjectPose, _resolve_reachable_grasp_plan
    from tasks.table_demo import PLATE_ON_ONDERLEGGER_Z_M, TABLE_SETTING_TARGETS
    from vision.api import load_json

    if not OBJECTS_JSON.exists():
        fail(f"{OBJECTS_JSON.relative_to(REPO)} missing", "run the vision step first")
    objs = load_json(OBJECTS_JSON)
    from dataclasses import replace

    from tasks.collision_planner import obstacles_from_poses

    cfg = ScrapeGraspConfig(surface_z_offset_m=a.hover_mm / 1000.0)
    cup_cfg = replace(cfg, lift_height_m=a.lift_mm / 1000.0) if a.lift_mm is not None else cfg  # high lift: cup only
    all_poses = {}
    for o in objs:
        c_lbl = canonical_label(o.label)
        if c_lbl not in all_poses:
            all_poses[c_lbl] = ObjectPose(float(o.position[0]), float(o.position[1]), o.yaw)
    n_bad = 0
    with connect(a.ip, a.sim, False) as robot:
        arm_xy = np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
        for o in objs:
            lbl = canonical_label(o.label)
            if lbl not in TABLE_SETTING_TARGETS:
                warn(f"{lbl}: not part of the table demo, skipped (lid: test_grasp_flow.py --flow lid2)")
                continue
            src = ObjectPose(float(o.position[0]), float(o.position[1]), o.yaw)
            dst = TABLE_SETTING_TARGETS.get(lbl)
            obs = obstacles_from_poses(all_poses, exclude_label=lbl)
            try:
                _resolve_reachable_grasp_plan(
                    robot, lbl, src, float(o.table_z), arm_xy=arm_xy, stack_z_m=0.0, to_pose=dst,
                    place_stack_z_m=PLATE_ON_ONDERLEGGER_Z_M if lbl == "paper_plate" else 0.0,
                    cfg=cup_cfg if lbl == "coffee_cup" else cfg,
                    obstacles=obs,
                )
                ok(f"{lbl:16s} ({src.x:+.2f},{src.y:+.2f}) -> ({dst.x:+.2f},{dst.y:+.2f})")
            except Exception as exc:
                n_bad += 1
                print(f"  {RED}FAIL{END} {lbl:16s} ({src.x:+.2f},{src.y:+.2f}): {exc}")
    if n_bad:
        fail(f"{n_bad} object(s) unreachable", "move them closer to the arm / check calibration (vision step)")


# ---------------------------------------------------------------- motion steps
def step_gripper(a) -> None:
    from robot.gripper_node import connect_gripper

    g = connect_gripper(a.gripper_name, sim=a.sim)
    try:
        ok(f"connected ({type(g).__name__}): L={g.left:.0f}% R={g.right:.0f}%")
        if not ask("Fingers will move: open -> 50% -> open. Hands clear?"):
            return
        for name, pct in (("open", 0), ("half", 50), ("open", 0)):
            t0 = time.time()
            g.set_both(pct, pct, wait=True)
            ok(f"{name:5s} -> L={g.left:.0f}% R={g.right:.0f}% ({time.time() - t0:.2f} s)")
    finally:
        g.disconnect()


FLOW_OF = {"coffee_cup": "cup", "paper_plate": "scrape", "onderleggertje": "scrape", "paper_napkin": "scrape"}
DUTCH = {"paper_plate": "bord", "onderleggertje": "onderlegger", "paper_napkin": "serviette"}


def step_grasp(a) -> None:
    from tasks.hard_code_per_object import canonical_label

    lbl = canonical_label(a.object)
    if a.last_scan:  # old behaviour: reuse logs/objects.json (stale if anything moved since)
        if not OBJECTS_JSON.exists():
            fail("no logs/objects.json", "run the vision step first")
        src = ["--from-json", str(OBJECTS_JSON)]
    else:  # fresh scan from perception_node right before planning
        print("  fresh scan via perception_node: the arm must be OUT of the camera view now")
        src = ["--bus"]
    cmd = PY + ["scripts/test_grasp_flow.py", "--flow", FLOW_OF[lbl], *src,
                "--hover-mm", str(a.hover_mm), "--speed", str(a.speed), "--ip", a.ip]
    if lbl in DUTCH:
        cmd += ["--object", DUTCH[lbl]]
    if a.inset_mm is not None:
        cmd += ["--inset-mm", str(a.inset_mm)]
    if a.lift_mm is not None:
        cmd += ["--lift-mm", str(a.lift_mm)]
    if a.sim:
        cmd += ["--sim"]
    if run(cmd) != 0:
        fail("grasp flow exited with an error (see above)")


def step_demo(a) -> None:
    cmd = PY + ["-m", "tasks.table_demo", "--bus", "--hover-mm", str(a.hover_mm), "--speed", str(a.speed),
                "--ip", a.ip]
    if a.dry_run:
        cmd += ["--dry-run"]
    if a.sim:
        cmd += ["--sim"]
    if run(cmd) != 0:
        fail("table demo exited with an error (see above)")


READ_ONLY = {"net": step_net, "arm": step_arm, "bus": step_bus, "vision": step_vision, "plan": step_plan}
MOVING = {"gripper": step_gripper, "grasp": step_grasp, "demo": step_demo}


def _quiet_ik_warnings() -> None:
    """The planner tries many approach angles; every miss logs an airo IK WARNING. Keep only errors."""
    try:
        from loguru import logger

        logger.remove()
        logger.add(sys.stderr, level="ERROR")
    except Exception:
        pass


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=[*READ_ONLY, *MOVING, "all"])
    p.add_argument("--ip", default="192.168.58.2")
    p.add_argument("--sim", action="store_true", help="simulated arm / gripper")
    p.add_argument("--camera", default=None, help="vision: open this camera in-process instead of the bus node")
    p.add_argument("--frames", type=int, default=3)
    p.add_argument("--object", default="paper_plate", help="grasp: which label from logs/objects.json")
    p.add_argument("--hover-mm", type=float, default=20.0, help="grasp/demo/plan: stay this high above the table")
    p.add_argument("--inset-mm", type=float, default=None, help="grasp: fixed finger this far inside the border (default 40)")
    p.add_argument("--lift-mm", type=float, default=None,
                   help="grasp: lift after grabbing, before release (default 100); plan: applied to the cup only")
    p.add_argument("--speed", type=int, default=50, help="grasp/demo: Fairino global speed %% (default 50)")
    p.add_argument("--dry-run", action="store_true", help="demo: plan only, no motion")
    p.add_argument("--last-scan", action="store_true",
                   help="grasp: reuse logs/objects.json instead of a fresh scan (stale if objects moved)")
    p.add_argument("--gripper-name", default="MEGAGRIPPER")
    a = p.parse_args()

    _quiet_ik_warnings()
    steps = list(READ_ONLY) if a.step == "all" else [a.step]
    for name in steps:
        print(f"\n=== {name} ===")
        try:
            {**READ_ONLY, **MOVING}[name](a)
        except StepFailed:
            print(f"\nStopped at step '{name}'. Fix it, then: uv run python scripts/pipeline_steps.py {name}")
            sys.exit(1)
    if a.step == "all":
        print("\nAll read-only steps pass. Next: gripper -> grasp --object <label> -> demo")


if __name__ == "__main__":
    main()
