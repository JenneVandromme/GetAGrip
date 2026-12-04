"""Record arm positions and replay them, all from Python (no Lua, no web teach points).

    uv run python scripts/fairino_teach.py record demo           # record poses into poses/demo.json
    uv run python scripts/fairino_teach.py record demo --drag    # same, with hand-guiding (drag) switched on
    uv run python scripts/fairino_teach.py show demo             # print the poses + limit check (read only)
    uv run python scripts/fairino_teach.py play demo             # move through them (asks "yes" first)

record: put the arm where you want it (hand-guide it, or jog it), press Enter to save the current joint
        angles, repeat, type q + Enter to finish. Recording only READS the robot. With --drag the script
        turns drag mode on for you and off again at the end. Drag mode only works well if the payload
        (gripper mass) is configured correctly; otherwise the arm can sag. Hold the arm while it's on.

play:   same safety checks as fairino_check.py, plus every pose is checked against the controller's
        joint soft limits (with a margin). Then: SetSpeed -> automatic mode -> enable -> MoveJ to each pose
        in order -> manual mode. Ctrl+C stops. The FIRST move goes from wherever the arm is now to pose 1.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from airo_robots.awaitable_action import ACTION_STATUS_ENUM
from fairino_check import (add_target_args, confirm, DEFAULT_IP, connect, print_status, problems_before_moving, read_status, set_manual)

POSES_DIR = Path(__file__).resolve().parents[1] / "poses"
LIMIT_MARGIN_DEG = 2.0


def pose_file(name: str) -> Path:
    return POSES_DIR / (name if name.endswith(".json") else f"{name}.json")


def soft_limits(sdk) -> list[tuple[float, float]] | None:
    err, lim = sdk.GetJointSoftLimitDeg()
    if err != 0 or not lim:
        return None
    v = [float(x) for x in lim]
    return [(v[2 * i], v[2 * i + 1]) for i in range(6)]


def limit_problems(joints_deg, limits) -> list[str]:
    return [f"J{i + 1} {j:.1f} not within {lo + LIMIT_MARGIN_DEG:.0f}..{hi - LIMIT_MARGIN_DEG:.0f}"
            for i, (j, (lo, hi)) in enumerate(zip(joints_deg, limits))
            if not lo + LIMIT_MARGIN_DEG <= j <= hi - LIMIT_MARGIN_DEG]


def print_poses(poses, limits) -> bool:
    ok = True
    print(f"{'#':>3} {'J1':>7} {'J2':>7} {'J3':>7} {'J4':>7} {'J5':>7} {'J6':>7}  problem")
    for i, q in enumerate(poses, 1):
        bad = limit_problems(q, limits) if limits else []
        ok = ok and not bad
        print(f"{i:>3} " + " ".join(f"{j:7.1f}" for j in q) + ("  <-- " + "; ".join(bad) if bad else ""))
    if not limits:
        print("(could not read joint limits from the controller)")
        ok = False
    return ok


def cmd_record(robot, sdk, args) -> None:
    path = pose_file(args.name)
    poses: list[list[float]] = json.loads(path.read_text())["joints_deg"] if path.exists() and args.append else []
    if path.exists() and not args.append:
        print(f"{path} exists: it will be OVERWRITTEN when you finish (use --append to add to it).")
    if args.drag:
        st = read_status(sdk)
        if st["fault"] != (0, 0):
            raise SystemExit(f"Controller fault {st['fault']}: clear it first (fairino_check.py --reset --manual).")
        print("Turning drag mode ON. Hold the arm: it can sag if the payload isn't configured.")
        if not confirm(args):
            return
        if sdk.Mode(1) != 0 or sdk.DragTeachSwitch(1) != 0:
            raise SystemExit("Could not enable drag mode.")
    try:
        print("\nMove the arm, then: Enter = save pose, u = undo last, q = finish.")
        while True:
            key = input(f"[{len(poses)} saved] > ").strip().lower()
            if key == "q":
                break
            if key == "u":
                if poses:
                    poses.pop()
                    print("removed last pose")
                continue
            q = np.round(np.degrees(robot.get_joint_configuration()), 2).tolist()
            poses.append(q)
            xyz = np.round(robot.get_tcp_pose()[:3, 3] * 1000, 1)
            print(f"saved pose {len(poses)}: {q}  TCP xyz [mm] {xyz.tolist()} (z up: bigger z = higher)")
    finally:
        if args.drag:
            sdk.DragTeachSwitch(0)
            print("Drag mode OFF.")
            set_manual(sdk)
    if not poses:
        print("No poses recorded, nothing saved.")
        return
    POSES_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps({"joints_deg": poses, "recorded": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    print(f"\nSaved {len(poses)} poses to {path}")
    print_poses(poses, soft_limits(sdk))


def cmd_show(sdk, args) -> list[list[float]] | None:
    path = pose_file(args.name)
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Record it first.")
    poses = json.loads(path.read_text())["joints_deg"]
    print(f"\n{len(poses)} poses in {path}:")
    return poses if print_poses(poses, soft_limits(sdk)) else None


REFERENCE_DIR = Path(__file__).resolve().parents[1] / "sim" / "fairino" / "reference"


class TrajLogger:
    """Samples the controller state stream (joints + motion state) every 8 ms in a background thread."""

    def __init__(self, sdk, period: float = 0.008):
        import threading

        self.sdk, self.period = sdk, period
        self.samples: list[list[float]] = []
        self.events: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.t0 = time.perf_counter()

    def _run(self):
        while not self._stop.is_set():
            pkg = self.sdk.robot_state_pkg
            self.samples.append([time.perf_counter() - self.t0, *[float(x) for x in pkg.jt_cur_pos],
                                 float(pkg.robot_state)])
            time.sleep(self.period)

    def start(self):
        self.t0 = time.perf_counter()
        self._thread.start()

    def event(self, kind: str, index: int, target):
        self.events.append({"t": time.perf_counter() - self.t0, "kind": kind, "pose": index,
                            "target_deg": [float(x) for x in target]})

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1)

    def save(self, args, poses) -> Path:
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        src = "sim" if args.sim else "real"
        path = REFERENCE_DIR / f"traj_{src}_{Path(args.name).stem}_{time.strftime('%Y%m%d-%H%M%S')}.json"
        vel_pct = int(np.clip(np.ceil(100.0 * args.joint_speed / np.pi), 1, 100))  # what airo sends as MoveJ vel
        path.write_text(json.dumps({
            "source": src, "pose_file": args.name, "poses_deg": poses, "speed_pct": args.speed,
            "joint_speed_rad_s": args.joint_speed, "movej_vel_pct": vel_pct, "loops": args.loops,
            "columns": ["t", "j1", "j2", "j3", "j4", "j5", "j6", "robot_state"],
            "samples": self.samples, "events": self.events,
            "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
        }))
        return path


def cmd_play(robot, sdk, args) -> None:
    poses = cmd_show(sdk, args)
    st = read_status(sdk)
    print()
    print_status(st)
    issues = problems_before_moving(st)
    if poses is None:
        issues.append("a pose is outside the joint limits (or limits unreadable): re-record it")
    if not issues:
        q0 = robot.get_joint_configuration()
        time.sleep(1.0)
        if np.degrees(np.abs(robot.get_joint_configuration() - q0)).max() > 0.2:
            issues.append("the arm moved in the last second: someone else is moving it")
    if issues:
        print("\nNOT moving, because:")
        for i in issues:
            print("  -", i)
        return

    now = np.degrees(robot.get_joint_configuration())
    first_jump = np.abs(np.array(poses[0]) - now).max()
    print(f"\nAbout to: set speed {args.speed}%, automatic mode, then move through {len(poses)} poses"
          f"{' x' + str(args.loops) if args.loops > 1 else ''}.")
    print(f"First move: biggest joint change {first_jump:.0f} deg from where the arm is now"
          + (", done ONE JOINT AT A TIME (J6, J5, J4, then J1-J3)." if args.joint_by_joint else "."))
    print("Area clear? E-stop in hand? Ctrl+C stops.")
    if not confirm(args):
        print("Aborted, nothing was sent.")
        return

    if sdk.SetSpeed(args.speed) != 0:
        raise SystemExit("SetSpeed failed, nothing moved.")
    if st["mode"] != 0 and (err := sdk.Mode(0)) != 0:
        raise SystemExit(f"Switching to automatic mode was refused (error {err}). Nothing moved.")
    logger = TrajLogger(sdk) if args.log else None
    try:
        if not st["enabled"] and sdk.RobotEnable(1) != 0:
            raise RuntimeError("RobotEnable(1) failed")
        if logger:
            logger.start()
        for loop in range(args.loops):
            if args.joint_by_joint and loop == 0:  # first pose one joint at a time: wrist first (J6, J5, J4), then J1-J3
                q_cur = np.degrees(robot.get_joint_configuration())
                for js in ([5], [4], [3], [0, 1, 2]):
                    q_stage = q_cur.copy()
                    q_stage[js] = np.array(poses[0])[js]
                    if np.abs(q_stage - q_cur).max() < 1.0:
                        continue
                    names = "+".join(f"J{j + 1}" for j in js)
                    print(f"  -> {names}: " + ", ".join(f"{q_cur[j]:.0f} -> {q_stage[j]:.0f}" for j in js) + " deg")
                    status = robot.move_to_joint_configuration(np.radians(q_stage), joint_speed=args.joint_speed).wait(timeout=60)
                    if status != ACTION_STATUS_ENUM.SUCCEEDED:
                        raise RuntimeError(f"{names} not reached ({status}); fault {read_status(sdk)['fault']}")
                    q_cur = q_stage
            for i, q in enumerate(poses, 1):
                print(f"  -> pose {i}/{len(poses)}" + (f" (loop {loop + 1})" if args.loops > 1 else ""))
                if logger:
                    logger.event("move_start", i, q)
                status = robot.move_to_joint_configuration(np.radians(q), joint_speed=args.joint_speed).wait(timeout=60)
                if logger:
                    logger.event("move_done", i, q)
                if status != ACTION_STATUS_ENUM.SUCCEEDED:
                    raise RuntimeError(f"pose {i} not reached ({status}); fault {read_status(sdk)['fault']}")
        print("Done.")
    except KeyboardInterrupt:
        sdk.StopMotion()
        print("Stopped by Ctrl+C.")
    except Exception:
        sdk.StopMotion()
        raise
    finally:
        if logger:
            logger.stop()
            path = logger.save(args, poses)
            print(f"Logged {len(logger.samples)} samples to {path}")
        fault = read_status(sdk)["fault"]
        if fault != (0, 0):
            print(f"Controller fault {fault}: clear it with `uv run python scripts/fairino_check.py --reset --manual`")
        set_manual(sdk)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["record", "show", "play"])
    p.add_argument("name", help="pose set name, stored as poses/<name>.json")
    add_target_args(p)
    p.add_argument("--drag", action="store_true", help="record: switch drag (hand-guiding) mode on while recording")
    p.add_argument("--append", action="store_true", help="record: add to an existing pose file")
    p.add_argument("--speed", type=int, default=10, help="play: global speed override %% (default 10, 1..100)")
    p.add_argument("--joint-speed", type=float, default=0.3,
                   help="play: joint speed rad/s (default 0.3, robot max ~3.14)")
    p.add_argument("--joint-by-joint", action="store_true",
                   help="play: reach the FIRST pose one joint at a time (J6, J5, J4, then J1-J3): no big wrist swings")
    p.add_argument("--loops", type=int, default=1, help="play: repeat the sequence N times (default 1)")
    p.add_argument("--log", action="store_true",
                   help="play: log joints every 8 ms to sim/fairino/reference/traj_<real|sim>_<name>_*.json "
                        "(compare real vs sim with scripts/fairino_compare.py traj)")
    args = p.parse_args()
    if not 1 <= args.speed <= 100:
        raise SystemExit("--speed must be between 1 and 100 %")
    if not 0 < args.joint_speed <= np.pi:
        raise SystemExit(f"--joint-speed must be between 0 and {np.pi:.2f} rad/s (the robot's max)")
    effective = args.speed * min(100, np.ceil(100 * args.joint_speed / np.pi)) / 100
    if effective > 10:
        print(f"WARNING: fast motion (~{effective:.0f}% of max joint speed). Keep the area clear, e-stop in hand.")

    with connect(args.ip, args.sim, args.viewer) as robot:
        sdk = robot.robot
        time.sleep(0.5)
        if args.action == "record":
            cmd_record(robot, sdk, args)
        elif args.action == "show":
            cmd_show(sdk, args)
        else:
            cmd_play(robot, sdk, args)


if __name__ == "__main__":
    main()
