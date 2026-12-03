"""Right fingertip on the table, close the left finger, and lift the arm so no tip pushes into the table.

1. Teach the touch pose once: gripper pointing down, RIGHT finger CLOSED, its tip just touching the table
   (left finger open). Hand-guide the arm there, press Enter once, then q:
       uv run python scripts/fairino_teach.py record touch --drag
2. Then:
       uv run python scripts/fairino_finger_close.py                   # READ ONLY: plan + checks, moves nothing
       uv run python scripts/fairino_finger_close.py --run --hover 5   # first try: tip 5 mm above the table
       uv run python scripts/fairino_finger_close.py --run             # for real

--run does (after the same checks as fairino_teach.py play, and a typed `yes`):
  MoveJ to --approach mm above the touch pose -> fingers: right closed, left open -> MoveL down to the touch
  pose -> close the left finger at --finger-speed while streaming the compensating TCP poses
  (tasks/finger_compensation.py, ServoCart at --period) -> MoveL back up -> manual mode.
--here: use where the arm is NOW as the touch pose (e.g. jogged there in the web app) instead of poses/<name>.json.
Needs the BLE gripper firmware (MEGAGRIPPER), not the hold_right_cycle_left example. Ctrl+C stops arm + fingers.
Every run writes logs/finger_close_<time>.csv (planned vs reported finger %, commanded lift, measured TCP z).
"""

from __future__ import annotations

import _common  # noqa: F401  (repo root on sys.path)

import argparse
import csv
import json
import time

import numpy as np
from airo_robots.awaitable_action import ACTION_STATUS_ENUM
from fairino_check import DEFAULT_IP, check, connect, print_status, problems_before_moving, read_status, set_manual
from fairino_teach import limit_problems, pose_file, soft_limits

from robot.halberd_gripper import DEFAULT_NAME, HalberdFingers
from tasks.finger_compensation import FingerCompensation

LOGS = _common.REPO_ROOT / "logs"


def plan(robot, args):
    """Touch pose, pose above it (+ joints), and the compensation. Returns (q_above, T_above, comp, problems)."""
    problems = []
    if args.here:
        q_touch, T_touch = robot.get_joint_configuration(), robot.get_tcp_pose()
    else:
        path = pose_file(args.pose)
        if not path.exists():
            raise SystemExit(f"{path} does not exist. Record it: uv run python scripts/fairino_teach.py "
                             f"record {args.pose} --drag")
        q_touch = np.radians(json.loads(path.read_text())["joints_deg"][0])
        T_touch = robot.forward_kinematics(q_touch)
    T_touch = T_touch.copy()
    T_touch[2, 3] += args.hover / 1000
    T_above = T_touch.copy()
    T_above[2, 3] += args.approach / 1000
    q_above = robot.inverse_kinematics(T_above, q_touch)

    limits = soft_limits(robot.robot)
    if q_above is None:
        problems.append("no IK solution for the pose above the touch pose")
    elif limits is None:
        problems.append("could not read the joint soft limits")
    else:
        for name, q in (("touch pose", q_touch), ("pose above", q_above)):
            problems += [f"{name}: {p}" for p in limit_problems(np.degrees(q), limits)]

    q_now = robot.get_joint_configuration()
    fk_off = np.linalg.norm(robot.forward_kinematics(q_now)[:3, 3] - robot.get_tcp_pose()[:3, 3]) * 1000
    if fk_off > 1.0:  # e.g. a tool offset that FK doesn't use: then the taught pose would map to the wrong TCP
        problems.append(f"controller FK and measured TCP differ by {fk_off:.1f} mm (tool frame?): use --here")
    tilt = np.degrees(np.arccos(np.clip(-T_touch[2, 2], -1, 1)))  # TCP z vs straight down
    if tilt > 10:
        problems.append(f"gripper is tilted {tilt:.0f} deg from straight down: the compensation assumes it points down")
    comp = FingerCompensation(T_touch, left=(0, 100), right=(100, 100), speed=args.finger_speed)
    return q_above, T_above, comp, problems


def print_plan(comp, T_above, args) -> None:
    ts = np.linspace(0, comp.duration, 201)
    lifts = comp.lift_at(ts)
    print(f"\ntouch pose TCP xyz [mm]: {np.round(comp.T_start[:3, 3] * 1000, 1)}"
          f"{f'  (incl. --hover {args.hover} mm)' if args.hover else ''}")
    print(f"approach from:           {np.round(T_above[:3, 3] * 1000, 1)}")
    print(f"left finger 0 -> 100 % in {comp.duration:.2f} s; arm lifts up to {lifts.max() * 1000:.2f} mm "
          f"(peak at t = {ts[lifts.argmax()]:.2f} s), back to 0 at the end")


def wait_ok(action, what: str, sdk, timeout: float = 60) -> None:
    status = action.wait(timeout=timeout)
    if status != ACTION_STATUS_ENUM.SUCCEEDED:
        raise RuntimeError(f"{what} not reached ({status}); fault {read_status(sdk)['fault']}")


def stream(robot, sdk, comp: FingerCompensation, g: HalberdFingers, args) -> list[tuple]:
    """Start the left finger and stream compensated TCP poses (ServoCart, absolute, base frame) in sync."""
    to_fairino = robot._convert_homogeneous_pose_to_fairino_pose  # [x, y, z, rx, ry, rz] mm / deg
    log = []
    check(sdk.ServoMoveStart(), "ServoMoveStart")
    try:
        g.set_left(100, wait=False)
        t0 = tick = time.perf_counter()
        end = comp.duration + args.finger_delay + 0.3  # hold the end pose a bit
        while (t := time.perf_counter() - t0) < end:
            tf = t - args.finger_delay  # finger time: the BLE command lands ~finger_delay s after sending
            check(sdk.ServoCart(0, to_fairino(comp.pose_at(tf)).tolist(), [0.0] * 4, cmdT=args.period), "ServoCart")
            tcp = getattr(sdk.robot_state_pkg, "tl_cur_pos", None)
            log.append((t, float(comp.fingers_at(tf)[0]), g.left, float(comp.lift_at(tf)) * 1000,
                        float(tcp[2]) if tcp is not None else float("nan")))
            tick += args.period
            time.sleep(max(0.0, tick - time.perf_counter()))
    finally:
        sdk.ServoMoveEnd()
    return log


def save_log(log: list[tuple], args) -> None:
    if not log:
        return
    LOGS.mkdir(exist_ok=True)
    path = LOGS / f"finger_close_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "left_planned_pct", "left_reported_pct", "lift_cmd_mm", "tcp_z_mm"])
        w.writerows(log)
    dts = np.diff([r[0] for r in log])
    print(f"Log: {path}  ({len(log)} setpoints, mean period {dts.mean() * 1000:.1f} ms, "
          f"max {dts.max() * 1000:.1f} ms; asked {args.period * 1000:.0f} ms)")
    if dts.mean() > 1.5 * args.period:
        print("!! The loop could not keep up with --period: raise it (max 0.016 s).")


def run(robot, sdk, q_above, T_above, comp, args) -> None:
    st = read_status(sdk)
    print("\nConnecting to the gripper (BLE scan ~5 s)...")
    with HalberdFingers.connect(args.gripper) as g:
        print(f"gripper {args.gripper}: left {g.left:.0f} %, right {g.right:.0f} %")
        first_jump = np.degrees(np.abs(q_above - robot.get_joint_configuration())).max()
        how = f"MoveL {args.approach:g} mm straight up" if args.here else "MoveJ above the touch pose"
        print(f"\nAbout to: set speed {args.speed}%, automatic mode, {how} (biggest joint change {first_jump:.0f} deg),")
        print("set fingers (right closed, left open), MoveL down to the table, close the left finger while the arm")
        print("compensates, MoveL back up, manual mode. Area clear? E-stop in hand? Ctrl+C stops.")
        if input("Type 'yes' to continue: ").strip().lower() != "yes":
            print("Aborted, nothing was sent.")
            return

        check(sdk.SetSpeed(args.speed), "SetSpeed")
        if st["mode"] != 0 and (err := sdk.Mode(0)) != 0:
            raise SystemExit(f"Switching to automatic mode was refused (error {err}). Nothing moved.")
        log = []
        try:
            if not st["enabled"]:
                check(sdk.RobotEnable(1), "RobotEnable(1)")
            print("  -> above the touch pose")
            if args.here:  # starting at the table: straight up, never sideways along it
                wait_ok(robot.move_linear_to_tcp_pose(T_above, linear_speed=args.linear_speed), "pose above", sdk)
            else:
                wait_ok(robot.move_to_joint_configuration(q_above, joint_speed=args.joint_speed), "pose above", sdk)
            print("  -> fingers: right closed, left open")
            g.set_speed(100)
            g.set_both(0, 100)
            print("  -> down to the table")
            wait_ok(robot.move_linear_to_tcp_pose(comp.T_start, linear_speed=args.linear_speed), "touch pose", sdk)
            time.sleep(0.3)
            off = np.linalg.norm(robot.get_tcp_pose()[:3, 3] - comp.T_start[:3, 3]) * 1000
            if off > 1.0:
                raise RuntimeError(f"arm is {off:.1f} mm from the touch pose: not streaming")
            print(f"  -> closing the left finger at {args.finger_speed:g} %/s with arm compensation")
            g.set_speed(args.finger_speed, finger=0)
            log = stream(robot, sdk, comp, g, args)
            deadline = time.monotonic() + 2.0
            while g.left < 99 and time.monotonic() < deadline:
                time.sleep(0.02)
            print(f"     left finger now {g.left:.0f} %")
            print("  -> back up")
            wait_ok(robot.move_linear_to_tcp_pose(T_above, linear_speed=args.linear_speed), "pose above", sdk)
            print("Done.")
        except KeyboardInterrupt:
            sdk.StopMotion()
            g.stop()
            print("Stopped by Ctrl+C.")
        except Exception:
            sdk.StopMotion()
            g.stop()
            raise
        finally:
            save_log(log, args)
            fault = read_status(sdk)["fault"]
            if fault != (0, 0):
                print(f"Controller fault {fault}: clear it with `uv run python scripts/fairino_check.py --reset --manual`")
            set_manual(sdk)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip", default=DEFAULT_IP)
    p.add_argument("--gripper", default=DEFAULT_NAME, help=f"BLE name (default {DEFAULT_NAME})")
    p.add_argument("--pose", default="touch", help="pose file with the touch pose as pose 1 (default: touch)")
    p.add_argument("--here", action="store_true", help="use the arm's current pose as the touch pose")
    p.add_argument("--run", action="store_true", help="actually move (default: read only)")
    p.add_argument("--hover", type=float, default=0.0, help="mm above the taught touch pose (dry runs: 5)")
    p.add_argument("--approach", type=float, default=50.0, help="mm above the touch pose to come from (default 50)")
    p.add_argument("--finger-speed", type=float, default=50.0, help="left finger %%/s (default 50 = 2 s close)")
    p.add_argument("--finger-delay", type=float, default=0.03,
                   help="s between sending the finger command and the finger starting (BLE; default 0.03)")
    p.add_argument("--period", type=float, default=0.008, help="ServoCart period s (0.001..0.016, default 0.008)")
    p.add_argument("--speed", type=int, default=10, help="global speed override %% (default 10)")
    p.add_argument("--joint-speed", type=float, default=0.3, help="MoveJ to above the touch pose, rad/s (default 0.3)")
    p.add_argument("--linear-speed", type=float, default=0.02, help="MoveL down / up, m/s (default 0.02)")
    args = p.parse_args()
    if not 1 <= args.speed <= 100:
        raise SystemExit("--speed must be between 1 and 100 %")
    if not 0.001 <= args.period <= 0.016:
        raise SystemExit("--period must be 0.001..0.016 s")
    if not 0 < args.finger_speed <= 400:
        raise SystemExit("--finger-speed must be 0..400 %/s (firmware max)")
    if args.approach < 10 or args.hover < 0:
        raise SystemExit("--approach must be >= 10 mm and --hover >= 0")

    with connect(args.ip) as robot:
        sdk = robot.robot
        time.sleep(0.5)
        st = read_status(sdk)
        print()
        print_status(st)
        q_above, T_above, comp, issues = plan(robot, args)
        print_plan(comp, T_above, args)
        if not args.run:
            if issues:
                print("\nWould NOT move, because:\n  - " + "\n  - ".join(issues))
            print("\nRead-only. Add --run to move.")
            return
        issues += problems_before_moving(st)
        q0 = robot.get_joint_configuration()
        time.sleep(1.0)
        if np.degrees(np.abs(robot.get_joint_configuration() - q0)).max() > 0.2:
            issues.append("the arm moved in the last second: someone else is moving it")
        if issues:
            print("\nNOT moving, because:\n  - " + "\n  - ".join(issues))
            return
        run(robot, sdk, q_above, T_above, comp, args)


if __name__ == "__main__":
    main()
