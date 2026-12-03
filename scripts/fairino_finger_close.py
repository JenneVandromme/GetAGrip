"""Close both fingers mirrored while the arm keeps the right fingertip on one exact spot of the table.

The left tip then scrapes over the table toward it. The gripper stays perpendicular to the table the
whole time: the arm only translates (sideways + up, then down). Math: tasks/finger_compensation.py.

1. Teach the touch pose once: gripper pointing straight down, BOTH fingers OPEN, the right fingertip just
   touching the table. Hand-guide the arm there, press Enter once, then q:
       uv run python scripts/fairino_teach.py record touch2 --drag
2. Then:
       uv run python scripts/fairino_finger_close.py                    # READ ONLY: plan + checks, moves nothing
       uv run python scripts/fairino_finger_close.py --run --hover 20   # first try in the air: WATCH the right tip
       uv run python scripts/fairino_finger_close.py --run              # for real

Check on the first (--hover) run that the right tip stays put and the arm moves toward the RIGHT
finger's side. If it moves the other way, --closing-axis is wrong (try -y, x, -x): on the table, that
would drag the right tip 79 mm.

--run does (after the same checks as fairino_teach.py play, and a typed `yes`):
  MoveJ to --approach mm above the touch pose -> both fingers to --start % -> MoveL down -> both fingers to
  --end % at --finger-speed while streaming the compensating TCP poses (ServoCart every --period) ->
  MoveL straight up -> --lift mm higher -> --shakes x right/left --shake-mm -> manual mode. The touch pose is made exactly perpendicular to the table (yaw kept).
--here: use where the arm is NOW as the touch pose (e.g. jogged there in the web app) instead of poses/<name>.json.
Needs the BLE gripper firmware (MEGAGRIPPER), not the hold_right_cycle_left example. Ctrl+C stops arm + fingers.
Every run writes logs/finger_close_<time>.csv (planned vs reported finger %, commanded and measured TCP).
"""

from __future__ import annotations

import _common  # noqa: F401  (repo root on sys.path)

import argparse
import contextlib
import csv
import json
import time

import numpy as np
from airo_robots.awaitable_action import ACTION_STATUS_ENUM
from fairino_check import DEFAULT_IP, check, connect, print_status, problems_before_moving, read_status, set_manual
from fairino_teach import limit_problems, pose_file, soft_limits

from robot.halberd_gripper import DEFAULT_NAME, HalberdFingers
from tasks.finger_compensation import (FingerCompensation, ParallelogramFinger, firmware_servo_span_deg,
                                       perpendicular, phi_open_from_firmware)

LOGS = _common.REPO_ROOT / "logs"
AXES = {"y": (0, 1, 0), "-y": (0, -1, 0), "x": (1, 0, 0), "-x": (-1, 0, 0)}
MAX_TILT_DEG = 5.0  # refuse a touch pose further than this from perpendicular (it gets snapped exactly)


def above(T: np.ndarray, mm: float) -> np.ndarray:
    T = T.copy()
    T[2, 3] += mm / 1000
    return T


def touch_pose(robot, args) -> tuple[np.ndarray, np.ndarray]:
    """(joints, TCP pose) of the taught touch pose, or of where the arm is now with --here."""
    if args.here:
        return robot.get_joint_configuration(), robot.get_tcp_pose()
    path = pose_file(args.pose)
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Record it: uv run python scripts/fairino_teach.py "
                         f"record {args.pose} --drag")
    q_touch = np.radians(json.loads(path.read_text())["joints_deg"][0])
    return q_touch, robot.forward_kinematics(q_touch)


def carry_poses(T_retreat, comp: FingerCompensation, args) -> list[tuple[str, np.ndarray]]:
    """After the close: lift --lift mm above the retreat pose, then --shakes x right/left by --shake-mm along
    the finger line (right = toward the right finger), back to the middle. Pure translations."""
    T_lift = above(T_retreat, args.lift - max(args.hover, 0.0))  # same top height with --hover (test step 4)
    side = comp.sideways_dir if comp.fixed == "right" else -comp.sideways_dir  # base direction of "right"
    poses = [("lift", T_lift)]
    for i in range(args.shakes):
        for name, sign in (("right", 1.0), ("left", -1.0)):
            T = T_lift.copy()
            T[:3, 3] += sign * side * args.shake_mm / 1000
            poses.append((f"shake {i + 1} {name}", T))
    if args.shakes:
        poses.append(("middle", T_lift))
    return poses


def plan(robot, args, touch=None):
    """Returns (q_above, T_above, T_retreat, comp, problems). Reads the robot only.

    touch: (joints, TCP pose) from touch_pose(), captured earlier (needed with --here once the arm moved)."""
    problems = []
    q_touch, T_touch = touch if touch is not None else touch_pose(robot, args)

    tilt = np.degrees(np.arccos(np.clip(-T_touch[2, 2], -1, 1)))  # TCP z vs straight down
    if tilt > MAX_TILT_DEG:
        problems.append(f"touch pose is tilted {tilt:.1f} deg from perpendicular (max {MAX_TILT_DEG:g}): re-teach it")
    T_touch = above(perpendicular(T_touch), args.hover)
    phi_open = args.phi_open if args.phi_open is not None else phi_open_from_firmware()
    finger = ParallelogramFinger(args.link_mm / 1000, phi_open, args.phi_closed)
    comp = FingerCompensation(T_touch, start=args.start, end=args.end, speed=args.finger_speed, finger=finger,
                              fixed=args.fixed, closing_axis=AXES[args.closing_axis])
    T_above = above(T_touch, args.approach)
    T_retreat = above(comp.pose_at(comp.duration), args.approach)

    # Every pose we will command must have an IK solution inside the soft limits.
    limits = soft_limits(robot.robot)
    if limits is None:
        problems.append("could not read the joint soft limits")
    q = q_above = robot.inverse_kinematics(T_above, q_touch)
    checks = [("pose above", T_above)] + [(f"t={t:.2f}s", comp.pose_at(t))
                                          for t in np.linspace(0, comp.duration, 11)] + [("retreat", T_retreat)]
    checks += carry_poses(T_retreat, comp, args)
    for name, T in checks:
        q = robot.inverse_kinematics(T, q if q is not None else q_touch)
        if q is None:
            problems.append(f"{name}: no IK solution")
        elif limits:
            problems += [f"{name}: {p}" for p in limit_problems(np.degrees(q), limits)]

    fk_off = np.linalg.norm(robot.forward_kinematics(robot.get_joint_configuration())[:3, 3]
                            - robot.get_tcp_pose()[:3, 3]) * 1000
    if fk_off > 1.0 and not args.here:  # e.g. a tool offset FK doesn't use: the taught pose would map wrongly
        problems.append(f"controller FK and measured TCP differ by {fk_off:.1f} mm (tool frame?): use --here")
    return q_above, T_above, T_retreat, comp, problems


def print_plan(comp: FingerCompensation, T_above, args) -> None:
    ts = np.linspace(0, comp.duration, 401)
    off = comp.offset_at(ts) * 1000
    side = comp.sideways_dir
    print(f"\ntouch pose TCP xyz [mm]: {np.round(comp.T_start[:3, 3] * 1000, 1)}"
          f"{f'  (incl. --hover {args.hover:g} mm)' if args.hover else ''}, snapped perpendicular")
    print(f"approach from:           {np.round(T_above[:3, 3] * 1000, 1)}")
    f = comp.finger
    print(f"both fingers {comp.start:g} -> {comp.end:g} % in {comp.duration:.2f} s, {comp.fixed} tip fixed; "
          f"geometry: link {f.link_length * 1000:g} mm, {f.phi_open_deg:.1f} -> {f.phi_closed_deg:.1f} deg "
          f"(firmware servo span {firmware_servo_span_deg():g} deg)")
    print(f"arm moves {np.linalg.norm(off[-1, :2]):.1f} mm sideways along base "
          f"[{side[0]:+.2f} {side[1]:+.2f} {side[2]:+.2f}] (= toward the {comp.fixed} finger's side, "
          f"--closing-axis {args.closing_axis}),")
    print(f"rises up to {off[:, 2].max():.1f} mm (t = {ts[off[:, 2].argmax()]:.2f} s) and ends {off[-1, 2]:+.1f} mm")


def wait_ok(action, what: str, sdk, timeout: float = 60) -> None:
    status = action.wait(timeout=timeout)
    if status != ACTION_STATUS_ENUM.SUCCEEDED:
        raise RuntimeError(f"{what} not reached ({status}); fault {read_status(sdk)['fault']}")


def stream(robot, sdk, comp: FingerCompensation, g: HalberdFingers, args, log: list) -> None:
    """Start both fingers and stream the compensating TCP poses (ServoCart, absolute, base frame) in sync.

    Appends (t, planned %, left %, right %, commanded xyz mm, measured xyz mm) to `log`."""
    to_fairino = robot._convert_homogeneous_pose_to_fairino_pose  # [x, y, z, rx, ry, rz] mm / deg
    # The arm follows its commands --arm-lag s late, the fingers start --finger-delay s after their BLE command.
    # Send the finger command `send_at` s into the stream and plan the arm `shift` s behind, so that the
    # arm's ACTUAL position matches the fingers' ACTUAL position (and the arm never jumps at the start).
    send_at = max(0.0, args.arm_lag - args.finger_delay)
    shift = max(0.0, args.finger_delay - args.arm_lag)
    check(sdk.ServoMoveStart(), "ServoMoveStart")
    try:
        sent = False
        t0 = tick = time.perf_counter()
        end = send_at + comp.duration + shift + args.arm_lag + 0.3  # until the arm has arrived, plus a bit
        while (t := time.perf_counter() - t0) < end:
            if not sent and t >= send_at:
                g.set_both(comp.end, comp.end, wait=False)
                sent = True
            tf = t - shift
            T = comp.pose_at(tf)
            check(sdk.ServoCart(0, to_fairino(T).tolist(), [0.0] * 4, cmdT=args.period), "ServoCart")
            tcp = getattr(sdk.robot_state_pkg, "tl_cur_pos", None)
            tcp = [float(v) for v in tcp[:3]] if tcp is not None else [float("nan")] * 3
            # planned_pct = where the fingers should be NOW (their command went out at send_at)
            pf = float(comp.pct_at(t - send_at - args.finger_delay))
            log.append((t, pf, g.left, g.right, *(T[:3, 3] * 1000), *tcp))
            tick += args.period
            time.sleep(max(0.0, tick - time.perf_counter()))
    finally:
        sdk.ServoMoveEnd()


def save_log(log: list[tuple], args) -> None:
    if not log:
        return
    LOGS.mkdir(exist_ok=True)
    path = LOGS / f"finger_close_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "planned_pct", "left_reported_pct", "right_reported_pct",
                    "cmd_x_mm", "cmd_y_mm", "cmd_z_mm", "tcp_x_mm", "tcp_y_mm", "tcp_z_mm"])
        w.writerows(log)
    dts = np.diff([r[0] for r in log])
    print(f"Log: {path}  ({len(log)} setpoints, mean period {dts.mean() * 1000:.1f} ms, "
          f"max {dts.max() * 1000:.1f} ms; asked {args.period * 1000:.0f} ms)")
    if dts.mean() > 1.5 * args.period:
        print("!! The loop could not keep up with --period: raise it (max 0.016 s).")
    print_timing(np.array(log, dtype=float), args)


def print_timing(L: np.ndarray, args) -> None:
    """Measured arm lag (TCP vs command) and finger timing (reported vs planned): suggests --arm-lag/--finger-delay."""
    t, planned, left, right, cmd, tcp = L[:, 0], L[:, 1], L[:, 2], L[:, 3], L[:, 4:7], L[:, 7:10]
    if np.isnan(tcp).any() or np.ptp(cmd, axis=0).max() < 1.0 or np.ptp(tcp, axis=0).max() < 1.0:
        return
    shifts = np.arange(0.0, 0.3, 0.002)
    errs = [np.linalg.norm(tcp - np.c_[[np.interp(t - s, t, cmd[:, i]) for i in range(3)]].T, axis=1).mean()
            for s in shifts]
    arm_lag = shifts[int(np.argmin(errs))]
    moving = (planned > 10) & (planned < 90)
    fingers = (left + right) / 2
    finger_late = np.mean([np.interp(p, np.maximum.accumulate(fingers), t) - np.interp(p, planned, t)
                           for p in (25, 50, 75)]) if moving.any() else 0.0
    print(f"Timing: arm {arm_lag * 1000:.0f} ms behind its commands (--arm-lag {args.arm_lag * 1000:.0f} ms); "
          f"reported fingers {finger_late * 1000:+.0f} ms vs plan (--finger-delay {args.finger_delay * 1000:.0f} ms)")
    print(f"        -> next run: --arm-lag {arm_lag:.3f} --finger-delay {max(0.0, args.finger_delay + finger_late):.3f}"
          "  (reported fingers = firmware command; the servo itself may lag more: watch the scraping tip)")


def preflight(robot, st: dict) -> list[str]:
    """Jenne's pre-move checks + 'is someone else moving the arm' (1 s)."""
    issues = problems_before_moving(st)
    q0 = robot.get_joint_configuration()
    time.sleep(1.0)
    if np.degrees(np.abs(robot.get_joint_configuration() - q0)).max() > 0.2:
        issues.append("the arm moved in the last second: someone else is moving it")
    return issues


@contextlib.contextmanager
def armed(sdk, speed: int, g: HalberdFingers | None = None):
    """SetSpeed -> automatic mode -> enable; on any error/Ctrl+C stop arm (+ fingers); always back to manual."""
    st = read_status(sdk)
    check(sdk.SetSpeed(speed), "SetSpeed")
    if st["mode"] != 0 and (err := sdk.Mode(0)) != 0:
        raise SystemExit(f"Switching to automatic mode was refused (error {err}). Nothing moved.")
    try:
        if not st["enabled"]:
            check(sdk.RobotEnable(1), "RobotEnable(1)")
        yield
    except BaseException:
        sdk.StopMotion()
        if g is not None:
            g.stop()
        raise
    finally:
        fault = read_status(sdk)["fault"]
        if fault != (0, 0):
            print(f"Controller fault {fault}: clear it with `uv run python scripts/fairino_check.py --reset --manual`")
        set_manual(sdk)


def lin(robot, pct: float) -> float:
    """MoveL speed (m/s) for `pct` % of the arm's max linear speed (airo turns it back into the MoveL vel %)."""
    return robot.manipulator_specs.max_linear_speed * pct / 100


def joint(robot, pct: float) -> float:
    """MoveJ speed (rad/s) for `pct` % of the arm's max joint speed."""
    return min(robot.manipulator_specs.max_joint_speeds) * pct / 100


def go_above(robot, sdk, q_above, T_above, args) -> None:
    """To the pose above the touch pose. With --here the arm starts at the table: straight up, never sideways."""
    if args.here and np.linalg.norm(robot.get_tcp_pose()[:3, 3] - T_above[:3, 3]) > 0.002:
        wait_ok(robot.move_linear_to_tcp_pose(T_above, linear_speed=lin(robot, args.move_speed)), "pose above", sdk)
    else:
        wait_ok(robot.move_to_joint_configuration(q_above, joint_speed=joint(robot, args.move_speed)), "pose above", sdk)


def execute(robot, sdk, g: HalberdFingers, q_above, T_above, T_retreat, comp, args) -> None:
    """The whole sequence (the user already typed yes). Ends above the table, in manual mode."""
    log: list[tuple] = []
    try:
        with armed(sdk, args.speed, g):
            print("  -> above the touch pose")
            go_above(robot, sdk, q_above, T_above, args)
            print(f"  -> both fingers to {comp.start:g} %")
            g.set_speed(100)
            g.set_both(comp.start, comp.start)
            print("  -> down to the table" + (f" (hover {args.hover:+g} mm)" if args.hover else ""))
            wait_ok(robot.move_linear_to_tcp_pose(comp.T_start, linear_speed=lin(robot, args.table_speed)), "touch pose", sdk)
            time.sleep(0.3)
            off = np.linalg.norm(robot.get_tcp_pose()[:3, 3] - comp.T_start[:3, 3]) * 1000
            if off > 1.0:
                raise RuntimeError(f"arm is {off:.1f} mm from the touch pose: not streaming")
            print(f"  -> both fingers {comp.start:g} -> {comp.end:g} % at {args.finger_speed:g} %/s, "
                  f"{comp.fixed} tip held in place")
            g.set_speed(args.finger_speed)
            stream(robot, sdk, comp, g, args, log)
            deadline = time.monotonic() + 2.0
            while max(abs(g.left - comp.end), abs(g.right - comp.end)) > 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            print(f"     fingers now left {g.left:.0f} %, right {g.right:.0f} %")
            print("  -> straight up")
            wait_ok(robot.move_linear_to_tcp_pose(T_retreat, linear_speed=lin(robot, args.table_speed)), "retreat", sdk)
            for name, T in carry_poses(T_retreat, comp, args):
                print(f"  -> {name}")
                wait_ok(robot.move_linear_to_tcp_pose(T, linear_speed=lin(robot, args.move_speed)), name, sdk)
            print("Done.")
    finally:
        save_log(log, args)


def describe(comp, args, first_jump: float) -> str:
    how = f"MoveL {args.approach:g} mm straight up" if args.here else "MoveJ above the touch pose"
    where = (f"down to {args.hover:g} mm ABOVE the table" if args.hover > 0 else
             f"down to {-args.hover:g} mm INTO the table" if args.hover < 0 else "down to the table")
    return (f"global speed {args.speed}%, automatic mode, {how} at {args.move_speed:g}% (biggest joint change "
            f"{first_jump:.0f} deg),\ndown to / up from the table at {args.table_speed:g}%, lift + shake at "
            f"{args.move_speed:g}% (% of the arm's max),\n"
            f"both fingers to {comp.start:g} %, MoveL {where}, close both fingers while the arm keeps the\n"
            f"{comp.fixed} tip in place, MoveL straight up, {args.lift:g} mm higher, "
            f"{args.shakes}x right/left +/-{args.shake_mm:g} mm, manual mode.")


def run(robot, sdk, q_above, T_above, T_retreat, comp, args) -> None:
    print("\nConnecting to the gripper (BLE scan ~5 s)...")
    with fingers_class(args).connect(args.gripper) as g:
        print(f"gripper {args.gripper}: left {g.left:.0f} %, right {g.right:.0f} %")
        first_jump = np.degrees(np.abs(q_above - robot.get_joint_configuration())).max()
        print("\nAbout to: " + describe(comp, args, first_jump))
        print("Area clear? E-stop in hand? Ctrl+C stops.")
        try:
            answer = input("Type 'yes' to continue: ").strip().lower()
        except EOFError:
            answer = ""
            print("\nNo keyboard input: run this in a normal terminal (not with `!` in Claude Code).")
        if answer != "yes":
            print("Aborted, nothing was sent.")
            return
        try:
            execute(robot, sdk, g, q_above, T_above, T_retreat, comp, args)
        except KeyboardInterrupt:
            print("Stopped by Ctrl+C.")


def fingers_class(args):
    """Real BLE gripper, or the simulated one with --sim."""
    if args.sim:
        from sim.fairino.fake_gripper import FakeHalberdFingers

        return FakeHalberdFingers
    return HalberdFingers


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ip", default=DEFAULT_IP)
    p.add_argument("--sim", action="store_true", help="simulated arm + simulated gripper (no hardware)")
    p.add_argument("--gripper", default=DEFAULT_NAME, help=f"BLE name (default {DEFAULT_NAME})")
    p.add_argument("--pose", default="touch2", help="pose file with the touch pose as pose 1 (default: touch2)")
    p.add_argument("--here", action="store_true", help="use the arm's current pose as the touch pose")
    p.add_argument("--fixed", choices=["right", "left"], default="right", help="fingertip that stays in place")
    p.add_argument("--closing-axis", choices=list(AXES), default="-x",
                   help="TCP axis pointing from the left finger to the right finger (default -x: verified "
                        "2026-12-03 15:17 after the gripper was remounted; re-check with test_finger_close.py --from 3)")
    p.add_argument("--start", type=float, default=0.0, help="both fingers at the start, %% (default 0 = open)")
    p.add_argument("--end", type=float, default=100.0, help="both fingers at the end, %% (default 100 = closed)")
    p.add_argument("--hover", type=float, default=0.0,
                   help="mm above the taught touch pose (first try: 20; down to -3 to press slightly)")
    p.add_argument("--approach", type=float, default=50.0, help="mm above the touch pose to come from (default 50)")
    p.add_argument("--finger-speed", type=float, default=150.0, help="finger speed %%/s (default 150 = 0.67 s close)")
    p.add_argument("--finger-delay", type=float, default=0.01,
                   help="s between sending the finger command and the fingers moving (BLE + servo; default 0.01)")
    p.add_argument("--arm-lag", type=float, default=0.085,
                   help="s the arm follows its streamed poses late (measured 84-88 ms on 2026-12-03; default 0.085)")
    g = p.add_argument_group("finger geometry (calibrate if the scraping tip lifts off or presses in)")
    g.add_argument("--link-mm", type=float, default=30.0, help="parallelogram link length (default 30)")
    g.add_argument("--phi-open", type=float, default=None,
                   help="link angle at 0 %% (fully open), deg (default: from the firmware calibration, "
                        f"{phi_open_from_firmware():.1f} for its {firmware_servo_span_deg():g} deg servo span)")
    g.add_argument("--phi-closed", type=float, default=65.4, help="link angle at 100 %% (fully closed), deg (default 65.4)")
    p.add_argument("--period", type=float, default=0.008, help="ServoCart period s (0.001..0.016, default 0.008)")
    p.add_argument("--speed", type=int, default=100,
                   help="global speed override %%, multiplies --table-speed/--move-speed (default 100)")
    p.add_argument("--table-speed", type=float, default=50.0,
                   help="MoveL down to / up from the table, %% of the arm's max linear speed (default 50)")
    p.add_argument("--move-speed", type=float, default=80.0,
                   help="other arm moves (to above the table, lift, shake), %% of the arm's max (default 80)")
    p.add_argument("--lift", type=float, default=175.0,
                   help="after the close: mm higher than the retreat (default 175 = max reachable at touch2 with +/-50)")
    p.add_argument("--shakes", type=int, default=2, help="then: right/left this many times (default 2, 0 = none)")
    p.add_argument("--shake-mm", type=float, default=50.0, help="right/left distance from the middle, mm (default 50)")


def check_args(args) -> None:
    if not 1 <= args.speed <= 100:
        raise SystemExit("--speed must be between 1 and 100 %")
    if not (0 < args.table_speed <= 100 and 0 < args.move_speed <= 100):
        raise SystemExit("--table-speed and --move-speed must be 1..100 %")
    fast = max(args.table_speed, args.move_speed) * args.speed / 100
    if fast > 30:
        print(f"WARNING: fast arm motion (up to ~{fast:.0f}% of the arm's max speed). Nobody within reach, e-stop in hand.\n"
              f"         First time at these speeds? Halve them: --table-speed {args.table_speed / 2:g} "
              f"--move-speed {args.move_speed / 2:g}")
    if not 0.001 <= args.period <= 0.016:
        raise SystemExit("--period must be 0.001..0.016 s")
    if not 0 < args.finger_speed <= 400:
        raise SystemExit("--finger-speed must be 0..400 %/s (firmware max)")
    if not (0 <= args.start <= 100 and 0 <= args.end <= 100 and args.start != args.end):
        raise SystemExit("--start / --end must be 0..100 % and differ")
    if args.approach < 10 or args.hover < -3:
        raise SystemExit("--approach must be >= 10 mm and --hover >= -3 mm")
    if not (0 <= args.lift <= 500 and 0 <= args.shakes <= 10 and 0 <= args.shake_mm <= 200):
        raise SystemExit("--lift 0..500 mm, --shakes 0..10, --shake-mm 0..200 mm")
    if not (0 <= args.finger_delay <= 0.5 and 0 <= args.arm_lag <= 0.5):
        raise SystemExit("--finger-delay and --arm-lag must be 0..0.5 s")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(p)
    p.add_argument("--run", action="store_true", help="actually move (default: read only)")
    args = p.parse_args()
    check_args(args)

    with connect(args.ip, args.sim) as robot:
        sdk = robot.robot
        time.sleep(0.5)
        st = read_status(sdk)
        print()
        print_status(st)
        q_above, T_above, T_retreat, comp, issues = plan(robot, args)
        print_plan(comp, T_above, args)
        if not args.run:
            if issues:
                print("\nWould NOT move, because:\n  - " + "\n  - ".join(issues))
            print("\nRead-only. Add --run to move.")
            return
        issues += preflight(robot, st)
        if issues:
            print("\nNOT moving, because:\n  - " + "\n  - ".join(issues))
            return
        run(robot, sdk, q_above, T_above, T_retreat, comp, args)


if __name__ == "__main__":
    main()
