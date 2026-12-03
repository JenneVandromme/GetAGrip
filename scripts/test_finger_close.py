"""Step-by-step hardware test of the mirrored finger close (arm keeps the right fingertip in place).

    uv run python scripts/test_finger_close.py              # all steps, asks before each one
    uv run python scripts/test_finger_close.py --from 4     # skip the earlier steps
    uv run python scripts/test_finger_close.py --here       # touch pose = where the arm is now (else poses/touch.json)

Before each step that moves something it asks: `yes` = do it, `skip` = next step, anything else = stop.
Ctrl+C stops the arm and the fingers. Keep the e-stop in your hand.

  1. connect (READ ONLY): arm status, plan + IK/limit checks, gripper connects and blinks its LED.
  2. fingers only (arm still): open, close mirrored at --finger-speed, open again. Measures the BLE delay
     (for --finger-delay) and checks both fingers move together.
  3. direction, in the air: arm goes above the touch pose, moves 10 mm along the planned sideways direction
     and back. You say which way it went; a wrong --closing-axis is fixed for the rest of the run.
  4. dry run in the air: the full close --test-hover mm (default 20) above the table. Watch the right tip:
     it must stay in place while the arm moves sideways and up/down.
  5. real run: the same on the table. Right tip stays on its spot, left tip scrapes toward it.

Teach the touch pose first (gripper straight down, BOTH fingers OPEN, right tip just touching the table):
    uv run python scripts/fairino_teach.py record touch2 --drag
Takes every flag of scripts/fairino_finger_close.py (--closing-axis, --finger-speed, --speed, ...).
Every arm run writes logs/finger_close_<time>.csv.
"""

from __future__ import annotations

import _common  # noqa: F401  (repo root on sys.path)

import argparse
import copy
import time

import numpy as np
from fairino_check import connect, print_status, read_status
from fairino_finger_close import (add_args, fingers_class, armed, check_args, describe, execute, go_above, plan, preflight,
                                  print_plan, touch_pose, wait_ok)

from robot.halberd_gripper import HalberdFingers

NUDGE_MM = 10.0
FLIP = {"y": "-y", "-y": "y", "x": "-x", "-x": "x"}
OTHER = {"y": "x", "-y": "x", "x": "y", "-x": "y"}


class Stop(Exception):
    pass


class Redo(Exception):
    pass


def ask(question: str) -> bool:
    """True = do it, False = skip; anything else stops the test."""
    a = input(f"{question}\nType 'yes' (y) to do it, 'skip' (s) to skip, anything else stops: ").strip().lower()
    if a in ("yes", "y"):
        return True
    if a in ("skip", "s"):
        print("skipped")
        return False
    print(f"Got {a!r}: stopping (nothing more will move).")
    raise Stop


def choose(question: str, options: dict[str, str]) -> str:
    keys = "/".join(options)
    while True:
        a = input(f"{question} [{keys}] ({', '.join(f'{k} = {v}' for k, v in options.items())}): ").strip().lower()
        if a in options:
            return a


def header(n: int, title: str) -> None:
    print(f"\n{'=' * 70}\nSTEP {n}: {title}\n{'=' * 70}")


TOUCH = None  # (joints, TCP pose), captured once in step 1 (with --here the arm moves away from it later)


def replan(robot, args, hover: float):
    a = copy.copy(args)
    a.hover = hover
    q_above, T_above, T_retreat, comp, issues = plan(robot, a, TOUCH)
    print_plan(comp, T_above, a)
    return a, (q_above, T_above, T_retreat, comp), issues


def arm_ready(robot, sdk, issues: list[str]) -> bool:
    issues = issues + preflight(robot, read_status(sdk))
    if issues:
        print("\nNOT moving the arm, because:\n  - " + "\n  - ".join(issues))
    return not issues


def step_fingers(g: HalberdFingers, args) -> None:
    g.set_speed(100)
    g.set_both(args.start, args.start)
    time.sleep(0.5)
    g.set_speed(args.finger_speed)
    t0 = time.perf_counter()
    g.set_both(args.end, args.end, wait=False)
    first = None
    samples = []  # (t, left, right)
    while time.perf_counter() - t0 < abs(args.end - args.start) / args.finger_speed + 3:
        t, l, r = time.perf_counter() - t0, g.left, g.right
        samples.append((t, l, r))
        if first is None and max(abs(l - args.start), abs(r - args.start)) > 1.0:
            first = t
        if max(abs(l - args.end), abs(r - args.end)) < 0.5:
            break
        time.sleep(0.005)
    took = samples[-1][0]
    gap = max(abs(l - r) for _, l, r in samples)
    planned = abs(args.end - args.start) / args.finger_speed
    print(f"close took {took:.2f} s (planned {planned:.2f} s); biggest left/right difference {gap:.1f} %")
    if first is not None:
        delay = first - 1.0 / args.finger_speed  # minus the time to move the first 1 %
        print(f"first reported motion after {first * 1000:.0f} ms -> BLE delay ~{max(delay, 0) * 1000:.0f} ms "
              f"(current --finger-delay {args.finger_delay * 1000:.0f} ms)")
    if gap > 5:
        print("!! The fingers did not move together: check the calibration (fingers_calibration.h).")
    time.sleep(0.5)
    g.set_speed(100)
    g.set_both(args.start, args.start)
    print("Look while it closed: both fingers mirrored? Fully closed tips touching?")
    print("Optional, with a ruler: open tips ~14 mm higher than closed ones (else adjust ParallelogramFinger).")


def step_direction(robot, sdk, g, args, planned) -> None:
    q_above, T_above, _, comp = planned
    side = comp.sideways_dir
    T_nudge = T_above.copy()
    T_nudge[:3, 3] += side * NUDGE_MM / 1000
    with armed(sdk, args.speed, g):
        go_above(robot, sdk, q_above, T_above, args)
        g.set_speed(100)
        g.set_both(0, 0)
        print(f"  -> {NUDGE_MM:g} mm along base [{side[0]:+.2f} {side[1]:+.2f} {side[2]:+.2f}] (watch!)")
        wait_ok(robot.move_linear_to_tcp_pose(T_nudge, linear_speed=0.01), "nudge", sdk)
        time.sleep(1.0)
        print("  -> back")
        wait_ok(robot.move_linear_to_tcp_pose(T_above, linear_speed=0.01), "back", sdk)
    a = choose(f"Which way did the gripper move? It should go toward the {args.fixed.upper()} finger's side.",
               {"r": "toward the right finger", "l": "toward the left finger", "o": "neither (along the other axis)"})
    want = "r" if args.fixed == "right" else "l"
    if a == want:
        print(f"Good: --closing-axis {args.closing_axis} is right. Use it in fairino_finger_close.py too.")
        return
    new = FLIP[args.closing_axis] if a in "rl" else OTHER[args.closing_axis]
    print(f"--closing-axis {args.closing_axis} was WRONG. Switching to --closing-axis {new} for this run.")
    if a == "o":
        print("Guessed the other axis: step 3 runs again to check it.")
    args.closing_axis = new
    if a == "o":
        raise Redo


class Redo(Exception):
    pass


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(p)
    p.add_argument("--from", dest="first", type=int, default=1, choices=range(1, 6), help="first step (default 1)")
    p.add_argument("--test-hover", type=float, default=20.0, help="step 4: mm above the table (default 20)")
    args = p.parse_args()
    check_args(args)
    if args.test_hover < 5:
        raise SystemExit("--test-hover must be >= 5 mm")

    try:
        with connect(args.ip, args.sim) as robot:
            sdk = robot.robot
            time.sleep(0.5)
            header(1, "connect (read only)")
            print_status(read_status(sdk))
            global TOUCH
            TOUCH = touch_pose(robot, args)
            _, planned, issues = replan(robot, args, hover=args.hover)
            if issues:
                print("\nThe arm steps (3-5) would NOT move, because:\n  - " + "\n  - ".join(issues))
            print("\nConnecting to the gripper (BLE scan ~5 s)...")
            with fingers_class(args).connect(args.gripper) as g:
                print(f"gripper {args.gripper}: left {g.left:.0f} %, right {g.right:.0f} % (LED blinks)")
                g.identify()
                run_steps(robot, sdk, g, args)
    except Stop:
        print("Test stopped.")
    except KeyboardInterrupt:
        print("\nStopped by Ctrl+C (arm stopped, manual mode).")
    except EOFError:
        print("\nNo keyboard input: run this in a normal terminal (not with `!` in Claude Code). Nothing moved.")
    print(f"\nSession flags: --closing-axis {args.closing_axis} --finger-delay {args.finger_delay} --arm-lag {args.arm_lag}")


def run_steps(robot, sdk, g, args) -> None:
    if args.first <= 2:
        header(2, "fingers only (the arm does not move)")
        print(f"Both fingers: to {args.start:g} %, then {args.start:g} -> {args.end:g} % at "
              f"{args.finger_speed:g} %/s, then back. Nothing near the fingers?")
        if ask("Move the fingers?"):
            step_fingers(g, args)
            d = input("Use the measured BLE delay? Type a new --finger-delay in ms, or Enter to keep: ").strip()
            if d:
                args.finger_delay = float(d) / 1000

    if args.first <= 3:
        while True:
            header(3, f"sideways direction, in the air (--closing-axis {args.closing_axis})")
            a, planned, issues = replan(robot, args, hover=args.test_hover)
            print(f"Arm goes above the touch pose, opens the fingers, moves {NUDGE_MM:g} mm sideways and back.")
            if not arm_ready(robot, sdk, issues) or not ask("Move the arm?"):
                break
            try:
                step_direction(robot, sdk, g, a, planned)
                args.closing_axis = a.closing_axis
                break
            except Redo:
                args.closing_axis = a.closing_axis

    if args.first <= 4:
        header(4, f"full close in the air, {args.test_hover:g} mm above the table")
        a, planned, issues = replan(robot, args, hover=args.test_hover)
        q_above = planned[0]
        jump = np.degrees(np.abs(q_above - robot.get_joint_configuration())).max()
        print("\nAbout to: " + describe(planned[3], a, jump))
        print(f"WATCH the {args.fixed} tip: it must stay in place.")
        if arm_ready(robot, sdk, issues) and ask("Run it in the air?"):
            execute(robot, sdk, g, *planned, a)
            ok = choose(f"Did the {args.fixed} tip stay in place?", {"y": "yes", "n": "no"})
            if ok != "y":
                print("Not going onto the table. Check --closing-axis (step 3), the finger geometry and the log.")
                raise Stop

    if args.first <= 5:
        header(5, "REAL: on the table" + (f" (--hover {args.hover:+g} mm)" if args.hover else ""))
        a, planned, issues = replan(robot, args, hover=args.hover)
        jump = np.degrees(np.abs(planned[0] - robot.get_joint_configuration())).max()
        print("\nAbout to: " + describe(planned[3], a, jump))
        if arm_ready(robot, sdk, issues) and ask("Run it on the table?"):
            execute(robot, sdk, g, *planned, a)


if __name__ == "__main__":
    main()
