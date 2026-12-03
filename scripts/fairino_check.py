"""Connect to the Fairino arm from code, show its status, and optionally make one small move.

Default (no flags): READ ONLY. Connects, prints joints / TCP / status, changes nothing.

    uv run python scripts/fairino_check.py
    uv run python scripts/fairino_check.py --move      # small joint-6 wiggle, asks "yes" first

With --move it first checks that the robot is in a safe state to take commands
(no program running, not in drag mode, e-stop released, no fault, arm standing still),
then does: SetSpeed(<speed>%) -> Mode(0) automatic (only if not already) -> RobotEnable(1)
(only if not already), rotates joint 6 by +/- <degrees> and back, and returns to manual mode.
Keep the e-stop in your hand. Ctrl+C stops the motion.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import time

import numpy as np

DEFAULT_IP = "192.168.58.2"


@contextlib.contextmanager
def connect(ip: str):
    """Open a Fairino connection, hiding the SDK's own (Chinese) debug prints on connect/close.

    Set FAIRINO_VERBOSE=1 to see them again.
    """
    from airo_robots.manipulators.hardware.fairino import Fairino

    hush = (lambda: contextlib.nullcontext()) if os.environ.get("FAIRINO_VERBOSE") else (
        lambda: contextlib.redirect_stdout(io.StringIO()))
    with hush():
        robot = Fairino(ip)
    try:
        yield robot
    finally:
        with hush():
            robot.close()

PROGRAM_STATE = {1: "stopped", 2: "RUNNING", 3: "PAUSED"}
ROBOT_STATE = {1: "stopped", 2: "MOVING", 3: "paused", 4: "DRAG MODE"}
ROBOT_MODE = {0: "automatic", 1: "manual"}


def check(err, what: str) -> None:
    if err not in (0, None):
        raise RuntimeError(f"{what} returned error code {err}")


def read_status(sdk) -> dict:
    """Live status from the SDK's state stream (see RobotStatePkg in the Fairino SDK)."""
    s = sdk.robot_state_pkg
    return {
        "mode": int(s.robot_mode),
        "program_state": int(s.program_state),
        "robot_state": int(s.robot_state),
        "enabled": int(s.rbtEnableState),
        "estop": int(s.EmergencyStop),
        "fault": (int(s.main_code), int(s.sub_code)),
    }


def print_status(st: dict) -> None:
    print(f"mode:          {ROBOT_MODE.get(st['mode'], st['mode'])}")
    print(f"program:       {PROGRAM_STATE.get(st['program_state'], st['program_state'])}")
    print(f"motion state:  {ROBOT_STATE.get(st['robot_state'], st['robot_state'])}")
    print(f"motors:        {'enabled' if st['enabled'] else 'disabled'} (raw {st['enabled']})")
    print(f"e-stop:        {'PRESSED' if st['estop'] else 'released'}")
    print(f"fault code:    {st['fault']}")


def set_manual(sdk) -> bool:
    """Switch back to manual mode and SAY so if the controller refuses (e.g. while a fault is active)."""
    err = sdk.Mode(1)
    time.sleep(0.3)
    mode = read_status(sdk)["mode"]
    if err == 0 and mode == 1:
        print("Back in manual mode.")
        return True
    print(f"!! WARNING: robot is still in {ROBOT_MODE.get(mode, mode).upper()} mode (Mode(1) returned {err}).")
    print("!! Clear the fault and switch back:  uv run python scripts/fairino_check.py --reset --manual")
    return False


def problems_before_moving(st: dict) -> list[str]:
    p = []
    if st["program_state"] in (2, 3):
        p.append("a program is running or paused on the controller: stop it first")
    if st["robot_state"] == 4:
        p.append("the robot is in DRAG mode (hand-guiding): exit drag mode first")
    elif st["robot_state"] != 1:
        p.append(f"the robot is not standing still (motion state {st['robot_state']})")
    if st["estop"]:
        p.append("the e-stop is pressed")
    if st["fault"] != (0, 0):
        p.append(f"the controller reports a fault {st['fault']}: clear it first")
    return p


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip", default=DEFAULT_IP, help=f"controller IP (default {DEFAULT_IP})")
    p.add_argument("--move", action="store_true", help="actually move (default: read only)")
    p.add_argument("--reset", action="store_true",
                   help="clear resettable controller faults (ResetAllError). Does not move the robot.")
    p.add_argument("--manual", action="store_true", help="switch the robot back to manual mode. Does not move it.")
    p.add_argument("--speed", type=int, default=10, help="global speed override in %% (default 10, 1..100)")
    p.add_argument("--degrees", type=float, default=10.0, help="joint-6 wiggle size (default 10, max 20)")
    args = p.parse_args()
    if not 1 <= args.speed <= 100:
        raise SystemExit("--speed must be between 1 and 100 %")
    if not 0 < args.degrees <= 20:
        raise SystemExit("--degrees must be between 0 and 20")

    with connect(args.ip) as robot:
        sdk = robot.robot  # the raw Fairino SDK object
        time.sleep(0.5)  # let the state stream deliver a few packets
        st = read_status(sdk)
        print()
        print_status(st)

        if args.reset:
            print("\nClearing faults (ResetAllError)...")
            print("result:", sdk.ResetAllError())
            time.sleep(0.5)
            st = read_status(sdk)
            print(f"fault code now: {st['fault']}")
        if args.manual:
            set_manual(sdk)
            st = read_status(sdk)

        try:
            q = robot.get_joint_configuration()
            print("joints [deg]:", np.round(np.degrees(q), 1))
            print("tcp xyz [m]: ", np.round(robot.get_tcp_pose()[:3, 3], 3))
        except RuntimeError as e:
            print(f"(could not read joints: {e}; clear the fault first with --reset)")
            return

        if not args.move:
            print("\nRead-only check done. Add --move to make a small joint-6 motion.")
            return

        issues = problems_before_moving(st)
        time.sleep(1.0)
        drift = np.degrees(np.abs(robot.get_joint_configuration() - q)).max()
        if drift > 0.2:
            issues.append(f"the arm moved {drift:.1f} deg in the last second: someone else is moving it")
        if issues:
            print("\nNOT moving, because:")
            for i in issues:
                print("  -", i)
            return

        steps = [f"set speed {args.speed}%"]
        if st["mode"] != 0:
            steps.append("switch to AUTOMATIC mode")
        if not st["enabled"]:
            steps.append("enable motors")
        print(f"\nAbout to: {', '.join(steps)},")
        print(f"rotate joint 6 by +/-{args.degrees} deg and back, then return to manual mode.")
        print("Area clear? E-stop in hand?")
        if input("Type 'yes' to continue: ").strip().lower() != "yes":
            print("Aborted, nothing was sent.")
            return

        check(sdk.SetSpeed(args.speed), "SetSpeed")
        if st["mode"] != 0:
            err = sdk.Mode(0)
            if err != 0:
                print(f"\nSwitching to automatic mode was refused (error {err}). Nothing moved.")
                print("Status right now:")
                print_status(read_status(sdk))
                return
        try:
            if not st["enabled"]:
                check(sdk.RobotEnable(1), "RobotEnable(1)")
            for offset in (np.radians(args.degrees), -np.radians(args.degrees), 0.0):
                target = q.copy()
                target[5] += offset
                robot.move_to_joint_configuration(target, joint_speed=0.3).wait(timeout=30)
            print("Move done.")
        except KeyboardInterrupt:
            sdk.StopMotion()
            print("Stopped by Ctrl+C.")
        finally:
            set_manual(sdk)


if __name__ == "__main__":
    main()
