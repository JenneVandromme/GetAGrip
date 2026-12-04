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

import _common  # repo root on sys.path

_common.ensure_mjpython()  # macOS: --viewer needs mjpython (re-launches this script under it)

import argparse
import contextlib
import io
import os
import time

import numpy as np

DEFAULT_IP = "192.168.58.2"


def add_target_args(p: argparse.ArgumentParser) -> None:
    """--ip / --sim / --viewer, shared by all fairino_* scripts."""
    p.add_argument("--ip", default=DEFAULT_IP, help=f"controller IP (default {DEFAULT_IP})")
    p.add_argument("--sim", action="store_true",
                   help="use the simulated controller (MuJoCo Fairino FR3) instead of the real robot")
    p.add_argument("--viewer", action="store_true", help="with --sim: show the MuJoCo viewer")


def confirm(args, prompt: str = "Type 'yes' to continue: ") -> bool:
    """Typed 'yes' before motion on the REAL robot. The simulator auto-confirms."""
    if getattr(args, "sim", False):
        print("(sim) auto-confirmed")
        return True
    return input(prompt).strip().lower() == "yes"


@contextlib.contextmanager
def connect(ip: str, sim: bool = False, viewer: bool = False):
    """Open a Fairino connection (real robot, or the simulator with sim=True).

    Real robot: hides the SDK's own (Chinese) debug prints on connect/close (FAIRINO_VERBOSE=1 shows them).
    Sim: airo's real Fairino driver runs on top of sim/fairino/fake_sdk.py, so the code path is the same.
    """
    import airo_robots.manipulators.hardware.fairino as airo_fairino

    if sim:
        from sim.fairino.fake_sdk import fake_fairino_module

        fake = fake_fairino_module(viewer=viewer)
        airo_fairino._import_fairino_api = lambda: fake
        ip = "sim"
    hush = (lambda: contextlib.nullcontext()) if os.environ.get("FAIRINO_VERBOSE") or sim else (
        lambda: contextlib.redirect_stdout(io.StringIO()))
    with hush():
        robot = airo_fairino.Fairino(ip)
    if sim:
        print("[SIM] connected to the simulated Fairino FR3 (no real robot involved)")
    from ui.telemetry import publish_fairino  # no-op unless started from the UI (launch.py)

    stop_telemetry = publish_fairino(robot.robot, "sim" if sim else "real")
    try:
        yield robot
    finally:
        stop_telemetry()
        if sim and viewer:
            try:
                input("[SIM] done. Press Enter to close the viewer ... ")
            except EOFError:
                pass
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


def enter_drag(sdk, args) -> bool:
    """Hand-guiding for the calibration scripts (the arm is only READ, never commanded). Unlike a motion command this
    does not need a fault-free controller: a joint-limit fault (3, x) can only be cured by dragging the joint back.
    Shows the real status, tries ResetAllError once, only calls Mode(1) when not already manual (the controller refuses
    it with error 14 while a fault is active) and prints every return code. False = user declined; SystemExit = failed."""
    st = read_status(sdk)
    print_status(st)
    if st["estop"]:
        raise SystemExit("The e-stop is pressed: release it first (drag mode needs the motors on).")
    if st["fault"] != (0, 0):
        print(f"\n!! Controller fault {st['fault']}. Trying ResetAllError once ...")
        print("   ResetAllError ->", sdk.ResetAllError())
        time.sleep(0.5)
        st = read_status(sdk)
        print(f"   fault now: {st['fault']}")
        if st["fault"] != (0, 0):
            print("!! Still faulted: going on anyway. If it is a joint-limit fault (main code 3), pull that joint back "
                  "inside its limit while hand-guiding, then run fairino_check.py --reset --manual. Reading the TCP can "
                  "fail while a fault is active (error 14).")
    if not st["enabled"]:
        raise SystemExit("The motors are disabled: enable the robot in the web app (http://192.168.58.2) first.")
    print("\nTurning drag mode ON. Hold the arm: it can sag if the payload isn't configured.")
    if not confirm(args):
        return False
    r_mode = 0 if st["mode"] == 1 else sdk.Mode(1)
    r_drag = sdk.DragTeachSwitch(1) if r_mode == 0 else None
    time.sleep(0.3)
    st = read_status(sdk)
    if r_mode != 0 or r_drag != 0 or st["robot_state"] != 4:
        sdk.DragTeachSwitch(0)
        raise SystemExit(f"Could not enable drag mode: Mode(1) -> {r_mode}, DragTeachSwitch(1) -> {r_drag}, "
                         f"motion state {st['robot_state']} (4 = drag), fault {st['fault']}. "
                         "Paste this line; the manual alternative: the Drag button in the web app, then run without --drag.")
    print("Drag mode is ON.")
    return True


def watch_joints(sdk) -> None:
    """Live joint angles vs soft limits (Ctrl+C to stop). For dragging a joint back inside its limit."""
    err, lim = sdk.GetJointSoftLimitDeg()
    v = [float(x) for x in lim] if err == 0 and lim else [-175, 175] * 6
    limits = [(v[2 * i], v[2 * i + 1]) for i in range(6)]
    print("Live joints (Ctrl+C when every joint says ok). OVER = outside its limit, near = within 5 deg:")
    try:
        while True:
            q = list(sdk.robot_state_pkg.jt_cur_pos)
            parts = []
            for i, (a, (lo, hi)) in enumerate(zip(q, limits)):
                tag = "OVER" if not lo <= a <= hi else ("near" if a < lo + 5 or a > hi - 5 else "ok")
                parts.append(f"J{i + 1} {a:7.1f} {tag:4}")
            fault = (int(sdk.robot_state_pkg.main_code), int(sdk.robot_state_pkg.sub_code))
            print("\r" + " | ".join(parts) + f" | fault {fault}   ", end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()


# The URDF/IK end at the flange: nothing knows the gripper + Halberd wrist is mounted, so a big J4/J5 turn can sweep
# it through the arm. Real incident 2026-12-04 (J4 ~190 deg, wrist crushed). Bigger reorientations: drag by hand.
MAX_WRIST_MOVE_DEG = 45.0   # J4, J5
MAX_JOINT_MOVE_DEG = 90.0   # J1-J3, J6 (J6 only spins the gripper about its own axis)


def big_joint_moves(dq_rad) -> list[str]:
    """Problems for one MoveJ changing the joints by ``dq_rad``: J4/J5 > 45 deg or any other joint > 90 deg."""
    dq = np.degrees(np.abs(np.asarray(dq_rad, dtype=float)))
    out = []
    for j, d in enumerate(dq):
        lim = MAX_WRIST_MOVE_DEG if j in (3, 4) else MAX_JOINT_MOVE_DEG
        if d > lim:
            out.append(f"move turns J{j + 1} by {d:.0f} deg (> {lim:.0f}): the software does not know the gripper is "
                       "mounted, this can crush it. Drag the arm by hand close to the start pose first.")
    return out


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
    add_target_args(p)
    p.add_argument("--move", action="store_true", help="actually move (default: read only)")
    p.add_argument("--reset", action="store_true",
                   help="clear resettable controller faults (ResetAllError). Does not move the robot.")
    p.add_argument("--manual", action="store_true", help="switch the robot back to manual mode. Does not move it.")
    p.add_argument("--drag", choices=["on", "off"],
                   help="drag (hand-guiding) mode on/off, also with a joint-limit fault (3,x): Fairino's fix is to "
                        "drag the joint back inside its limit, then --reset. HOLD THE ARM (payload may be 0 kg).")
    p.add_argument("--speed", type=int, default=10, help="global speed override in %% (default 10, 1..100)")
    p.add_argument("--degrees", type=float, default=10.0, help="joint-6 wiggle size (default 10, max 20)")
    args = p.parse_args()
    if not 1 <= args.speed <= 100:
        raise SystemExit("--speed must be between 1 and 100 %")
    if not 0 < args.degrees <= 20:
        raise SystemExit("--degrees must be between 0 and 20")

    with connect(args.ip, args.sim, args.viewer) as robot:
        sdk = robot.robot  # the raw Fairino SDK object
        time.sleep(0.5)  # let the state stream deliver a few packets
        st = read_status(sdk)
        print()
        print_status(st)

        if args.drag == "on":
            print("\nDrag mode ON: hold the arm, move the joint back inside its limits.")
            if not confirm(args, "Type 'yes' (arm becomes free to move by hand): "):
                return
            print("Mode(1):", sdk.Mode(1), " DragTeachSwitch(1):", sdk.DragTeachSwitch(1))
            watch_joints(sdk)
            print("Drag mode is still ON. Now: uv run python scripts/fairino_check.py --drag off --reset --manual")
            return
        if args.drag == "off":
            print("DragTeachSwitch(0):", sdk.DragTeachSwitch(0))
            time.sleep(0.5)
            st = read_status(sdk)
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
        if not confirm(args):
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
