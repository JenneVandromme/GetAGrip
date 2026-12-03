"""Find drag-mode settings that feel light: payload + friction compensation, changed live while you drag.

    uv run python scripts/fairino_drag_feel.py --payload 1.2 --cog 0 0 60     # real arm
    uv run python scripts/fairino_drag_feel.py --sim                          # dry run of the commands

Turns drag mode on (asks 'yes'), then type commands + Enter while you move the arm by hand:
    +  / -        all friction coefficients +/- 0.1        0.5        all coefficients = 0.5
    j2 0.7        one joint (J2/J3 do the up/down of a handshake)
    p 1.3         payload mass in kg (arm sags -> too low, floats up -> too high)
    ?             joints, TCP, fault, joints near their limit      q  quit (drag off, manual mode)
Friction compensation: 0 = off feel, 1 = maximum help. Too high and the arm drifts by itself: back off.
At the end it prints the handshake.py options for the values you settled on.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from fairino_check import add_target_args, confirm, connect, read_status, set_manual


def show(robot, sdk, limits):
    st = read_status(sdk)
    q = np.asarray(sdk.robot_state_pkg.jt_cur_pos, float)
    p = robot.get_tcp_pose()[:3, 3] * 1000
    near = [f"J{i + 1} {a:.0f}" for i, (a, (lo, hi)) in enumerate(zip(q, limits)) if a < lo + 10 or a > hi - 10]
    print("  joints " + " ".join(f"{a:7.1f}" for a in q) + f" | TCP {p[0]:.0f} {p[1]:.0f} {p[2]:.0f} mm"
          f" | fault {st['fault']}" + (" | NEAR LIMIT: " + ", ".join(near) if near else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_target_args(ap)
    ap.add_argument("--payload", type=float, help="gripper mass in kg (strongly recommended)")
    ap.add_argument("--cog", type=float, nargs=3, default=[0, 0, 50], help="centre of mass, mm from the flange")
    ap.add_argument("--friction", type=float, default=0.3, help="starting friction coefficient for all joints")
    args = ap.parse_args()

    with connect(args.ip, args.sim, args.viewer) as robot:
        sdk = robot.robot
        time.sleep(0.5)
        st = read_status(sdk)
        if st["program_state"] in (2, 3) or st["robot_state"] == 2 or st["fault"] != (0, 0):
            raise SystemExit(f"Not now: program running, arm moving or fault {st['fault']} "
                             "(fairino_check.py --reset --manual)")
        err, lim = sdk.GetJointSoftLimitDeg()
        v = [float(x) for x in lim] if err == 0 and lim else [-175, 175] * 6
        limits = [(v[2 * i], v[2 * i + 1]) for i in range(6)]
        coeff = [float(np.clip(args.friction, 0, 1))] * 6
        mass = args.payload
        if mass is None:
            print("No --payload given: the controller keeps its current payload (was 0 kg = arm may sag/drift).")
        print("Drag mode will turn ON: the arm becomes free. HOLD IT.")
        if not confirm(args, "Type 'yes' to continue: "):
            return
        if mass is not None:
            robot.set_payload(mass, np.asarray(args.cog, float) / 1000.0)
        print("FrictionCompensationOnOff(1):", sdk.FrictionCompensationOnOff(1),
              " SetFrictionValue_level:", sdk.SetFrictionValue_level(coeff))
        print("Mode(1):", sdk.Mode(1), " DragTeachSwitch(1):", sdk.DragTeachSwitch(1))
        try:
            while True:
                print(f"friction {' '.join(f'{c:.1f}' for c in coeff)} | payload {mass if mass is not None else '?'} kg")
                cmd = input("> ").strip().lower()
                old = list(coeff)
                if cmd in ("q", "quit", "exit"):
                    break
                if cmd == "?":
                    show(robot, sdk, limits)
                    continue
                try:
                    if cmd in ("+", "-"):
                        coeff = [float(np.clip(c + (0.1 if cmd == "+" else -0.1), 0, 1)) for c in coeff]
                    elif cmd.startswith("j") and len(cmd.split()) == 2:
                        j, val = cmd.split()
                        coeff[int(j[1:]) - 1] = float(np.clip(float(val), 0, 1))
                    elif cmd.startswith("p "):
                        mass = float(cmd.split()[1])
                        robot.set_payload(mass, np.asarray(args.cog, float) / 1000.0)
                        print("  payload set (if it doesn't change the feel, toggle: q and start again)")
                    elif cmd:
                        coeff = [float(np.clip(float(cmd), 0, 1))] * 6
                except (ValueError, IndexError):
                    print("  ? commands: + - 0.5 j2 0.7 p 1.3 ? q")
                    continue
                if coeff != old:
                    print("  SetFrictionValue_level:", sdk.SetFrictionValue_level(coeff))
                show(robot, sdk, limits)
        except (KeyboardInterrupt, EOFError):
            print()
        finally:
            print("DragTeachSwitch(0):", sdk.DragTeachSwitch(0))
            time.sleep(0.5)
            sdk.FrictionCompensationOnOff(0)
            if read_status(sdk)["fault"] != (0, 0):
                print("fault", read_status(sdk)["fault"], "-> ResetAllError:", sdk.ResetAllError())
            set_manual(sdk)
        same = len(set(coeff)) == 1
        fr = f"{coeff[0]:.1f}" if same else " ".join(f"{c:.1f}" for c in coeff)
        pl = f"--payload {mass} --cog {' '.join(f'{c:g}' for c in args.cog)} " if mass is not None else ""
        print(f"\nFor the handshake:  uv run python scripts/handshake.py {pl}--friction {fr}")


if __name__ == "__main__":
    main()
