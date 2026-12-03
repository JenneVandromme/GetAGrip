"""List, inspect and run Lua programs that live on the Fairino controller, from code.

    uv run python scripts/fairino_lua.py                      # list programs + show the loaded one (read only)
    uv run python scripts/fairino_lua.py --show test3.lua     # download it to logs/lua/ and print it (read only)
    uv run python scripts/fairino_lua.py --run test3.lua      # run it (asks "yes" first)

--run does the same safety checks as fairino_check.py (no program running, not in drag mode,
e-stop released, no fault, arm standing still), then: SetSpeed(<speed>%) -> Mode(0) automatic
-> ProgramLoad -> ProgramRun, waits until the program finishes, and returns to manual mode.
Ctrl+C stops the program. Keep the e-stop in your hand.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from fairino_check import (DEFAULT_IP, PROGRAM_STATE, connect, print_status, problems_before_moving, read_status,
                           set_manual)

LUA_DIR_ON_ROBOT = "/fruser/"
LOCAL_DIR = Path(__file__).resolve().parents[1] / "logs" / "lua"


def lua_names(sdk) -> list[str] | None:
    """Program names on the controller, or None if this controller version can't list them."""
    try:
        err, _, names = sdk.GetLuaList()
    except Exception as e:  # older controllers: xmlrpc Fault "Method 'GetLuaListPrepare' not defined"
        print(f"(this controller can't list programs: {e})")
        return None
    if err != 0:
        print(f"(listing programs failed with error code {err})")
        return None
    return names or []


def download(sdk, name: str) -> Path | None:
    """Download a program for reading, or None if this controller version doesn't support it."""
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        err = sdk.LuaDownLoad(name, str(LOCAL_DIR) + "/")
    except Exception as e:
        print(f"(this controller can't download programs: {e})")
        return None
    path = LOCAL_DIR / name
    if err != 0 or not path.exists():
        print(f"(downloading {name} failed, error code {err})")
        return None
    return path


def check_points(sdk, lua_text: str) -> bool:
    """Look up every point used in PTP(...) / Lin(...) calls and compare it to the joint soft limits.

    Prints one line per point. Returns True if all points look OK. Read only.
    """
    import re

    names = list(dict.fromkeys(re.findall(r"\b(?:PTP|Lin|MoveJ|MoveL)\(\s*([A-Za-z_]\w*)", lua_text)))
    if not names:
        print("(no named points found in the program)")
        return True
    err, lim = sdk.GetJointSoftLimitDeg()
    limits = None
    if err == 0 and lim:
        vals = [float(v) for v in lim]
        limits = [(vals[2 * i], vals[2 * i + 1]) for i in range(6)]  # [(j1min, j1max), ...]
        print("joint soft limits [deg]:", ", ".join(f"J{i + 1} {lo:.0f}..{hi:.0f}" for i, (lo, hi) in enumerate(limits)))
    else:
        print(f"(could not read joint limits, error {err})")

    ok = True
    print(f"{'point':<10} {'J1':>7} {'J2':>7} {'J3':>7} {'J4':>7} {'J5':>7} {'J6':>7}  problem")
    for n in names:
        try:
            res = sdk.GetRobotTeachingPoint(n)
        except Exception as e:
            print(f"{n:<10} could not read: {e}")
            ok = False
            continue
        if not isinstance(res, tuple) or res[0] != 0 or res[1] is None:
            print(f"{n:<10} could not read (result {res})")
            ok = False
            continue
        joints = [float(v) for v in res[1][6:12]]
        bad = []
        if limits:
            bad = [f"J{i + 1} {j:.1f} outside {lo:.0f}..{hi:.0f}" for i, (j, (lo, hi)) in enumerate(zip(joints, limits))
                   if not lo <= j <= hi]
        ok = ok and not bad
        print(f"{n:<10} " + " ".join(f"{j:7.1f}" for j in joints) + ("  <-- " + "; ".join(bad) if bad else ""))
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip", default=DEFAULT_IP)
    p.add_argument("--show", metavar="NAME.lua", help="download a program and print it (read only)")
    p.add_argument("--run", metavar="NAME.lua", help="run this program on the robot")
    p.add_argument("--speed", type=int, default=10, help="global speed override in %% (default 10, 1..100)")
    p.add_argument("--allow-unchecked-points", action="store_true",
                   help="run even if the program's points could not be read/checked from code")
    args = p.parse_args()
    if not 1 <= args.speed <= 100:
        raise SystemExit("--speed must be between 1 and 100 %")

    with connect(args.ip) as robot:
        sdk = robot.robot
        time.sleep(0.5)
        names = lua_names(sdk)
        if names is not None:
            print("\nPrograms on the controller:", ", ".join(sorted(names)) or "(none)")
        print("Currently loaded:", sdk.GetLoadedProgram())

        name = args.show or args.run
        if name is None:
            print("\nRead only. Use --show NAME.lua to read one, --run NAME.lua to run it.")
            return
        if not name.endswith(".lua"):
            name += ".lua"
        if names is not None and name not in names:
            raise SystemExit(f"\n'{name}' is not on the controller. Pick one of the names above.")

        path = download(sdk, name)
        points_ok = True
        if path is not None:
            text = path.read_text(errors="replace")
            print(f"\n----- {name} (saved to {path}) -----")
            print(text)
            print("-" * 40)
            points_ok = check_points(sdk, text)
        else:
            print(f"\nCould not read {name} from code. Check its contents yourself before running it.")
        if args.show:
            return

        st = read_status(sdk)
        print_status(st)
        issues = problems_before_moving(st)
        if not points_ok and not args.allow_unchecked_points:
            issues.append("program points are outside the joint limits or unreadable (see table above); "
                          "if you are SURE they are fine, add --allow-unchecked-points")
        if not issues:
            q = robot.get_joint_configuration()
            time.sleep(1.0)
            if np.degrees(np.abs(robot.get_joint_configuration() - q)).max() > 0.2:
                issues.append("the arm moved in the last second: someone else is moving it")
        if issues:
            print("\nNOT running, because:")
            for i in issues:
                print("  -", i)
            return

        print(f"\nAbout to: set speed {args.speed}%, switch to AUTOMATIC mode, load and RUN {name}.")
        print("Read the program above: the first motion goes from where the arm is NOW to its first point.")
        print("Area clear? E-stop in hand? Ctrl+C stops the program.")
        if input("Type 'yes' to continue: ").strip().lower() != "yes":
            print("Aborted, nothing was sent.")
            return

        if sdk.SetSpeed(args.speed) != 0:
            raise SystemExit("SetSpeed failed, nothing moved.")
        if st["mode"] != 0:
            err = sdk.Mode(0)
            if err != 0:
                raise SystemExit(f"Switching to automatic mode was refused (error {err}). Nothing moved.")
        try:
            err = sdk.ProgramLoad(LUA_DIR_ON_ROBOT + name)
            if err != 0:
                raise RuntimeError(f"ProgramLoad returned error code {err}")
            loaded = sdk.GetLoadedProgram()
            if name not in str(loaded):
                raise RuntimeError(f"controller loaded {loaded}, not {name}: refusing to run")
            err = sdk.ProgramRun()
            if err != 0:
                raise RuntimeError(f"ProgramRun returned error code {err}")
            # Wait for the controller to report the program as started (it can take a moment) ...
            t0 = time.time()
            started = False
            while time.time() - t0 < 5.0:
                st_now = read_status(sdk)
                if st_now["program_state"] in (2, 3) or st_now["robot_state"] == 2:
                    started = True
                    break
                if st_now["fault"] != (0, 0):
                    break
                time.sleep(0.05)
            print("Running..." if started else "Program did not report as started within 5 s.")
            # ... then wait until it has really finished (program stopped AND arm standing still).
            t_start = time.time()
            while started:
                st_now = read_status(sdk)
                if st_now["program_state"] not in (2, 3) and st_now["robot_state"] != 2:
                    break
                time.sleep(0.2)
            final = read_status(sdk)
            print(f"Program ended after {time.time() - t_start:.1f} s: "
                  f"{PROGRAM_STATE.get(final['program_state'], final['program_state'])}, fault {final['fault']}")
        except KeyboardInterrupt:
            sdk.ProgramStop()
            print("Stopped by Ctrl+C.")
        except Exception:
            sdk.ProgramStop()
            raise
        finally:
            final = read_status(sdk)
            if final["fault"] != (0, 0):
                print(f"Controller fault {final['fault']}: look it up, then clear it with "
                      "`uv run python scripts/fairino_check.py --reset --manual`")
            set_manual(sdk)


if __name__ == "__main__":
    main()
