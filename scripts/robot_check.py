"""Is this machine ready to drive the real FR3? Prints a PASS / WARN / FAIL checklist.

    uv run python scripts/robot_check.py --robot-ip 172.16.0.2
    uv run python scripts/robot_check.py --robot-ip 172.16.0.2 --home-gripper   # moves the fingers!

Read-only by default: it connects with RealtimeConfig.kIgnore just to read
the state, and never commands the arm.
"""

import _common  # noqa: F401

import argparse
import os
import platform
import re
import shutil
import socket
import subprocess
import sys

from robot.factory import DEFAULT_ROBOT_IP

RESULTS: list[tuple[str, str, str]] = []


def report(status: str, name: str, detail: str = "") -> None:
    RESULTS.append((status, name, detail))
    color = {"PASS": "\033[32m", "WARN": "\033[33m", "FAIL": "\033[31m", "INFO": "\033[36m"}.get(status, "")
    print(f"  {color}[{status}]\033[0m {name}" + (f"  -  {detail}" if detail else ""))


def run(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


def check_system() -> None:
    print("\nSystem")
    is_linux = sys.platform.startswith("linux")
    report("PASS" if is_linux else "FAIL", "OS is Linux", platform.platform())
    report("PASS" if sys.version_info >= (3, 11) else "FAIL", "Python >= 3.11", sys.version.split()[0])
    if not is_linux:
        return
    rt_flag = open("/sys/kernel/realtime").read().strip() if os.path.exists("/sys/kernel/realtime") else "0"
    kver = platform.uname().version
    is_rt = rt_flag == "1" or "PREEMPT_RT" in kver
    report("PASS" if is_rt else "WARN", "Real-time kernel (PREEMPT_RT)",
           kver if is_rt else "not RT -> use --no-rt (RealtimeConfig.kIgnore, less stable)")
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_RTPRIO)
        report("PASS" if soft >= 90 or soft == resource.RLIM_INFINITY else "WARN", "RT priority limit (ulimit -r)",
               f"{soft} (need >= 90 for kEnforce: add user to a 'realtime' group, see docs/WORKFLOW.md)")
    except Exception:
        pass
    gov = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
    if os.path.exists(gov):
        g = open(gov).read().strip()
        report("PASS" if g == "performance" else "WARN", "CPU governor", f"{g} (performance recommended)")


def check_pylibfranka():
    print("\npylibfranka")
    try:
        import pylibfranka

        report("PASS", "pylibfranka importable", f"version {getattr(pylibfranka, '__version__', '?')}")
        return pylibfranka
    except ImportError as e:
        report("FAIL", "pylibfranka importable", f"{e}. Install: uv sync --extra robot")
        return None


def check_network(ip: str) -> bool:
    print(f"\nNetwork to robot {ip}")
    if sys.platform.startswith("linux") and shutil.which("ip"):
        route = run(["ip", "route", "get", ip])
        m = re.search(r"dev (\S+)", route)
        dev = m.group(1) if m else "?"
        wifi = dev.startswith("wl")
        report("WARN" if wifi or dev == "?" else "PASS", "Route to robot uses a wired interface",
               f"dev {dev}" + ("  <- Wi-Fi! Use the direct Ethernet cable" if wifi else ""))
    count_flag = "-n" if sys.platform == "win32" else "-c"
    out = run(["ping", count_flag, "5", ip], timeout=10)
    lat = re.findall(r"time[=<]([\d.]+)", out)
    if lat:
        avg = sum(map(float, lat)) / len(lat)
        report("PASS" if avg < 1.0 else "WARN", "Ping", f"avg {avg:.2f} ms over {len(lat)} replies (want < 1 ms)")
    else:
        report("FAIL", "Ping", "no reply: cable? static IP on the robot interface? robot powered on?")
    ok = False
    for port, what in ((443, "Desk web UI (https)"), (1337, "FCI command port")):
        try:
            with socket.create_connection((ip, port), timeout=2):
                report("PASS", f"TCP {port} open", what)
                ok = True
        except OSError as e:
            report("WARN" if port == 443 else "FAIL", f"TCP {port} open", f"{what}: {e}")
    return ok


def check_robot(plf, ip: str, home_gripper: bool) -> None:
    print("\nRobot (read-only, RealtimeConfig.kIgnore)")
    try:
        robot = plf.Robot(ip, plf.RealtimeConfig.kIgnore)
        state = robot.read_once()
        report("PASS", "Connected to FCI", f"robot_mode={state.robot_mode}")
        if "Reflex" in str(state.robot_mode):
            report("WARN", "Robot in Reflex", f"last errors: {state.last_motion_errors}. Run automatic_error_recovery")
        if "UserStopped" in str(state.robot_mode):
            report("WARN", "User stop pressed", "release the external activation device")
        try:
            import numpy as np

            from robot.kinematics import Kinematics
            from robot.transforms import column_major_to_matrix

            ours = Kinematics().fk(np.asarray(state.q))[0]
            theirs = column_major_to_matrix(state.O_T_EE)[:3, 3]
            err = float(np.linalg.norm(ours - theirs)) * 1000
            report("PASS" if err < 10 else "WARN", "Our FK matches O_T_EE", f"{err:.1f} mm (EE configured in Desk?)")
        except Exception as e:
            report("WARN", "FK consistency check", str(e))
    except Exception as e:
        report("FAIL", "Connected to FCI", f"{type(e).__name__}: {e}  (FCI activated in Desk? brakes open? version match?)")

    print("\nGripper")
    try:
        g = plf.Gripper(ip)
        s = g.read_once()
        report("PASS", "Gripper responds", f"width={s.width * 1000:.1f} mm  max={s.max_width * 1000:.1f} mm  T={s.temperature} C")
        if home_gripper:
            if input("Home the gripper now? The fingers WILL move. Type yes: ").strip().lower() == "yes":
                report("PASS" if g.homing() else "FAIL", "Gripper homing")
    except Exception as e:
        report("FAIL", "Gripper responds", f"{type(e).__name__}: {e}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot-ip", default=DEFAULT_ROBOT_IP)
    ap.add_argument("--home-gripper", action="store_true", help="also run gripper homing (moves fingers)")
    args = ap.parse_args()

    print(f"=== Robot readiness check ({socket.gethostname()}) ===")
    check_system()
    plf = check_pylibfranka()
    reachable = check_network(args.robot_ip)
    if plf is not None and reachable:
        check_robot(plf, args.robot_ip, args.home_gripper)

    fails = [r for r in RESULTS if r[0] == "FAIL"]
    warns = [r for r in RESULTS if r[0] == "WARN"]
    print("\n=== Summary ===")
    print(f"  {len(RESULTS) - len(fails) - len(warns)} pass, {len(warns)} warn, {len(fails)} fail")
    if fails:
        print("  NOT READY. Fix the FAIL items above (see docs/WORKFLOW.md).")
    elif warns:
        print("  Usable, with warnings. Non-RT kernel -> run demos with --no-rt.")
    else:
        print("  READY.")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
