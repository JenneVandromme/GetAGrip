"""Day-2 Venue Morning Preflight: verify every hardware, calibration, bus, and IK precondition in < 5 s.

Run offline in sim (right at 7 AM before plugging into the Fairino):
    uv run python scripts/morning_preflight.py --sim

Run on site against the real Fairino FR3 (read-only — never commands motion):
    uv run python scripts/morning_preflight.py --ip 192.168.58.2
"""

from __future__ import annotations

try:
    import _common  # noqa: F401
except ImportError:
    from scripts import _common  # noqa: F401

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO = _common.REPO_ROOT


@dataclass
class CheckResult:
    area: str
    name: str
    status: str  # "PASS" | "WARN" | "FAIL"
    detail: str
    fix: str = ""


def check_offline_assets() -> list[CheckResult]:
    out: list[CheckResult] = []
    # Fairino MuJoCo model / URDF
    fairino_urdf = REPO / "sim" / "fairino" / "assets"
    has_assets = any(REPO.glob("**/fairino3*.urdf")) or any(Path.home().glob(".cache/**/fairino*")) or fairino_urdf.exists()
    try:
        from sim.fairino.model import Kinematics

        Kinematics()
        out.append(CheckResult("Assets", "Fairino URDF/MuJoCo model", "PASS", "Kinematics loads cleanly offline"))
    except Exception as exc:
        out.append(CheckResult("Assets", "Fairino URDF/MuJoCo model", "FAIL", str(exc),
                               "uv run python scripts/fetch_assets.py"))

    # MediaPipe hand landmarker
    mp_candidates = list(REPO.glob("**/*hand_landmarker*.task")) + list(Path.home().glob(".cache/**/*hand_landmarker*.task"))
    if mp_candidates:
        out.append(CheckResult("Assets", "MediaPipe hand_landmarker.task", "PASS", str(mp_candidates[0].name)))
    else:
        out.append(CheckResult("Assets", "MediaPipe hand_landmarker.task", "WARN",
                               "Not found locally (needed for live gestures)",
                               "uv run python scripts/fetch_assets.py"))

    # Dwengo firmware core
    dwengo_dir = REPO / "firmware" / "halberd" / ".dwengo"
    if dwengo_dir.exists():
        out.append(CheckResult("Assets", "Halberd PlatformIO core (.dwengo)", "PASS", "Cached for offline flashing"))
    else:
        out.append(CheckResult("Assets", "Halberd PlatformIO core (.dwengo)", "WARN",
                               "Not cached yet (needed for offline firmware rebuilds)",
                               "uv run pio run -d firmware/halberd"))
    return out


def check_calibrations_and_poses() -> list[CheckResult]:
    out: list[CheckResult] = []

    # 1. Firmware finger calibration
    try:
        from tasks.finger_compensation import ParallelogramFinger, firmware_servo_span_deg

        span = firmware_servo_span_deg()
        f = ParallelogramFinger()
        open_mm = 2.0 * float(f.tip(0.0)[0]) * 1000.0
        out.append(CheckResult("Calib", "Halberd fingers_calibration.h", "PASS",
                               f"span={span:.1f} deg, phi_open={f.phi_open_deg:.1f} deg, open_span={open_mm:.1f} mm"))
    except Exception as exc:
        out.append(CheckResult("Calib", "Halberd fingers_calibration.h", "FAIL", str(exc)))

    # 2. Fairino calibration.json (flag known finger_axis_deg vs -x discrepancy)
    cal_path = REPO / "sim" / "fairino" / "calibration.json"
    if cal_path.exists():
        cal = json.loads(cal_path.read_text())
        fdeg = float(cal.get("finger_axis_deg", 0.0))
        if abs(fdeg + 35.69) < 1.0:
            out.append(CheckResult(
                "Calib", "Fairino calibration.json", "WARN",
                f"finger_axis_deg={fdeg:.1f} deg (predates 15:20 remount to closing_axis='-x')",
                "uv run python scripts/fairino_fingers.py calibrate",
            ))
        else:
            out.append(CheckResult("Calib", "Fairino calibration.json", "PASS", f"finger_axis_deg={fdeg:.1f} deg"))
    else:
        out.append(CheckResult("Calib", "Fairino calibration.json", "FAIL", "Missing sim/fairino/calibration.json"))

    # 3. poses/touch2.json & poses/handshake.json
    try:
        from sim.fairino.model import Kinematics

        kin = Kinematics()
        cal = json.loads(cal_path.read_text()) if cal_path.exists() else {}
        limits = cal.get("soft_limits_deg")
    except Exception:
        kin, limits = None, None

    touch2 = REPO / "poses" / "touch2.json"
    if touch2.exists():
        q_deg = json.loads(touch2.read_text())["joints_deg"][0]
        detail = f"joints={[round(v, 1) for v in q_deg]}"
        status, fix = "PASS", ""
        if kin is not None:
            T = kin.fk(q_deg, "tcp")
            tilt = float(np.degrees(np.arccos(np.clip(-T[2, 2], -1.0, 1.0))))
            detail = f"TCP z={T[2, 3] * 1000:.1f} mm, tilt={tilt:.2f} deg"
            if tilt > 5.0:
                status, fix = "FAIL", "uv run python scripts/fairino_teach.py record touch2 --drag"
        out.append(CheckResult("Poses", "poses/touch2.json", status, detail, fix))
    else:
        out.append(CheckResult("Poses", "poses/touch2.json", "FAIL", "Missing",
                               "uv run python scripts/fairino_teach.py record touch2 --drag"))

    hs_path = REPO / "poses" / "handshake.json"
    if hs_path.exists():
        q_deg = json.loads(hs_path.read_text())["joints_deg"][0]
        margin = min(min(q - lo, hi - q) for q, (lo, hi) in zip(q_deg, limits)) if limits else 99.0
        if margin < 10.0:
            out.append(CheckResult("Poses", "poses/handshake.json", "WARN",
                                   f"min joint limit margin {margin:.1f} deg (< 10 deg)",
                                   "uv run python scripts/fairino_teach.py record handshake --drag"))
        else:
            out.append(CheckResult("Poses", "poses/handshake.json", "PASS", f"min limit margin {margin:.1f} deg"))
    else:
        out.append(CheckResult("Poses", "poses/handshake.json", "WARN",
                               "Not recorded yet (needed for real --handshake)",
                               "uv run python scripts/fairino_teach.py record handshake --drag"))

    # 4. Vision calibration
    tcal = REPO / "vision" / "calib" / "table.json"
    if tcal.exists():
        d = json.loads(tcal.read_text())
        rms = float(d.get("rms_error_mm", -1.0))
        has_T = d.get("T_base_cam") is not None
        st = "PASS" if (has_T and 0 <= rms <= 8.0) else "WARN"
        out.append(CheckResult("Vision", "vision/calib/table.json", st,
                               f"T_base_cam={'yes' if has_T else 'no'}, rms={rms:.2f} mm, table_z={d.get('table_z')}",
                               "" if st == "PASS" else "uv run python scripts/calibrate_touch.py"))
    else:
        out.append(CheckResult("Vision", "vision/calib/table.json", "WARN",
                               "Not calibrated yet (required for real ZED object localization)",
                               "uv run python scripts/calibrate_touch.py"))
    return out


def check_ipc_bus(bus_addr: str | None = None) -> list[CheckResult]:
    out: list[CheckResult] = []
    try:
        from ipc.bus import connect_bus

        with connect_bus(bus_addr, name="preflight", auto_start=False, connect_timeout=0.5) as bus:
            info = bus.info(timeout=1.0)
            svcs = info.get("services", {})
            out.append(CheckResult("Bus", "IPC broker (127.0.0.1:7667)", "PASS",
                                   f"{len(info.get('clients', []))} client(s), {len(svcs)} service(s)"))
            if "vision/scan_objects" in svcs:
                out.append(CheckResult("Bus", "perception_node", "PASS", f"registered by {svcs['vision/scan_objects']}"))
            else:
                out.append(CheckResult("Bus", "perception_node", "WARN", "not running",
                                       "uv run python scripts/perception_node.py --camera zed"))
            if "gripper/cmd" in svcs:
                g_st = bus.get_latest("gripper/state") or {}
                out.append(CheckResult("Bus", "gripper_node", "PASS",
                                       f"L={g_st.get('left', '?')}% R={g_st.get('right', '?')}% connected={g_st.get('connected', True)}"))
            else:
                out.append(CheckResult("Bus", "gripper_node", "WARN", "not running",
                                       "uv run python scripts/gripper_node.py --name MEGAGRIPPER"))
    except Exception:
        out.append(CheckResult("Bus", "IPC broker (127.0.0.1:7667)", "WARN",
                               "not running (auto-starts when nodes launch)",
                               "make perception-node   # and in a 2nd terminal: make gripper-node"))
    return out


def check_ik_plans(ip: str, sim: bool) -> list[CheckResult]:
    """Read-only IK + soft-limit audit of all SET_ORDER moves + LidOnCupPlan."""
    out: list[CheckResult] = []
    import sys

    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fairino_check import connect, read_status
    from sim.fairino.sim_objects import DEFAULT_DEMO_SPAWNS, default_table_z
    from tasks.hard_code_per_object import ScrapeGraspConfig, check_plan_reachability, plan_lid_on_cup
    from tasks.motion_executor import ObjectPose, _resolve_reachable_grasp_plan
    from tasks.table_demo import PLATE_ON_ONDERLEGGER_Z_M, SET_ORDER, TABLE_SETTING_TARGETS

    try:
        with connect(ip, sim=sim, viewer=False) as robot:
            st = read_status(robot.robot)
            fault = st.get("fault", (0, 0))
            if fault != (0, 0):
                out.append(CheckResult("Arm", f"Fairino ({'sim' if sim else ip})", "FAIL",
                                       f"active fault {fault}", "uv run python scripts/fairino_check.py --reset --manual"))
            else:
                out.append(CheckResult("Arm", f"Fairino ({'sim' if sim else ip})", "PASS",
                                       f"connected, fault=(0,0), mode={st.get('robot_mode')}"))

            tz = default_table_z()
            cfg = ScrapeGraspConfig()
            spawns = {lbl: ObjectPose(x, y, yaw) for lbl, x, y, yaw in DEFAULT_DEMO_SPAWNS}
            arm_xy = np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]

            for lbl in SET_ORDER:
                src = spawns[lbl]
                dst = TABLE_SETTING_TARGETS[lbl]
                p_stack = PLATE_ON_ONDERLEGGER_Z_M if lbl == "paper_plate" else 0.0
                try:
                    _resolve_reachable_grasp_plan(
                        robot, lbl, src, tz, arm_xy=arm_xy, stack_z_m=0.0,
                        to_pose=dst, place_stack_z_m=p_stack, cfg=cfg,
                    )
                    out.append(CheckResult("IK", f"Pick+Place {lbl}", "PASS",
                                           f"({src.x:+.2f},{src.y:+.2f}) -> ({dst.x:+.2f},{dst.y:+.2f})"))
                except Exception as exc:
                    out.append(CheckResult("IK", f"Pick+Place {lbl}", "FAIL", str(exc)))

            # Also verify PR #13 Lid-On-Cup plan reachability!
            cup_dst = TABLE_SETTING_TARGETS["coffee_cup"]
            lid_plan = plan_lid_on_cup((0.05, -0.35), (cup_dst.x, cup_dst.y), tz, arm_xy=arm_xy, cfg=cfg)
            _, lid_issues = check_plan_reachability(robot, lid_plan)
            if lid_issues:
                out.append(CheckResult("IK", "Lid-on-Cup plan", "WARN", "; ".join(lid_issues[:2])))
            else:
                out.append(CheckResult("IK", "Lid-on-Cup plan", "PASS",
                                       f"(+0.05,-0.35) -> cup ({cup_dst.x:+.2f},{cup_dst.y:+.2f})"))
    except Exception as exc:
        out.append(CheckResult("Arm", f"Fairino ({'sim' if sim else ip})", "FAIL", str(exc)))
    return out


def run_preflight(*, sim: bool = True, ip: str = "192.168.58.2", bus_addr: str | None = None,
                  skip_ik: bool = False) -> list[CheckResult]:
    results = []
    results += check_offline_assets()
    results += check_calibrations_and_poses()
    results += check_ipc_bus(bus_addr)
    if not skip_ik:
        results += check_ik_plans(ip=ip, sim=sim)
    return results


def print_report(results: list[CheckResult]) -> None:
    icons = {"PASS": "[PASS]", "WARN": "[WARN]", "FAIL": "[FAIL]"}
    print("\n=== GETAGRIP DAY-2 MORNING PREFLIGHT ===")
    for r in results:
        print(f"  {icons.get(r.status, r.status)} {r.area:6s} | {r.name:30s} | {r.detail}")
        if r.fix:
            print(f"         -> fix: {r.fix}")
    n_pass = sum(r.status == "PASS" for r in results)
    n_warn = sum(r.status == "WARN" for r in results)
    n_fail = sum(r.status == "FAIL" for r in results)
    print(f"\nSummary: {n_pass} PASS, {n_warn} WARN, {n_fail} FAIL\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim", action="store_true", help="verify IK against the Fairino MuJoCo simulator")
    p.add_argument("--ip", default="192.168.58.2", help="Fairino IP for real-arm read-only check")
    p.add_argument("--bus", default=None, help="IPC bus address host:port")
    p.add_argument("--skip-ik", action="store_true", help="skip arm/IK checks (files & bus only)")
    p.add_argument("--json", action="store_true", help="output machine-readable JSON")
    args = p.parse_args()

    results = run_preflight(sim=args.sim, ip=args.ip, bus_addr=args.bus, skip_ik=args.skip_ik)
    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print_report(results)
    if any(r.status == "FAIL" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
