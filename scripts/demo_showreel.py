"""Thin CLI launcher for the 5-Act Barista & Butler Judge Showreel (sim or real Fairino FR3).

Run full timed showreel in MuJoCo simulation (spawns objects + lid automatically):
    uv run python scripts/demo_showreel.py --sim --yes --acts greet,set_table,cap_cup,cleanup

Dry-run any combination of acts with zero hardware:
    uv run python scripts/demo_showreel.py --dry-run --acts set_table,cap_cup,cleanup

Run ONLY the Lid-on-Cup party trick on real hardware (asks 'yes' before moving):
    uv run python scripts/demo_showreel.py --ip 192.168.58.2 --acts cap_cup --lid-xy 0.05 -0.32 --cup-xy 0.14 -0.44
"""

from __future__ import annotations

try:
    import _common  # noqa: F401
except ImportError:
    from scripts import _common  # noqa: F401

import argparse
import time

from fairino_check import confirm, connect, print_status, read_status
from fairino_finger_close import armed, preflight

from robot.gripper_node import connect_gripper
from sim.fairino.sim_objects import default_table_z, get_sim_seen_objects, spawn_barista_set
from tasks.choreography import ALL_ACTS, BARISTA_CUP_TARGET, DEFAULT_LID_XY, BaristaShowreel
from tasks.hard_code_per_object import ScrapeGraspConfig
from tasks.table_demo import TABLE_SETTING_TARGETS


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", default="greet,set_table,cap_cup,cleanup",
                   help=f"comma-separated acts from {','.join(ALL_ACTS)} (default: greet,set_table,cap_cup,cleanup)")
    p.add_argument("--sim", action="store_true", help="run on the Fairino MuJoCo simulator")
    p.add_argument("--viewer", action="store_true", help="with --sim: open MuJoCo viewer")
    p.add_argument("--ip", default="192.168.58.2", help="Fairino controller IP")
    p.add_argument("--camera", default=None, help="vision camera spec (default: 'sim' when --sim)")
    p.add_argument("--bus", action="store_true", help="publish live phase/prompt updates on the IPC bus")
    p.add_argument("--dry-run", action="store_true", help="print all act plans without moving hardware")
    p.add_argument("--yes", action="store_true", help="skip typed 'yes' safety confirmation")
    p.add_argument("--lid-xy", type=float, nargs=2, default=list(DEFAULT_LID_XY), metavar=("X", "Y"))
    p.add_argument("--cup-xy", type=float, nargs=2, default=None, metavar=("X", "Y"),
                   help="override cup XY for cap_cup act")
    p.add_argument("--hover-mm", type=float, default=0.0, help="safety hover above table_z [mm]")
    p.add_argument("--speed", type=int, default=60, help="Fairino speed override %% (default 60)")
    p.add_argument("--joint-speed", type=float, default=1.0, help="MoveJ speed [rad/s] (default 1.0)")
    p.add_argument("--linear-speed", type=float, default=0.15, help="MoveL speed [m/s] (default 0.15)")
    p.add_argument("--gripper-name", default="MEGAGRIPPER")
    p.add_argument("--no-gripper", action="store_true")
    args = p.parse_args()

    acts = tuple(a.strip() for a in args.acts.split(",") if a.strip())
    cfg = ScrapeGraspConfig(
        surface_z_offset_m=args.hover_mm / 1000.0,
        joint_speed=args.joint_speed,
        linear_speed=args.linear_speed,
    )

    # Use a cup target reachable for BOTH horizontal cup grasp AND top-down lid-on-cup
    targets = dict(TABLE_SETTING_TARGETS)
    if "cap_cup" in acts:
        targets["coffee_cup"] = BARISTA_CUP_TARGET

    bus = None
    if args.bus:
        from ipc.bus import connect_bus

        bus = connect_bus(name="demo_showreel")

    def _get_objects():
        if args.sim or args.dry_run or args.camera == "sim":
            return get_sim_seen_objects()
        from vision.api import ObjectLocator

        with ObjectLocator(args.camera or "zed") as loc:
            return loc.get_objects()

    if args.sim or args.dry_run:
        spawn_barista_set(lid_xy=tuple(args.lid_xy), cup_xy=(BARISTA_CUP_TARGET.x, BARISTA_CUP_TARGET.y))

    if args.dry_run:
        BaristaShowreel(
            None, None, _get_objects, targets=targets, lid_xy=tuple(args.lid_xy),
            cup_xy_override=tuple(args.cup_xy) if args.cup_xy else None,
            cfg=cfg, dry_run=True, bus=bus,
        ).run(acts)
        if bus is not None:
            bus.close()
        return

    with connect(args.ip, args.sim, args.viewer) as robot:
        sdk = robot.robot
        time.sleep(0.3 if args.sim else 0.5)
        st = read_status(sdk)
        print_status(st)
        issues = preflight(robot, st)
        if issues:
            print("NOT moving:", "; ".join(issues))
            return
        print(f"\nAbout to run Barista Showreel acts={acts} (speed {args.speed}%). Area clear? E-stop in hand?")
        if not confirm(args):
            print("Aborted.")
            return

        gripper = None if args.no_gripper else connect_gripper(args.gripper_name, sim=args.sim, bus=bus)
        try:
            with armed(sdk, args.speed, gripper):
                BaristaShowreel(
                    robot, gripper, _get_objects, targets=targets, lid_xy=tuple(args.lid_xy),
                    cup_xy_override=tuple(args.cup_xy) if args.cup_xy else None,
                    cfg=cfg, dry_run=False, bus=bus,
                ).run(acts)
        except KeyboardInterrupt:
            print("Showreel interrupted.")
        finally:
            if gripper is not None:
                gripper.disconnect()
            if bus is not None:
                bus.close()


if __name__ == "__main__":
    main()
