"""Test a grasp flow step by step: the arm goes into position, then YOU trigger the grip and the release.

    scrape (flat objects): hover -> open fingers -> descend to table -> [y] compensated close -> lift -> [y] release
    cup:                   hover -> open fingers -> move towards cup -> [y] grab cup        -> lift -> [y] release

Release = open both fingers. --no-lift skips the lift (grip and release at the grasp pose).
Type q at a prompt (or Ctrl+C) to stop; the arm always ends in manual mode.

    uv run python scripts/test_grasp_flow.py --flow cup --xy 0.40 -0.20 --table-z 0.0
    uv run python scripts/test_grasp_flow.py --flow scrape --object bord --xy 0.30 -0.40 --table-z 0.0 --hover-mm 20
    uv run python scripts/test_grasp_flow.py --flow cup --xy 0.40 -0.20 --sim          # simulator, no gripper
    uv run python scripts/test_grasp_flow.py --flow scrape --no-arm   # no arm/camera: you move the gripper by hand
    uv run python scripts/test_grasp_flow.py --flow lid --no-arm      # lid: like scrape, close to 52 %, release left, right, flick
    uv run python scripts/test_grasp_flow.py --flow lid2 --no-arm     # lid v2 by hand
    uv run python scripts/test_grasp_flow.py --flow lid2 --xy 0.15 -0.45 --cup-xy 0.25 -0.40 --table-z -0.0702
        lid v2 = lid onto the cup: hover -> open -> down (open tips 6 mm above table) -> [y] close to 52 % at
        20 %/s (arm only rises) -> lift -> over the cup -> 1 cm above the rim -> [y] release both at max speed
        -> up 5 cm -> close fully -> tap (quickly down 5 cm and back up). --xy = lid (no lid detection yet).
Without --flow the script asks which flow to run.
"""

import _common  # noqa: F401

import argparse
import time
from types import SimpleNamespace

import numpy as np

from fairino_check import confirm, connect, print_status, read_status
from fairino_finger_close import armed, preflight, save_log
from tasks.hard_code_per_object import (
    CupGraspPlan,
    ScrapeGraspConfig,
    _load_target_from_args,
    _wait_move,
    approach_cup,
    check_plan_reachability,
    compensated_close,
    descend_to_table,
    grab_cup,
    lift,
    move_to_hover,
    open_fingers,
    LID_CLOSE_PCT,
    release_lid,
    release_both_fast,
    move_vertical,
    close_fingers,
    tap,
    LID2_UP_M,
    LID2_TAP_M,
    LID2_CLOSE_SPEED,
    print_plan,
    LidOnCupPlan,
    carry_lid_over_cup,
    close_on_lid,
)


def wait_for_y(what: str) -> None:
    """Block until the user types y; q aborts (KeyboardInterrupt -> armed() stops the arm)."""
    while True:
        ans = input(f"  Type y to {what} (q = stop): ").strip().lower()
        if ans == "y":
            return
        if ans == "q":
            raise KeyboardInterrupt


class HandArm:
    """Stand-in for the arm (--no-arm): every arm move waits for you to do it by hand and press Enter."""

    def __init__(self) -> None:
        self.T = np.eye(4)

    def _by_hand(self, T):
        input("    (by hand) do this step, then press Enter ")
        self.T = np.asarray(T, dtype=float)
        return SimpleNamespace(wait=lambda timeout=None: SimpleNamespace(name="SUCCEEDED"))

    def move_to_tcp_pose(self, T, **_):
        return self._by_hand(T)

    def move_linear_to_tcp_pose(self, T, **_):
        return self._by_hand(T)

    def get_tcp_pose(self):
        return self.T


def run_scrape(robot, plan, gripper, cfg, args, q_hover, release=open_fingers) -> list[tuple]:
    print("  -> hover");                 move_to_hover(robot, plan, cfg, q_hover)
    print("  -> open fingers");          open_fingers(gripper, plan.comp.start)
    print("  -> descend to table");      descend_to_table(robot, plan, cfg)
    wait_for_y("CLOSE (compensated close)")
    log: list[tuple] = []
    if args.no_arm:  # no arm to compensate: just close both fingers at the compensated-close speed
        if gripper is not None:
            gripper.set_speed(cfg.finger_speed)
            gripper.set_both(plan.comp.end, plan.comp.end)
    elif args.sim and gripper is None:  # sim without gripper: step straight to the post-close pose
        _wait_move(robot.move_linear_to_tcp_pose(plan.comp.pose_at(plan.comp.duration),
                                                 linear_speed=cfg.linear_speed), "sim_close", cfg.move_timeout_s)
    else:
        log = compensated_close(robot, gripper, plan, cfg)
    if not args.no_lift:
        print("  -> lift");              lift(robot, cfg, rotation=plan.T_touch[:3, :3])
    wait_for_y({open_fingers: "RELEASE (open fingers)", release_both_fast: "RELEASE (both at max speed)"}
               .get(release, "RELEASE (left first, then right)"))
    release(gripper)
    return log


def run_cup(robot, plan, gripper, cfg, args, q_hover) -> list[tuple]:
    print("  -> hover");                 move_to_hover(robot, plan, cfg, q_hover)
    print("  -> open fingers");          open_fingers(gripper)
    print("  -> move towards cup");      approach_cup(robot, plan, cfg)
    wait_for_y("GRAB the cup")
    grab_cup(gripper)
    if not args.no_lift:
        print("  -> lift");              lift(robot, cfg, rotation=plan.T_grasp[:3, :3])
    wait_for_y("RELEASE (open fingers)")
    open_fingers(gripper)
    return []


def run_lid(robot, plan, gripper, cfg, args, q_hover) -> list[tuple]:
    """Lid: like the scrape flow, but closes to ``LID_CLOSE_PCT`` (cfg) and releases with ``release_lid``."""
    return run_scrape(robot, plan, gripper, cfg, args, q_hover, release=release_lid)


def run_lid2(robot, plan: LidOnCupPlan, gripper, cfg, args, q_hover) -> list[tuple]:
    """Lid v2 = lid onto the cup (``execute_lid_on_cup`` with a y before the grab and before the release)."""
    print("  -> hover over the lid");   move_to_hover(robot, plan, cfg, q_hover)
    print("  -> open fingers");         open_fingers(gripper)
    print("  -> down: open fingertips 6 mm above the table"); descend_to_table(robot, plan, cfg)
    wait_for_y(f"CLOSE on the lid ({plan.comp.end:g} % at {plan.comp.speed:g} %/s)")
    log: list[tuple] = []
    if args.no_arm:  # no arm to rise: just close the fingers at the lid speed
        if gripper is not None:
            gripper.set_speed(plan.comp.speed)
            gripper.set_both(plan.comp.end, plan.comp.end)
    elif args.sim and gripper is None:  # sim without gripper: step straight to the post-close pose
        _wait_move(robot.move_linear_to_tcp_pose(plan.comp.pose_at(plan.comp.duration),
                                                 linear_speed=cfg.linear_speed), "sim_close", cfg.move_timeout_s)
    else:
        log = close_on_lid(robot, gripper, plan, cfg)
    print("  -> lift, over the cup, down to 1 cm above the rim"); carry_lid_over_cup(robot, plan, cfg)
    wait_for_y("RELEASE (both at max speed)")
    release_both_fast(gripper)
    print(f"  -> up {LID2_UP_M * 100:g} cm");        move_vertical(robot, LID2_UP_M, cfg, step_name="lid2_up")
    print("  -> close both fingers fully");          close_fingers(gripper)
    print(f"  -> tap: quickly down {LID2_TAP_M * 100:g} cm and back up")
    tap(robot, cfg)
    return log


FLOWS = {"scrape": run_scrape, "cup": run_cup, "lid": run_lid, "lid2": run_lid2}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flow", choices=tuple(FLOWS), help="which flow to test (asked if omitted)")
    p.add_argument("--object", default=None, help="scrape: bord / onderlegger / serviette (default bord)")
    p.add_argument("--xy", type=float, nargs=2, metavar=("X", "Y"), help="object centre in robot base frame [m]")
    p.add_argument("--cup-xy", type=float, nargs=2, metavar=("X", "Y"), help="lid2: cup centre to put the lid on [m]")
    p.add_argument("--table-z", type=float, default=None,
                   help="table surface z [m] (default: from --from-json, else vision/calib/table.json, else 0.0)")
    p.add_argument("--yaw-deg", type=float, default=None, help="serviette long-axis yaw [deg]")
    p.add_argument("--from-json", default=None, help="take the object from logs/objects.json instead of --xy")
    p.add_argument("--hover-mm", type=float, default=0.0, help="scrape: stop this many mm above the table (first test: 20)")
    p.add_argument("--no-lift", action="store_true", help="don't lift between grip and release")
    p.add_argument("--no-arm", action="store_true", help="no arm/camera: gripper only, you do the arm moves by hand")
    p.add_argument("--ip", default="192.168.58.2")
    p.add_argument("--sim", action="store_true", help="simulated arm, no gripper")
    p.add_argument("--viewer", action="store_true", help="with --sim: MuJoCo viewer")
    p.add_argument("--no-gripper", action="store_true", help="don't connect to the Halberd")
    p.add_argument("--gripper-name", default="MEGAGRIPPER")
    p.add_argument("--speed", type=int, default=30, help="Fairino global speed %% (default 30)")
    args = p.parse_args()

    while args.flow is None:
        ans = input("Which flow? [s]crape (flat object) / [c]up / [l]id / lid[2]: ").strip().lower()
        args.flow = {"s": "scrape", "c": "cup", "l": "lid", "2": "lid2"}.get(ans, ans if ans in FLOWS else None)
    label = "cup" if args.flow == "cup" else (args.object or "bord")
    if args.flow == "cup" and args.object and args.object not in ("cup", "coffee_cup"):
        raise SystemExit("--flow cup only grabs a cup: drop --object")
    if args.flow == "lid":
        if not args.no_arm:
            raise SystemExit("--flow lid: by hand only (--no-arm); the lid on the arm is --flow lid2")
        label = "bord"  # by hand only the finger steps matter; reuse a flat-object plan
    if args.flow == "lid2":
        label = "lid"
        if args.no_arm and args.cup_xy is None:
            args.cup_xy = (0.30, -0.30)  # dummy: by hand only the order of the steps matters
        if args.cup_xy is None and args.from_json is None:
            raise SystemExit("--flow lid2: give the cup position with --cup-xy X Y")
    if args.xy is None and (args.from_json is None or args.flow == "lid2"):
        if not args.no_arm:
            raise SystemExit("Give --xy X Y (or --from-json logs/objects.json)" if args.flow != "lid2"
                             else "--flow lid2: give the lid position with --xy X Y (no lid detection yet)")
        args.xy = (0.40, -0.20)  # dummy position: only the order of the steps matters by hand

    if args.table_z is None:
        if args.from_json:
            from vision.api import load_json

            _objs = load_json(args.from_json)
            args.table_z = float(_objs[0].table_z) if _objs else 0.0
        else:
            from vision.calibration import DEFAULT_CALIB, TableCalibration

            args.table_z = float(TableCalibration.load(DEFAULT_CALIB).table_z) if DEFAULT_CALIB.exists() else 0.0

    cfg = ScrapeGraspConfig(surface_z_offset_m=args.hover_mm / 1000.0,
                            finger_end_pct=LID_CLOSE_PCT if args.flow in ("lid", "lid2") else 100.0,
                            finger_speed=LID2_CLOSE_SPEED if args.flow == "lid2" else 150.0)
    target_args = SimpleNamespace(camera=None, from_json=args.from_json, object=label, xy=args.xy,
                                  table_z=args.table_z, yaw_deg=args.yaw_deg, cup_xy=args.cup_xy)

    if args.no_arm:
        run_by_hand(args, cfg, target_args)
        return

    with connect(args.ip, args.sim, args.viewer) as robot:
        sdk = robot.robot
        time.sleep(0.5)
        st = read_status(sdk)
        print_status(st)

        arm_xy = np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
        plan = _load_target_from_args(target_args, arm_xy=arm_xy, cfg=cfg)
        if (args.flow == "cup") != isinstance(plan, CupGraspPlan) or (args.flow == "lid2") != isinstance(plan, LidOnCupPlan):
            raise SystemExit(f"Selected object {plan.label!r} does not match --flow {args.flow}")
        print()
        print_plan(plan, cfg)

        q_hover, issues = check_plan_reachability(robot, plan)
        issues += preflight(robot, st)
        if issues:
            print("\nNOT moving, because:")
            for issue in issues:
                print("  -", issue)
            return

        print(f"\nAbout to run the {args.flow} flow at {args.speed}% speed; you type y to grip and y to release.")
        print("Area clear? E-stop in hand? Ctrl+C stops.")
        if not confirm(args):
            print("Aborted, nothing was sent.")
            return

        gripper = None
        log: list[tuple] = []
        try:
            if not args.no_gripper:
                from robot.gripper_node import connect_gripper

                gripper = connect_gripper(args.gripper_name, sim=args.sim)
            run = FLOWS[args.flow]
            with armed(sdk, args.speed, gripper):
                log = run(robot, plan, gripper, cfg, args, q_hover)
            print("Done.")
        except KeyboardInterrupt:
            print("Stopped.")
        finally:
            if log:
                save_log(log, SimpleNamespace(period=cfg.period))
            if gripper is not None:
                gripper.disconnect()


def run_by_hand(args, cfg, target_args) -> None:
    """--no-arm: gripper over BLE (or persistent gripper_node), arm steps done by hand."""
    from robot.gripper_node import connect_gripper

    plan = _load_target_from_args(target_args, arm_xy=None, cfg=cfg)
    gripper = None
    if not args.no_gripper:
        gripper = connect_gripper(args.gripper_name, sim=args.sim)
    print(f"\n{args.flow} flow by hand (fingers will move; keep your fingers clear of the jaws).")
    try:
        FLOWS[args.flow](HandArm(), plan, gripper, cfg, args, None)
        print("Done.")
    except KeyboardInterrupt:
        if gripper is not None:
            gripper.stop()
        print("Stopped.")
    finally:
        if gripper is not None:
            gripper.disconnect()


if __name__ == "__main__":
    main()
