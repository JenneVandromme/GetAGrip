"""Test a grasp flow step by step: the arm goes into position, then YOU trigger the grip and the release.

    scrape (flat objects): hover -> open fingers -> descend to table -> [y] compensated close -> lift -> [y] release
    cup:                   hover -> open fingers -> move towards cup -> [y] grab cup        -> lift -> [y] release

Release = open both fingers. --no-lift skips the lift (grip and release at the grasp pose).
Type q at a prompt (or Ctrl+C) to stop; the arm always ends in manual mode.

Target detection (when --xy and --from-json are omitted):
    REAL mode: uses the running `perception_node` on the IPC bus if available, else scans live from `--camera zed`.
    SIM mode:  scans the simulated table (`--camera sim`, auto-spawning the demo set if empty).

    uv run python scripts/test_grasp_flow.py --flow scrape --object bord --hover-mm 20  # live camera / perception_node
    uv run python scripts/test_grasp_flow.py --flow cup --hover-mm 20                   # live camera / perception_node
    uv run python scripts/test_grasp_flow.py --flow cup --xy 0.40 -0.20 --table-z 0.0   # manual XY (skips camera)
    uv run python scripts/test_grasp_flow.py --flow cup --sim                           # simulator + sim table objects
    uv run python scripts/test_grasp_flow.py --flow scrape --no-arm   # no arm/camera: you move the gripper by hand
    uv run python scripts/test_grasp_flow.py --flow lid --no-arm      # lid: like scrape, close to 52 %, release left, right, flick
    uv run python scripts/test_grasp_flow.py --flow lid2 --no-arm     # lid v2 by hand
    uv run python scripts/test_grasp_flow.py --flow lid2 --xy 0.15 -0.45 --cup-xy 0.25 -0.40 --table-z -0.0702
        lid v2 = lid onto the cup: hover -> open -> down (open tips 6 mm above table) -> [y] close to 52 % at
        20 %/s (arm only rises) -> lift -> over the cup -> 1 cm above the rim -> [y] release both at max speed
        -> up 5 cm -> close fully -> tap (quickly down 5 cm and back up). --xy = lid (cup detected live if --cup-xy omitted).
Without --flow the script asks which flow to run.
"""

import _common  # noqa: F401

import argparse
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from fairino_check import confirm, connect, print_status, read_status
from fairino_finger_close import armed, preflight, save_log
from tasks.hard_code_per_object import (
    CupGraspPlan,
    ScrapeGraspConfig,
    _print_detections,
    _select_object,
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
    plan_from_seen_object,
    plan_lid_on_cup,
    plan_object_grasp,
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


from fairino_check import big_joint_moves  # noqa: E402  (refuses big wrist swings: the model has no gripper)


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


def run_scrape(robot, plan, gripper, cfg, args, q_hover, release=open_fingers, q_path=None) -> list[tuple]:
    print("  -> hover");                 move_to_hover(robot, plan, cfg, q_hover, q_path=q_path)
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


def run_cup(robot, plan, gripper, cfg, args, q_hover, q_path=None) -> list[tuple]:
    print("  -> hover");                 move_to_hover(robot, plan, cfg, q_hover, q_path=q_path)
    print("  -> open fingers");          open_fingers(gripper)
    print("  -> move towards cup");      approach_cup(robot, plan, cfg)
    wait_for_y("GRAB the cup")
    grab_cup(gripper)
    if not args.no_lift:
        print("  -> lift");              lift(robot, cfg, rotation=plan.T_grasp[:3, :3], speed=cfg.cup_linear_speed)
    wait_for_y("RELEASE (open fingers)")
    open_fingers(gripper)
    return []


def run_lid(robot, plan, gripper, cfg, args, q_hover, q_path=None) -> list[tuple]:
    """Lid: like the scrape flow, but closes to ``LID_CLOSE_PCT`` (cfg) and releases with ``release_lid``."""
    return run_scrape(robot, plan, gripper, cfg, args, q_hover, release=release_lid, q_path=q_path)


def run_lid2(robot, plan: LidOnCupPlan, gripper, cfg, args, q_hover, q_path=None) -> list[tuple]:
    """Lid v2 = lid onto the cup (``execute_lid_on_cup`` with a y before the grab and before the release)."""
    print("  -> hover over the lid");   move_to_hover(robot, plan, cfg, q_hover, q_path=q_path)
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


def _default_table_z() -> float:
    from vision.calibration import DEFAULT_CALIB, TableCalibration

    return float(TableCalibration.load(DEFAULT_CALIB).table_z) if DEFAULT_CALIB.exists() else 0.0


def _acquire_objects(args) -> list | None:
    """Acquire ``list[SeenObject]`` once from JSON, running IPC ``perception_node``, or live camera.

    Returns ``None`` when manual coordinates (``--xy`` / ``--cup-xy`` / ``--no-arm``) fully specify the target.
    """
    need_vision = (
        bool(args.from_json)
        or bool(args.bus)
        or bool(args.camera)
        or (
            not args.no_arm
            and (
                (args.flow == "lid2" and (args.cup_xy is None or args.xy is None))
                or (args.flow != "lid2" and args.xy is None)
            )
        )
    )
    if not need_vision:
        return None

    if args.from_json:
        from vision.api import load_json

        path = Path(args.from_json)
        if not path.exists():
            raise SystemExit(
                f"Object file not found: {path}. "
                "Omit --from-json to detect objects live from the camera, or run 'Locate objects (vision)' first."
            )
        objs = load_json(path)
        _print_detections(objs)
        return objs

    try_bus = bool(args.bus) or (not args.sim and args.camera in (None, "zed"))
    if try_bus:
        from ipc.bus import connect_bus
        from tasks.perception_client import BusPerceptionClient
        from vision.node import SERVICE_SCAN_OBJECTS

        bus = None
        has_svc = False
        try:
            bus = connect_bus(args.bus_addr, name="test_grasp_flow", auto_start=bool(args.bus), connect_timeout=0.5)
            has_svc = bus.has_service(SERVICE_SCAN_OBJECTS)
        except Exception:
            if args.bus:
                raise
            if bus is not None:
                bus.close()
                bus = None
        if bus is not None:
            try:
                if args.bus or has_svc:
                    print("[vision] Scanning objects via running perception_node on IPC bus...")
                    objs = BusPerceptionClient(bus, frames=args.frames).get_objects(frames=args.frames)
                    _print_detections(objs)
                    return objs
            finally:
                bus.close()

    cam_spec = args.camera
    if cam_spec is None:
        if args.sim:
            from sim.fairino.sim_objects import load_sim_objects, spawn_demo_set

            if not load_sim_objects():
                print("[SIM] No objects on simulated table — spawning default challenge set...")
                spawn_demo_set()
            cam_spec = "sim"
        else:
            cam_spec = "zed"

    from vision.api import ObjectLocator, save_json

    seg_kw = {"conf": args.conf} if args.seg == "yoloe" else None
    x0, x1, y0, y1 = args.workspace
    roi_arg = False if args.no_roi else (tuple(args.roi) if args.roi is not None else "auto")
    frames = 1 if cam_spec == "sim" else args.frames
    print(f"[vision] Scanning objects from live camera {cam_spec!r}...")
    with ObjectLocator(
        cam_spec,
        calib=args.calib,
        seg=args.seg,
        seg_kw=seg_kw,
        frames=frames,
        workspace=((x0, x1), (y0, y1)),
        roi=roi_arg,
    ) as locator:
        objs = locator.get_objects()
    if cam_spec != "sim":
        try:
            save_json(objs)
        except Exception:
            pass
    _print_detections(objs)
    return objs


def _best_scrape_plan(robot, args, label, arm_xy, cfg, objs, plan, sibling_obs=()):
    """The edge facing the TCP can be unreachable or blocked by a sibling object: try 12 edges around the object."""
    from loguru import logger

    from tasks.path_planner import check_grasp_plan_collisions, obstacles_3d_from_any

    logger.disable("airo_robots")  # silence the per-candidate IK failures
    q_now = np.asarray(robot.get_joint_configuration(), dtype=float)
    c = np.asarray(plan.center_xy, dtype=float)
    obs_3d = obstacles_3d_from_any(sibling_obs, plan.table_z, exclude_labels=(plan.label,)) if sibling_obs else []
    best, first = None, None
    try:
        for col_margin in ((0.012, 0.002) if obs_3d else (0.012,)):
            for k in range(13):
                if k == 0:
                    cand = plan
                else:
                    a = np.radians(30.0 * (k - 1))
                    cand = _build_plan(args, label, arm_xy=c + 0.35 * np.array([np.cos(a), np.sin(a)]), cfg=cfg, objs=objs)
                q, iss = check_plan_reachability(robot, cand)
                if not iss and q is not None and obs_3d:
                    iss = check_grasp_plan_collisions(robot, cand, q, obs_3d, cfg=cfg, margin_m=col_margin)
                if first is None:
                    first = (cand, q, iss)
                if iss or q is None:
                    continue
                jump = float(np.degrees(np.abs(np.asarray(q) - q_now)).max())
                if best is None or jump < best[0]:
                    best = (jump, cand, q, iss)
            if best is not None:
                break
    finally:
        logger.enable("airo_robots")
    if best is None:
        return first
    if best[1] is not plan:
        print(f"  [flat] edge facing the TCP is not the best -> outward dir {np.round(best[1].outward_dir, 2)} "
              f"(largest joint move {best[0]:.0f} deg)")
    return best[1], best[2], best[3]


def _build_plan(args, label: str, arm_xy, cfg: ScrapeGraspConfig, objs: list | None):
    if args.flow == "lid2":
        if args.cup_xy is not None:
            cup_xy = np.asarray(args.cup_xy, dtype=float)
        elif objs is not None:
            cup_xy = np.asarray(_select_object(objs, "coffee_cup").position[:2], dtype=float)
        else:
            raise SystemExit("--flow lid2: give the cup position with --cup-xy X Y (or detect coffee_cup via camera)")

        if args.xy is not None:
            lid_xy = np.asarray(args.xy, dtype=float)
        elif objs is not None:
            lid_matches = [o for o in objs if o.label.strip().lower() == "lid"]
            if not lid_matches:
                raise SystemExit("--flow lid2: camera did not detect 'lid'; give the lid position with --xy X Y")
            lid_xy = np.asarray(lid_matches[0].position[:2], dtype=float)
        else:
            raise SystemExit("--flow lid2: give the lid position with --xy X Y")

        if args.table_z is not None:
            table_z = float(args.table_z)
        elif objs:
            table_z = float(objs[0].table_z)
        else:
            table_z = _default_table_z()
        return plan_lid_on_cup(lid_xy, cup_xy, table_z, arm_xy=arm_xy, cfg=cfg)

    if objs is not None:
        obj = _select_object(objs, label)
        if args.table_z is not None or args.yaw_deg is not None:
            table_z = float(args.table_z) if args.table_z is not None else float(obj.table_z)
            yaw = float(np.radians(args.yaw_deg)) if args.yaw_deg is not None else obj.yaw
            return plan_object_grasp(obj.label, obj.position[:2], table_z, yaw=yaw, arm_xy=arm_xy, cfg=cfg)
        return plan_from_seen_object(obj, arm_xy=arm_xy, cfg=cfg)

    table_z = float(args.table_z) if args.table_z is not None else _default_table_z()
    yaw = None if args.yaw_deg is None else float(np.radians(args.yaw_deg))
    return plan_object_grasp(label, args.xy, table_z, yaw=yaw, arm_xy=arm_xy, cfg=cfg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flow", choices=tuple(FLOWS), help="which flow to test (asked if omitted)")
    p.add_argument("--object", default=None, help="scrape: bord / onderlegger / serviette (default bord)")
    p.add_argument("--xy", type=float, nargs=2, metavar=("X", "Y"), help="manual object centre in robot base frame [m]")
    p.add_argument("--cup-xy", type=float, nargs=2, metavar=("X", "Y"), help="lid2: manual cup centre to put the lid on [m]")
    p.add_argument("--table-z", type=float, default=None,
                   help="table surface z [m] (default: from camera/--from-json, else vision/calib/table.json, else 0.0)")
    p.add_argument("--yaw-deg", type=float, default=None, help="serviette long-axis yaw [deg]")
    p.add_argument("--camera", default=None,
                   help="live camera spec (e.g. 'zed', 'zed:<host>', 'sim'); default: IPC perception_node if running, else zed (or sim with --sim)")
    p.add_argument("--bus", action="store_true",
                   help="require detections from the persistent perception_node on the IPC bus")
    p.add_argument("--bus-addr", default=None, help="IPC bus address host:port (default 127.0.0.1:7667)")
    p.add_argument("--from-json", default=None, help="read detections from logs/objects.json instead of live camera")
    p.add_argument("--calib", default=None, help="table calibration JSON (default vision/calib/table.json)")
    p.add_argument("--seg", default="yoloe", choices=("yoloe", "background"),
                   help="object segmenter for direct --camera (default yoloe)")
    p.add_argument("--conf", type=float, default=0.35, help="YOLOE confidence threshold (default 0.35)")
    p.add_argument("--frames", type=int, default=3, help="frames to average/stabilize per scan (default 3)")
    p.add_argument("--workspace", type=float, nargs=4, default=[-0.8, 0.8, -1.0, 0.8], metavar=("X0", "X1", "Y0", "Y1"),
                   help="table XY bounds in Fairino base frame [m] (default: -0.8 0.8 -1.0 0.8)")
    p.add_argument("--roi", type=float, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                   help="normalized (0..1) object-detection ROI rect (default: vision/calib/roi.json if present)")
    p.add_argument("--no-roi", action="store_true", help="disable image ROI filter for direct --camera")
    p.add_argument("--hover-mm", type=float, default=0.0, help="scrape: stop this many mm above the table (first test: 20)")
    p.add_argument("--inset-mm", type=float, default=None,
                   help="scrape: fixed (right) finger this far inside the object border (default 40)")
    p.add_argument("--lift-mm", type=float, default=None, help="lift this far after grabbing, before release (default 100)")
    p.add_argument("--no-lift", action="store_true", help="don't lift between grip and release")
    p.add_argument("--no-arm", action="store_true", help="no arm/camera: gripper only, you do the arm moves by hand")
    p.add_argument("--ip", default="192.168.58.2")
    p.add_argument("--sim", action="store_true", help="simulated arm + simulated gripper")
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
        if args.no_arm and args.cup_xy is None and not (args.from_json or args.camera or args.bus):
            args.cup_xy = (0.30, -0.30)  # dummy: by hand only the order of the steps matters
    if args.no_arm and args.xy is None and not (args.from_json or args.camera or args.bus):
        args.xy = (0.40, -0.20)  # dummy position: only the order of the steps matters by hand

    cfg = ScrapeGraspConfig(surface_z_offset_m=args.hover_mm / 1000.0,
                            finger_end_pct=LID_CLOSE_PCT if args.flow in ("lid", "lid2") else 100.0,
                            finger_speed=LID2_CLOSE_SPEED if args.flow == "lid2" else 150.0,
                            **({"right_finger_inset_m": args.inset_mm / 1000.0} if args.inset_mm is not None else {}),
                            **({"lift_height_m": args.lift_mm / 1000.0} if args.lift_mm is not None else {}))
    objs = _acquire_objects(args)
    if objs is not None:
        # Fail fast if the requested object was not detected before connecting to the arm.
        _build_plan(args, label, arm_xy=None, cfg=cfg, objs=objs)

    if args.no_arm:
        run_by_hand(args, label, cfg, objs)
        return

    with connect(args.ip, args.sim, args.viewer) as robot:
        sdk = robot.robot
        time.sleep(0.5)
        st = read_status(sdk)
        print_status(st)

        arm_xy = np.asarray(robot.get_tcp_pose(), dtype=float)[:2, 3]
        plan = _build_plan(args, label, arm_xy=arm_xy, cfg=cfg, objs=objs)
        if (args.flow == "cup") != isinstance(plan, CupGraspPlan) or (args.flow == "lid2") != isinstance(plan, LidOnCupPlan):
            raise SystemExit(f"Selected object {plan.label!r} does not match --flow {args.flow}")

        from tasks.collision_planner import TableObstacle
        from tasks.path_planner import (
            check_grasp_plan_collisions,
            obstacle_3d_from_table_obstacle,
            obstacles_3d_from_any,
            plan_joint_path,
        )

        sibling_obs: list[TableObstacle] = []
        if objs:
            for o in objs:
                if o.label.strip().lower() != plan.label:
                    sibling_obs.append(TableObstacle(label=o.label, xy=np.asarray(o.position[:2], dtype=float), yaw=o.yaw))

        if isinstance(plan, CupGraspPlan):  # try rotated approaches when the radial one is out of reach or blocked
            from tasks.hard_code_per_object import reachable_cup_plan

            plan, q_hover, issues = reachable_cup_plan(robot, plan, cfg)
            if not issues and q_hover is not None and sibling_obs:
                obs_3d = obstacles_3d_from_any(sibling_obs, plan.table_z, exclude_labels=("coffee_cup",))
                issues = check_grasp_plan_collisions(robot, plan, q_hover, obs_3d, cfg=cfg)
        elif isinstance(plan, LidOnCupPlan):
            q_hover, issues = check_plan_reachability(robot, plan)
        else:  # flat: try edges all around, keep the collision-free reachable one closest to the current joints
            plan, q_hover, issues = _best_scrape_plan(robot, args, label, arm_xy, cfg, objs, plan, sibling_obs=sibling_obs)

        q_path = None
        if not issues and q_hover is not None and hasattr(robot, "get_joint_configuration"):
            transit_obs = obstacles_3d_from_any(sibling_obs, plan.table_z)
            if isinstance(plan, CupGraspPlan):
                transit_obs.append(obstacle_3d_from_table_obstacle(TableObstacle("coffee_cup", plan.center_xy), plan.table_z))
            try:
                q_now = np.asarray(robot.get_joint_configuration(), dtype=float)
                q_path = plan_joint_path(robot, q_now, q_hover, transit_obs, plan.table_z, fingers_open=True)
                if len(q_path) > 1:
                    print(f"  [Planner] Transit to {plan.label}: avoiding obstacle(s) via {len(q_path)} MoveJ steps")
            except RuntimeError as exc:
                issues.append(str(exc))

        print()
        print_plan(plan, cfg)

        issues += preflight(robot, st)
        if q_hover is not None:  # check EVERY MoveJ leg for big wrist/joint swings (safe against hardware/cable twist)
            chain = [np.asarray(robot.get_joint_configuration(), dtype=float)] + (q_path if q_path else [np.asarray(q_hover, dtype=float)])
            for leg_i in range(len(chain) - 1):
                bad = big_joint_moves(chain[leg_i + 1] - chain[leg_i])
                if bad:
                    issues += bad
                    break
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
                log = run(robot, plan, gripper, cfg, args, q_hover, q_path=q_path)
            print("Done.")
        except KeyboardInterrupt:
            print("Stopped.")
        finally:
            if log:
                save_log(log, SimpleNamespace(period=cfg.period, arm_lag=cfg.arm_lag, finger_delay=cfg.finger_delay))
            if gripper is not None:
                gripper.disconnect()


def run_by_hand(args, label: str, cfg, objs: list | None) -> None:
    """--no-arm: gripper over BLE (or persistent gripper_node), arm steps done by hand."""
    from robot.gripper_node import connect_gripper

    plan = _build_plan(args, label, arm_xy=None, cfg=cfg, objs=objs)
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
