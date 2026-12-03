"""Point at a spot on the TABLE with your index finger; the robot moves (hovering) above it.

    uv run python scripts/hand_point.py calibrate          # camera + real robot: teach pixel <-> robot pairs
    uv run python scripts/hand_point.py test               # camera + real robot: SPACE = move to the fingertip
    uv run python scripts/hand_point.py test --sim         # camera + simulated arm (uses the same calibration)

How it works (vision/hand_point.py): without depth the camera only knows WHERE in the image the fingertip
is. For touches on the table (one flat plane) that is enough: a homography maps the pixel to the table
point in the robot frame. Calibrate with 6-9 points spread over the area; the camera must stay put.

calibrate (keys in the camera window):
    SPACE  touch a table spot with your index finger and hold still: records the fingertip (0.5 s average)
    d      drag mode on/off: then drag the gripper TIP onto that same spot (hand out of the picture is fine)
    r      record the robot TCP for that spot          u  undo the last point          q / Esc  quit
    It saves to vision/calib/hand_point.json after every point and shows the error in mm (>= 4 points).

test (keys in the camera window):
    SPACE  "move": freezes the target under your fingertip, 1.5 s countdown (take your hand away!), then the
           TCP rises to --hover above the table (turning the gripper to point straight down; --keep-orientation
           keeps it as it is) and moves in a straight line to above the target. Unreachable targets are
           checked with the controller's IK first and refused with a message (no crash)
    b      back to the pose the robot had when the test started      Esc  STOP the robot      q  quit
    Targets outside the calibrated area (+5 cm) are refused. One 'yes' in the terminal before the first move.
"""

from __future__ import annotations

import argparse
import time

from pathlib import Path

import cv2
import numpy as np
from fairino_check import add_target_args, confirm, connect, problems_before_moving, read_status, set_manual
from zed_live import open_live_camera

from vision.calibration import DEFAULT_CALIB as DEFAULT_TABLE_CALIB, TableCalibration
from vision.camera import supports_depth
from vision.hand_point import DEFAULT_FILE, FingertipAverager, HandPointCalibration, pixel_to_robot_3d
from vision.hands import HandDetector, draw_hands

INDEX_TIP = 8
WIN = "hand point"


def pick_hand(hands, side: str):
    cands = [h for h in hands if side == "any" or h.side.lower() == side.lower()]
    return max(cands, key=lambda h: h.score) if cands else None


def put_lines(img, lines, color=(0, 255, 0)):
    for i, s in enumerate(lines):
        cv2.putText(img, s, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)


def put_lines_from(img, lines, start: int):
    for i, s in enumerate(lines):
        col = (0, 0, 255) if s.startswith(("CONTROLLER", "NEAR")) else (0, 255, 0)
        y = 28 + 26 * (start + i)
        cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)


def wait_state(sdk, cond, timeout=3.0) -> bool:
    t_end = time.time() + timeout
    while time.time() < t_end:
        if cond(read_status(sdk)):
            return True
        time.sleep(0.05)
    return False


# ----------------------------------------------------------------------------------------- robot
class Arm:
    def __init__(self, robot, args):
        self.robot, self.sdk, self.args = robot, robot.robot, args
        self.armed = False
        self.dragging = False
        self.home = None
        self.action = None
        err, lim = self.sdk.GetJointSoftLimitDeg()
        v = [float(x) for x in lim] if err == 0 and lim else [-175, 175] * 6
        self.limits = [(v[2 * i], v[2 * i + 1]) for i in range(6)]

    def tcp(self) -> np.ndarray:
        return self.robot.get_tcp_pose()

    def drag(self, on: bool) -> str:
        if on == self.dragging:
            return "drag already " + ("on" if on else "off")
        if on:
            st = read_status(self.sdk)
            if st["program_state"] in (2, 3) or st["fault"] != (0, 0):
                return f"can't drag: program running or fault {st['fault']}"
            if self.sdk.Mode(1) != 0 or self.sdk.DragTeachSwitch(1) != 0 or \
                    not wait_state(self.sdk, lambda s: s["robot_state"] == 4, 2.0):
                return "drag mode refused"
            self.dragging = True
            return "DRAG ON: drag the gripper tip onto the spot, then press r"
        self.sdk.DragTeachSwitch(0)
        wait_state(self.sdk, lambda s: s["robot_state"] != 4, 3.0)
        self.dragging = False
        return "drag off"

    def arm(self) -> bool:
        """Safety checks + one typed 'yes' + automatic mode, before the first motion."""
        if self.armed:
            return True
        st = read_status(self.sdk)
        issues = problems_before_moving(st)
        if issues:
            print("NOT moving:", "; ".join(issues))
            return False
        print(f"\nAbout to: speed {self.args.speed}%, automatic mode; the TCP will move above the table at "
              f"{self.args.hover * 100:.0f} cm hover, {self.args.linear_speed * 100:.0f} cm/s. Area clear? E-stop?")
        if not confirm(self.args):
            return False
        if self.sdk.SetSpeed(self.args.speed) != 0:
            return False
        if st["mode"] != 0 and self.sdk.Mode(0) != 0:
            print("automatic mode refused")
            return False
        if not st["enabled"] and self.sdk.RobotEnable(1) != 0:
            return False
        self.armed = True
        self.home = self.robot.get_joint_configuration()
        return True

    def down_orientation(self, T) -> np.ndarray:
        """Gripper pointing straight down (tool z = -world z), keeping the current yaw of the fingers."""
        x = T[:3, 0].copy()
        x[2] = 0.0
        if np.linalg.norm(x) < 1e-3:  # tool x is vertical: use tool y for the yaw instead
            x = np.cross(T[:3, 1], [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        z = np.array([0.0, 0.0, -1.0])
        return np.column_stack([x, np.cross(z, x), z])

    def plan_hover_moves(self, target_xyz) -> list[np.ndarray]:
        """Up to hover height at the current x,y (if needed, turning the gripper to point down on the way),
        then straight to above the target. --keep-orientation keeps the current gripper orientation."""
        T = self.tcp()
        R = T[:3, :3] if self.args.keep_orientation else self.down_orientation(T)
        z_hover = target_xyz[2] + self.args.hover
        poses = []
        if T[2, 3] < z_hover - 0.005 or not np.allclose(R, T[:3, :3], atol=1e-3):
            up = T.copy()
            up[:3, :3] = R
            up[2, 3] = max(T[2, 3], z_hover)
            poses.append(up)
        goal = np.eye(4)
        goal[:3, :3] = R
        goal[:3, 3] = [target_xyz[0], target_xyz[1], z_hover]
        poses.append(goal)
        return poses

    def unreachable(self, poses) -> str | None:
        """Check every pose with the controller's IK BEFORE moving. Returns a reason or None."""
        for i, pose in enumerate(poses):
            if self.robot.inverse_kinematics(pose) is None:
                p = pose[:3, 3]
                return (f"not reachable ({'rise/turn' if i < len(poses) - 1 else 'target'} at "
                        f"{p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f} m)")
        return None

    def start_linear(self, pose) -> str | None:
        try:
            self.action = self.robot.move_linear_to_tcp_pose(pose, linear_speed=self.args.linear_speed)
            return None
        except Exception as e:  # unreachable / refused: report, don't crash
            self.action = None
            return f"move refused: {str(e).splitlines()[0][:120]}"

    def start_home(self):
        self.action = self.robot.move_to_joint_configuration(self.home, joint_speed=0.5)

    def done(self) -> bool:
        return self.action is None or self.action.is_action_done()

    def stop(self):
        self.sdk.StopMotion()
        self.action = None

    def close(self):
        if self.dragging:
            self.drag(False)
        if self.action is not None:
            self.sdk.StopMotion()
        if self.armed or read_status(self.sdk)["mode"] != 1:
            set_manual(self.sdk)


# ------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["calibrate", "test"])
    add_target_args(ap)
    ap.add_argument("--camera", default="zed", help="camera spec (default zed = 3D ZED over USB)")
    ap.add_argument("--calib", default=str(DEFAULT_FILE), help=f"hand-point calibration file (default {DEFAULT_FILE})")
    ap.add_argument("--table-calib", default=str(DEFAULT_TABLE_CALIB),
                    help=f"3D table calibration JSON fallback/3D mode (default {DEFAULT_TABLE_CALIB})")
    ap.add_argument("--use-3d", action="store_true", help="test: use ZED 3D depth + --table-calib instead of --calib")
    ap.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout [s] for zed:<host>")
    ap.add_argument("--hand", default="any", help="use only this hand: Left | Right | any (default)")
    ap.add_argument("--hover", type=float, default=0.05, help="test: height above the table [m] (default 0.05)")
    ap.add_argument("--linear-speed", type=float, default=0.05, help="test: TCP speed [m/s] (default 0.05)")
    ap.add_argument("--speed", type=int, default=100,
                    help="test: global speed %% (default 100, so --linear-speed is the actual TCP speed)")
    ap.add_argument("--countdown", type=float, default=1.5, help="test: seconds between SPACE and moving")
    ap.add_argument("--keep-orientation", action="store_true",
                    help="test: keep the gripper's current orientation (default: turn it to point straight down)")
    ap.add_argument("--fresh", action="store_true", help="calibrate: start a new calibration (default: add to it)")
    args = ap.parse_args()
    if args.viewer:
        raise SystemExit("--viewer isn't supported here (the camera window needs the main thread)")
    if args.linear_speed > 0.1:
        print(f"WARNING: fast ({args.linear_speed} m/s) and the target is near your hand. Keep the e-stop in hand.")

    calib = HandPointCalibration()
    table_calib = None
    if args.mode == "test" and (args.use_3d or (not Path(args.calib).exists() and Path(args.table_calib).exists())):
        table_calib = TableCalibration.load(args.table_calib)
        print(f"Using 3D table calibration from {args.table_calib}")
    else:
        try:
            if not args.fresh:
                calib = HandPointCalibration.load(args.calib)
                print(f"Loaded {calib.n} calibration points from {args.calib}")
        except FileNotFoundError:
            pass
    if args.mode == "test" and table_calib is None and not calib.ready:
        raise SystemExit(f"No usable calibration in {args.calib} (need >= 4 points) or {args.table_calib}: "
                         "run `calibrate` or `calibrate_touch.py` first.")
    calib.camera = args.camera

    if args.camera.startswith("zed:"):
        cam = open_live_camera(args.camera, args.timeout)
    elif args.camera.startswith("zed-uvc"):
        from vision.camera import open_camera
        cam = open_camera(args.camera, resolution="HD720", fps=30)
    else:
        from vision.camera import open_camera
        cam = open_camera(args.camera)
    det = HandDetector()
    avg = FingertipAverager()
    pending_px = None
    msg = "SPACE = record fingertip on the table" if args.mode == "calibrate" else "SPACE = move to the fingertip"
    frozen = None  # test: (target_xyz, pixel, t_go)
    started = False  # test: moves for the frozen target have been sent
    queue: list = []
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    with connect(args.ip, args.sim, False) as robot:
        arm = Arm(robot, args)
        try:
            while True:
                img = cam.read()
                depth = cam.read_depth() if supports_depth(cam) else None
                K = getattr(cam, "K", None)
                expected_size = table_calib.image_size if table_calib is not None else calib.image_size
                if expected_size is None:
                    calib.image_size = [int(img.shape[1]), int(img.shape[0])]
                elif list(expected_size) != [img.shape[1], img.shape[0]]:
                    raise SystemExit(f"Camera image {img.shape[1]}x{img.shape[0]} != calibration {expected_size}")
                hands = det(img)
                hand = pick_hand(hands, args.hand)
                tip = hand.points[INDEX_TIP] if hand is not None else None
                vis = draw_hands(img, hands, boxes=False, depth=depth, K=K)
                lines = []
                target = None
                if tip is not None:
                    cv2.circle(vis, tuple(tip.astype(int)), 12, (0, 0, 255), 2, cv2.LINE_AA)
                    if table_calib is not None:
                        target, used_d = pixel_to_robot_3d(tip, depth, K, table_calib)
                        tag = "3D" if used_d else "plane"
                        cv2.putText(vis, f"({target[0]:+.3f}, {target[1]:+.3f}, {target[2]:+.3f})m [{tag}]",
                                    tuple((tip + [16, -16]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                    (0, 255, 0), 2, cv2.LINE_AA)
                    elif calib.ready:
                        target = calib.pixel_to_robot(tip)
                        ok = calib.inside(target[:2])
                        cv2.putText(vis, f"({target[0]:+.3f}, {target[1]:+.3f}) m" + ("" if ok else " OUTSIDE"),
                                    tuple((tip + [16, -16]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                    (0, 255, 0) if ok else (0, 0, 255), 2, cv2.LINE_AA)

                # ---------------------------------------------------------------- calibrate
                if args.mode == "calibrate":
                    for i, p in enumerate(calib.pixels):
                        c = tuple(np.asarray(p).astype(int))
                        cv2.circle(vis, c, 6, (0, 255, 255), -1)
                        cv2.putText(vis, str(i + 1), (c[0] + 8, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                    (0, 255, 255), 2)
                    if pending_px is not None:
                        cv2.circle(vis, tuple(pending_px.astype(int)), 10, (255, 0, 255), 3)
                    if avg.active:
                        state, mean = avg.add(tip)
                        if state == "done":
                            pending_px = mean
                            msg = (f"fingertip at ({mean[0]:.0f}, {mean[1]:.0f}) px. Now: d = drag, put the gripper "
                                   "TIP on that spot, r = record")
                        elif state != "busy":
                            msg = {"nohand": "no fingertip seen, try again (SPACE)",
                                   "unsteady": "finger moved, hold still and try again (SPACE)"}[state]
                    e = calib.errors_mm()
                    err = ""
                    if "fit_rms" in e:
                        err = f" | fit {e['fit_rms']:.1f} mm rms"
                    if "loo_rms" in e:
                        err += f", check {e['loo_rms']:.1f} mm rms (max {e['loo_max']:.1f})"
                    lines = [f"CALIBRATE  points: {calib.n}{err}" + (" | DRAG ON" if arm.dragging else ""),
                             msg, "SPACE fingertip   d drag   r record robot   u undo   q quit"]

                # --------------------------------------------------------------------- test
                else:
                    now = time.perf_counter()
                    if frozen is not None:
                        tgt, px, t_go = frozen
                        cv2.drawMarker(vis, tuple(px.astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 30, 3)
                        if now < t_go:
                            msg = f"TAKE YOUR HAND AWAY: moving in {t_go - now:.1f} s (Esc = cancel)"
                        elif not started:  # start this target's moves exactly once
                            started = True
                            queue = arm.plan_hover_moves(tgt)
                            why = arm.unreachable(queue) or arm.start_linear(queue.pop(0))
                            if why:
                                msg, frozen, queue = f"{why}: pick another spot", None, []
                            else:
                                msg = f"moving to ({tgt[0]:+.3f}, {tgt[1]:+.3f}) at {args.hover * 100:.0f} cm hover"
                    if arm.action is not None and arm.done():
                        if queue:
                            why = arm.start_linear(queue.pop(0))
                            if why:
                                msg, frozen, queue = why, None, []
                        else:
                            arm.action, frozen = None, None
                            p = arm.tcp()[:3, 3]
                            msg = f"arrived: TCP ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}) m. SPACE = next target"
                    e = calib.errors_mm()
                    cal_desc = (f"3D table ({table_calib.n_points} pts)" if table_calib is not None
                                else f"{calib.n} points, ~{e.get('loo_rms', e.get('fit_rms', 0)):.0f} mm")
                    lines = [f"TEST  calibration: {cal_desc}",
                             msg, "SPACE move   b back   Esc STOP   q quit"]
                    if read_status(arm.sdk)["fault"] != (0, 0):
                        lines.append(f"CONTROLLER FAULT {read_status(arm.sdk)['fault']}: fairino_check.py --reset")

                st_now = read_status(arm.sdk)
                if args.mode == "calibrate" and st_now["fault"] != (0, 0):
                    lines.append(f"CONTROLLER FAULT {st_now['fault']} (3,x = joint x over its limit: drag it back, "
                                 "then fairino_check.py --reset)")
                q_now = np.degrees(robot.get_joint_configuration()) if st_now["fault"] == (0, 0) else None
                if q_now is not None:
                    near = [f"J{i + 1} {q:.0f} deg" for i, (q, (lo, hi)) in enumerate(zip(q_now, arm.limits))
                            if q < lo + 10 or q > hi - 10]
                    if near:
                        lines.append("NEAR JOINT LIMIT: " + ", ".join(near) + "  (turn it back)")
                put_lines(vis, lines[:2], (0, 255, 0))
                put_lines_from(vis, lines[2:], 2)
                cv2.imshow(WIN, vis)
                k = cv2.waitKey(1) & 0xFF
                if k == 255:
                    continue
                if k == 27:  # Esc: stop everything
                    if arm.action is not None or frozen is not None:
                        arm.stop()
                        frozen, queue = None, []
                        msg = "STOPPED"
                        continue
                    break
                if k == ord("q"):
                    break
                if args.mode == "calibrate":
                    if k == ord(" "):
                        avg.start()
                        msg = "hold still ..."
                    elif k == ord("d"):
                        msg = arm.drag(not arm.dragging)
                    elif k == ord("r"):
                        if pending_px is None:
                            msg = "first record the fingertip (SPACE)"
                        else:
                            p = arm.tcp()[:3, 3]
                            calib.pixels.append([float(v) for v in pending_px])
                            calib.robot_xyz.append([float(v) for v in p])
                            pending_px = None
                            calib.save(args.calib)
                            msg = (f"point {calib.n}: robot ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}) m saved. "
                                   "Next spot: SPACE")
                    elif k == ord("u") and calib.n:
                        calib.pixels.pop()
                        calib.robot_xyz.pop()
                        calib.save(args.calib)
                        msg = f"removed the last point ({calib.n} left)"
                else:
                    if k == ord(" ") and frozen is None and arm.done():
                        if target is None:
                            msg = "no fingertip seen"
                        elif table_calib is None and not calib.inside(target[:2]):
                            msg = "target is OUTSIDE the calibrated area: refused"
                        else:
                            cv2.waitKey(1)
                            if not arm.armed and not args.sim:
                                print("\n>>> Answer in THIS terminal (the camera window waits) <<<")
                            if arm.arm():
                                frozen, started = (target, tip.copy(), time.perf_counter() + args.countdown), False
                    elif k == ord("b") and arm.armed and arm.done() and frozen is None:
                        arm.start_home()
                        msg = "back to the start pose"
        finally:
            arm.close()
            det.close()
            cam.close()
            cv2.destroyAllWindows()
            if args.mode == "calibrate" and calib.n:
                print(f"Calibration: {calib.n} points in {args.calib}: {calib.errors_mm()}")


if __name__ == "__main__":
    main()
