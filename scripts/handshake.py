"""Handshake to start: wave hello (open palm) -> the arm offers its hand -> shake it -> it goes to the start pose
-> gesture dialogue (open palm wake, point, thumbs up/down; arm actions simulated there for now).

    uv run python scripts/handshake.py --sim                # simulated arm; SHAKE by moving your hand up and
                                                            # down in front of the webcam (that's the "person")
    uv run python scripts/handshake.py --payload 1.2 --cog 0 0 60 --friction 0.5   # real arm

Real arm: drag mode is used for the handshake, so set the gripper's payload (--payload kg, --cog x y z mm
from the flange) or the arm sags/drifts while someone holds it. --friction (0..1, one value or six) makes
dragging lighter; find values with scripts/fairino_drag_feel.py. Poses: --offer-pose (poses/<name>.json,
record with `fairino_teach.py record handshake --drag`); start pose = where the arm is when this starts.
One typed 'yes' before the first motion. Keys: h = offer the hand now, m mirror, s sound, Esc STOP, q quit.
"""

from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np
from fairino_check import add_target_args, confirm, connect, problems_before_moving, read_status, set_manual
from gesture_live import POSE_NAMES, play, text

from tasks.gesture_flow import GestureFlow
from tasks.handshake import STILL_TIME, ShakeDetector
from vision.camera import open_camera
from vision.gestures import PoseHold
from vision.hands import HandDetector, draw_hands

POSES_DIR = __import__("pathlib").Path(__file__).resolve().parents[1] / "poses"
LIMIT_MARGIN_DEG = 10.0  # offer pose must be this far from every joint limit (people pull on it)
WIN = "handshake (q to quit)"
PROMPTS = {
    "greet": "say hi: show an OPEN PALM",
    "offering": "here comes my hand...",
    "shake": "shake my hand (gently)",
    "return": "nice to meet you!",
    "fault": "CONTROLLER FAULT: drag the joint back inside its limit, then press r (reset)",
}


def wait_state(sdk, cond, timeout=3.0) -> bool:
    t_end = time.time() + timeout
    while time.time() < t_end:
        if cond(read_status(sdk)):
            return True
        time.sleep(0.05)
    return False


class Arm:
    def __init__(self, robot, args):
        self.robot, self.sdk, self.args = robot, robot.robot, args
        self.action = None
        self.dragging = False
        self.friction_on = False
        err, lim = self.sdk.GetJointSoftLimitDeg()
        v = [float(x) for x in lim] if err == 0 and lim else [-175, 175] * 6
        self.limits = [(v[2 * i], v[2 * i + 1]) for i in range(6)]

    def limit_problems(self, q_deg) -> list[str]:
        m = LIMIT_MARGIN_DEG
        return [f"J{i + 1} {q:.0f} deg (limits {lo:.0f}..{hi:.0f})" for i, (q, (lo, hi)) in
                enumerate(zip(q_deg, self.limits)) if not lo + m <= q <= hi - m]

    def arm(self) -> bool:
        st = read_status(self.sdk)
        issues = problems_before_moving(st)
        if issues:
            print("NOT starting:", "; ".join(issues))
            return False
        a = self.args
        print(f"\nAbout to: payload {a.payload if a.payload is not None else '(unchanged)'} kg, friction "
              f"{a.friction or '(unchanged)'}, automatic mode. The arm will move to the handshake pose at "
              f"{a.joint_speed} rad/s and become FREE (drag mode) for the handshake. Area clear? E-stop in hand?")
        if not confirm(a):
            return False
        if a.payload is not None:
            self.robot.set_payload(a.payload, np.asarray(a.cog, float) / 1000.0)
        if a.friction:
            c = a.friction * 6 if len(a.friction) == 1 else a.friction
            if self.sdk.FrictionCompensationOnOff(1) != 0 or self.sdk.SetFrictionValue_level(c) != 0:
                print("WARNING: friction compensation refused (dragging stays as heavy as before)")
            else:
                self.friction_on = True
        if self.sdk.SetSpeed(a.speed) != 0:
            return False
        if st["mode"] != 0 and self.sdk.Mode(0) != 0:
            print("automatic mode refused")
            return False
        if not st["enabled"] and self.sdk.RobotEnable(1) != 0:
            return False
        return True

    def move_joints(self, q_rad) -> str | None:
        try:
            self.action = self.robot.move_to_joint_configuration(np.asarray(q_rad), joint_speed=self.args.joint_speed)
            return None
        except Exception as e:
            self.action = None
            return f"move refused: {str(e).splitlines()[0][:100]}"

    def done(self) -> bool:
        return self.action is None or self.action.is_action_done()

    def drag(self, on: bool) -> str | None:
        """Drag on (manual mode + DragTeachSwitch) / off (back to automatic for the next move)."""
        if on:
            if self.sdk.Mode(1) != 0 or self.sdk.DragTeachSwitch(1) != 0 or \
                    not wait_state(self.sdk, lambda s: s["robot_state"] == 4, 2.0):
                return "drag mode refused"
            self.dragging = True
            return None
        self.sdk.DragTeachSwitch(0)
        wait_state(self.sdk, lambda s: s["robot_state"] != 4, 3.0)
        self.dragging = False
        if read_status(self.sdk)["fault"] != (0, 0):
            self.sdk.ResetAllError()
            time.sleep(0.3)
        for _ in range(5):  # right after hand-guiding the controller may refuse Mode(0) once (error 123)
            if self.sdk.Mode(0) == 0:
                return None
            time.sleep(0.3)
        return "automatic mode refused after drag"

    def stop(self):
        self.sdk.StopMotion()
        self.action = None

    def close(self):
        if self.dragging:
            self.sdk.DragTeachSwitch(0)
            wait_state(self.sdk, lambda s: s["robot_state"] != 4, 3.0)
        if self.action is not None and not self.action.is_action_done():
            self.sdk.StopMotion()
        if self.friction_on:
            self.sdk.FrictionCompensationOnOff(0)
        set_manual(self.sdk)


def load_pose_deg(name: str) -> list[float] | None:
    f = POSES_DIR / f"{name}.json"
    return json.loads(f.read_text())["joints_deg"][0] if f.exists() else None


def sim_offer_pose(robot, q_start) -> np.ndarray:
    """No recorded offer pose in sim: 10 cm higher than the start pose (just to exercise the flow)."""
    T = robot.forward_kinematics(q_start)
    T[2, 3] += 0.10
    q = robot.inverse_kinematics(T)
    if q is None:
        raise SystemExit("sim: could not compute a fallback offer pose; record one (poses/handshake.json)")
    return np.asarray(q)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_target_args(ap)
    ap.add_argument("--camera", default="0", help="OpenCV index (default 0 = laptop cam), zed, zed:<host>, zed-uvc")
    ap.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout [s] for zed:<host>")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--offer-pose", default="handshake", help="poses/<name>.json, first pose (default handshake)")
    ap.add_argument("--joint-speed", type=float, default=0.3, help="rad/s for the moves (default 0.3)")
    ap.add_argument("--speed", type=int, default=100, help="global speed %% (default 100: --joint-speed is real)")
    ap.add_argument("--payload", type=float, help="gripper mass in kg (set before drag mode)")
    ap.add_argument("--cog", type=float, nargs=3, default=[0, 0, 50], help="payload centre of mass, mm from flange")
    ap.add_argument("--friction", type=float, nargs="+", help="drag friction compensation 0..1 (1 or 6 values)")
    ap.add_argument("--shake-timeout", type=float, default=20.0, help="s without a handshake -> go to start")
    ap.add_argument("--presence-timeout", type=float, default=30.0, help="s without any hand -> greet again")
    ap.add_argument("--busy", type=float, default=4.0, help="dialogue: simulated arm action duration (s)")
    args = ap.parse_args()
    if args.viewer:
        raise SystemExit("--viewer isn't supported here (the camera window needs the main thread)")
    if args.friction and (len(args.friction) not in (1, 6) or not all(0 <= c <= 1 for c in args.friction)):
        raise SystemExit("--friction: 1 or 6 values between 0 and 1")
    if args.joint_speed > 0.6:
        raise SystemExit("--joint-speed > 0.6 rad/s: too fast near people")

    with connect(args.ip, args.sim, False) as robot:
        arm = Arm(robot, args)
        q_start = np.asarray(robot.get_joint_configuration())
        offer = load_pose_deg(args.offer_pose)
        if offer is not None:
            q_offer = np.radians(offer)
        elif args.sim:
            q_offer = sim_offer_pose(robot, q_start)
            print(f"(sim) no poses/{args.offer_pose}.json: offering 10 cm above the start pose")
        else:
            raise SystemExit(f"No poses/{args.offer_pose}.json. Record the handshake pose first:\n"
                             f"  uv run python scripts/fairino_teach.py record {args.offer_pose} --drag")
        bad = arm.limit_problems(np.degrees(q_offer))
        if bad:
            raise SystemExit(f"Offer pose too close to joint limits (< {LIMIT_MARGIN_DEG:.0f} deg): " + ", ".join(bad))
        print("Start pose = the arm's current position:", np.round(np.degrees(q_start), 1).tolist())
        if not arm.arm():
            return

        from zed_live import open_live_camera

        cam = open_live_camera(args.camera, args.timeout)
        det = HandDetector(num_hands=2, min_confidence=0.5)
        hold, flow = PoseHold(), GestureFlow()
        mirror = (not args.no_mirror) and (not args.camera.startswith("zed"))
        sound = not args.no_sound
        state, msg = "greet", ""
        shake = None
        t_state = t_hand = time.perf_counter()
        sim_anchor = None  # sim shaking: (palm y px, tcp z m) when the hand was first seen
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

        def go(s):
            nonlocal state, t_state
            print(f"[{time.strftime('%H:%M:%S')}] {state} -> {s}" + (f"  ({msg})" if msg else ""), flush=True)
            state, t_state = s, time.perf_counter()

        def offer_hand():
            nonlocal msg
            msg = arm.move_joints(q_offer) or ""
            if not msg:
                play("nod", sound)
                go("offering")

        try:
            while True:
                img = cam.read()
                if mirror:
                    img = cv2.flip(img, 1)
                det.mirrored = mirror
                now = time.perf_counter()
                hands = det(img, now)
                if hands:
                    t_hand = now
                ev = hold.update(hands, now)
                st = read_status(arm.sdk)
                if st["fault"] != (0, 0) and state != "fault":
                    msg = f"fault {st['fault']}"
                    go("fault")

                if state == "greet":
                    if ev and ev.pose == "open_palm" and arm.done():
                        offer_hand()
                elif state == "offering":
                    if arm.done():
                        arm.action = None
                        why = arm.drag(True)
                        if why:
                            msg = why
                            go("greet")
                        else:
                            shake, sim_anchor = ShakeDetector(robot.get_tcp_pose()[:3, 3]), None
                            play("hover", sound)
                            go("shake")
                elif state == "shake":
                    T = robot.get_tcp_pose()
                    if args.sim and hands:  # emulate the person: palm up/down moves the TCP up/down
                        h = max(hands, key=lambda h: h.score)
                        y = h.points[[0, 5, 9, 13, 17], 1].mean()
                        size = max(float(np.linalg.norm(h.points[0] - h.points[9])), 1.0)
                        if sim_anchor is None:
                            sim_anchor = (y, T[2, 3])
                        Tn = T.copy()
                        Tn[2, 3] = sim_anchor[1] + np.clip((sim_anchor[0] - y) / size * 0.05, -0.1, 0.1)
                        arm.sdk.sim_drag_to(Tn)
                        T = robot.get_tcp_pose()
                    elif args.sim:
                        sim_anchor = None
                    s = shake.update(now, T[:3, 3])
                    waited = now - t_state
                    if s == "done" or (s == "waiting" and waited > args.shake_timeout) or waited > 3 * args.shake_timeout:
                        msg = "handshake!" if s == "done" else "no handshake, maybe later"
                        why = arm.drag(False)
                        if why:
                            msg = why
                            go("fault")
                        else:
                            msg = (msg + " " + (arm.move_joints(q_start) or "")).strip()
                            play("set_table" if s == "done" else "cancel", sound)
                            go("return")
                elif state == "return":
                    if arm.done():
                        arm.action = None
                        flow = GestureFlow()
                        msg = ""
                        go("dialogue")
                elif state == "dialogue":
                    if flow.state == "busy" and now - flow._t_state > args.busy:
                        print(f"[{time.strftime('%H:%M:%S')}]   arm: done ({flow.busy_with})", flush=True)
                        flow.done(now)
                    for a in flow.update(ev, now):
                        print(f"[{time.strftime('%H:%M:%S')}]   arm: {a[0]} (simulated)", flush=True)
                        play(a[0], sound)
                    if ev:
                        print(f"[{time.strftime('%H:%M:%S')}] gesture: {POSE_NAMES[ev.pose]}", flush=True)
                    if now - t_hand > args.presence_timeout and flow.state in ("idle", "listening"):
                        msg = "nobody there"
                        go("greet")

                # ------------------------------------------------------------------ draw
                vis = draw_hands(img, hands, boxes=False)
                if hold.hand is not None and hold.progress > 0 and state in ("greet", "dialogue"):
                    c = tuple(int(v) for v in hold.hand.points[[0, 5, 9, 13, 17]].mean(axis=0))
                    r = int(1.3 * max(abs(hold.hand.points[0] - hold.hand.points[9]).max(), 20))
                    cv2.ellipse(vis, c, (r, r), -90, 0, 360 * hold.progress,
                                (0, 255, 0) if hold.progress >= 1 else (255, 255, 255), 6, cv2.LINE_AA)
                h_img, w = vis.shape[:2]
                cv2.rectangle(vis, (0, 0), (w, 80), (0, 0, 0), -1)
                title = state.upper() if state != "dialogue" else f"DIALOGUE: {flow.state.upper()}"
                prompt = flow.prompt if state == "dialogue" else PROMPTS[state]
                text(vis, title, (12, 34), 1.0, (0, 220, 255), 2)
                text(vis, prompt, (12, 66), 0.6, (255, 255, 255), 1)
                text(vis, f"{'SIM ' if args.sim else ''}h offer hand  Esc STOP  q quit", (w - 330, 34), 0.5,
                     (180, 180, 180), 1)
                if msg:
                    text(vis, msg, (12, h_img - 20), 0.7, (0, 200, 255), 2)
                if state == "shake":  # height gauge + stroke count
                    dz = (robot.get_tcp_pose()[2, 3] - shake.ref[2]) * 1000.0
                    x0, yc = w - 60, h_img // 2
                    cv2.line(vis, (x0, yc - 150), (x0, yc + 150), (200, 200, 200), 2)
                    cv2.circle(vis, (x0, int(yc - np.clip(dz, -100, 100) * 1.5)), 12, (0, 255, 255), -1)
                    text(vis, f"{dz:+.0f} mm", (x0 - 90, yc + 180), 0.6)
                    text(vis, f"{shake.state}  strokes {shake.strokes}", (12, 110), 0.8, (0, 255, 0), 2)
                    if shake.state == "shaking":
                        text(vis, f"let go to finish ({STILL_TIME:.1f} s still)", (12, 140), 0.6)
                cv2.imshow(WIN, vis)

                k = cv2.waitKey(1) & 0xFF
                if k == 27:
                    if not arm.done():
                        arm.stop()
                        msg = "STOPPED"
                        go("greet")
                        continue
                    break
                if k == ord("q"):
                    break
                if k == ord("h") and state in ("greet", "dialogue") and arm.done():
                    offer_hand()
                if k == ord("m"):
                    mirror = not mirror
                if k == ord("s"):
                    sound = not sound
                if k == ord("r") and state == "fault":
                    arm.sdk.ResetAllError()
                    time.sleep(0.3)
                    if read_status(arm.sdk)["fault"] == (0, 0):
                        if arm.dragging:
                            arm.drag(False)
                        elif arm.sdk.Mode(0) != 0:
                            print("automatic mode refused")
                        msg = "fault cleared"
                        go("greet")
        finally:
            arm.close()
            det.close()
            cam.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
