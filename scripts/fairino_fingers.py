"""Turn the gripper about its own axis (joint 6 only) so the fingers are horizontal or vertical.

    uv run python scripts/fairino_fingers.py                 # interactive (see commands below)
    uv run python scripts/fairino_fingers.py status          # READ ONLY: where do the fingers point?
    uv run python scripts/fairino_fingers.py horizontal      # one command, then exit
    uv run python scripts/fairino_fingers.py vertical
    uv run python scripts/fairino_fingers.py rotate -15      # turn the fingers 15 deg (right-hand rule about the tool axis)
    uv run python scripts/fairino_fingers.py calibrate       # "the fingers are HORIZONTAL right now": store the mount angle
    ... add --sim --viewer to try it on the simulated arm.

Only joint 6 moves, so the gripper tip (TCP) stays where it is. What horizontal / vertical mean:
  * gripper pointing sideways/forward (tool axis more than 45 deg from vertical):
        horizontal = the line between the fingers is parallel to the table, vertical = that line is upright
  * gripper pointing (roughly) down or up:
        horizontal = fingers side by side as seen from the robot base (line across),
        vertical   = the finger line points away from the base (one finger near, one far)
The fingers are symmetric, so a turn of 180 deg gives the same result: the script picks the smallest turn
that keeps joint 6 inside its limits.

Calibration: how the gripper is mounted on the flange is ONE number, `finger_axis_deg` in
sim/fairino/calibration.json (angle of the finger line from the tool X axis). Set it once: turn the
fingers until they look horizontal (any pose), then run `calibrate`. Re-do it if the gripper is remounted.

Interactive (in a terminal): UP / DOWN arrow = turn the fingers +2 / -2 deg per tap; HOLD the key
= continuous turn at 30 deg/s until you let go (--step, --jog-speed). h, v, s, c, q work as single keys,
':' lets you type a command such as +12.5. Hold detection uses your keyboard's key repeat.
d = drag (hand-guiding) on/off. In drag mode h / v briefly leave drag, turn joint 6, and go back into
drag, so you can: drag the arm, let go, press h, drag on. Arrow keys leave drag mode (press d again).
Typed-command mode (--lines, or when input is piped):
Commands:              h = horizontal, v = vertical, +5 / -5 / +1 / -12.5 = turn by that many degrees,
                       + / - = 5 deg, ++ / -- = 15 deg, s = status, c = calibrate, q = quit
Real robot: one 'yes' at the start; every turn bigger than 30 deg asks again.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import select
import sys
import time

import numpy as np
from fairino_check import (add_target_args, confirm, connect, print_status, problems_before_moving, read_status,
                           set_manual)

from sim.fairino.model import CALIBRATION_FILE, load_calibration

DOWN_THRESHOLD_DEG = 45.0  # tool axis within this angle of straight down/up -> "pointing down" rules
J6_MARGIN_DEG = 2.0
ASK_ABOVE_DEG = 30.0


# ------------------------------------------------------------------------------------- geometry
def tool_frame(robot, q_rad) -> np.ndarray:
    """Tool (TCP) rotation matrix for joint angles q, from the controller's FK (works on robot and sim)."""
    return robot.forward_kinematics(np.asarray(q_rad, float))


def finger_axis_world(T: np.ndarray, finger_axis_deg: float) -> np.ndarray:
    phi = np.radians(finger_axis_deg)
    return T[:3, :3] @ np.array([np.cos(phi), np.sin(phi), 0.0])


def target_direction(T: np.ndarray, mode: str) -> tuple[np.ndarray, str]:
    """World direction the finger line should have for 'horizontal' / 'vertical', projected onto the
    plane perpendicular to the tool axis. Returns (unit vector, explanation)."""
    a = T[:3, 2]  # tool axis (approach direction)
    z = np.array([0.0, 0.0, 1.0])
    tilt = np.degrees(np.arccos(np.clip(abs(a @ z), 0, 1)))  # 0 = pointing straight down/up
    if tilt < DOWN_THRESHOLD_DEG:
        r = np.array([T[0, 3], T[1, 3], 0.0])  # from the base towards the tool, in the table plane
        if np.linalg.norm(r) < 0.05:
            r = np.array([1.0, 0.0, 0.0])
        r /= np.linalg.norm(r)
        d = r if mode == "vertical" else np.cross(z, r)
        why = f"pointing {'down' if a[2] < 0 else 'up'} ({tilt:.0f} deg from vertical): " + (
            "finger line pointing away from the base" if mode == "vertical" else "fingers side by side (across)")
    else:
        d = z if mode == "vertical" else np.cross(a, z)
        why = f"pointing sideways ({90 - tilt:.0f} deg from horizontal): " + (
            "finger line upright" if mode == "vertical" else "finger line parallel to the table")
    d = d - (d @ a) * a  # project onto the plane the fingers can turn in
    return d / np.linalg.norm(d), why


def signed_angle(u, v, axis) -> float:
    """Angle [deg] that turns u onto v about axis (right-hand rule)."""
    return float(np.degrees(np.arctan2(np.cross(u, v) @ axis, u @ v)))


def describe(robot, q_rad, cal) -> dict:
    T = tool_frame(robot, q_rad)
    f = finger_axis_world(T, cal["finger_axis_deg"])
    out = {"T": T, "f": f}
    for mode in ("horizontal", "vertical"):
        d, why = target_direction(T, mode)
        ang = signed_angle(f, d, T[:3, 2])
        ang = (ang + 90) % 180 - 90  # symmetric fingers: 180 deg apart is the same
        out[mode] = (ang, why)
    return out


# ---------------------------------------------------------------------------------- J6 planning
def j6_sign(robot, q_rad) -> float:
    """+1 if increasing J6 turns the tool positively about its own axis (checked with FK, once)."""
    T0 = tool_frame(robot, q_rad)
    q1 = np.array(q_rad, float)
    q1[5] += np.radians(5)
    T1 = tool_frame(robot, q1)
    return float(np.sign(signed_angle(T0[:3, 0], T1[:3, 0], T0[:3, 2])))


def plan_j6(q_rad, turn_deg: float, sign: float, limits, symmetric: bool) -> float | None:
    """New J6 angle [deg] for a finger turn of turn_deg; with symmetric=True also try +/-180 deg."""
    j6 = np.degrees(q_rad[5])
    lo, hi = limits[5][0] + J6_MARGIN_DEG, limits[5][1] - J6_MARGIN_DEG
    options = [turn_deg] + ([turn_deg - 180, turn_deg + 180] if symmetric else [])
    ok = [j6 + sign * t for t in options if lo <= j6 + sign * t <= hi]
    return min(ok, key=lambda x: abs(x - j6)) if ok else None


# ------------------------------------------------------------------------------------- actions
class Session:
    def __init__(self, robot, sdk, args):
        self.robot, self.sdk, self.args = robot, sdk, args
        self.cal = load_calibration()
        self.cal.setdefault("finger_axis_deg", 0.0)
        self.limits = self.cal["soft_limits_deg"]
        err, lim = sdk.GetJointSoftLimitDeg()
        if err == 0 and lim:
            v = [float(x) for x in lim]
            self.limits = [(v[2 * i], v[2 * i + 1]) for i in range(6)]
        self.armed = False
        self.sign = None
        self.dragging = False
        self.drag_warned = False
        self.jog_gain = 1.0  # corrects vel% so the measured jog speed matches --jog-speed
        self._jog = None
        self._j6_target = None

    prompt_ctx = None  # set by key_loop: context manager that restores normal line input

    def ask(self, prompt: str) -> str:
        ctx = self.prompt_ctx() if self.prompt_ctx else contextlib.nullcontext()
        with ctx:
            return input(prompt)

    def q(self):
        return self.robot.get_joint_configuration()

    def status(self):
        q = self.q()
        info = describe(self.robot, q, self.cal)
        p = info["T"][:3, 3]
        print(f"\nTCP at ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}) m, J6 = {np.degrees(q[5]):.1f} deg, "
              f"finger mount angle {self.cal['finger_axis_deg']:.1f} deg"
              + ("" if "finger_axis_deg" in self.cal.get("fitted_keys", []) else " (NOT calibrated yet)"))
        for mode in ("horizontal", "vertical"):
            ang, why = info[mode]
            print(f"  {mode:10}: turn {ang:+6.1f} deg needed  [{why}]")

    def arm(self) -> bool:
        """Safety checks + one confirmation + automatic mode. Called before the first motion."""
        if self.armed:
            return True
        st = read_status(self.sdk)
        issues = problems_before_moving(st)
        if not issues:
            q0 = self.q()
            time.sleep(1.0)
            if np.degrees(np.abs(self.q() - q0)).max() > 0.2:
                issues.append("the arm moved in the last second: someone else is moving it")
        if issues:
            print("\nNOT moving, because:")
            for i in issues:
                print("  -", i)
            return False
        print(f"\nAbout to: set speed {self.args.speed}%, automatic mode; then only joint 6 turns. "
              "Area clear? E-stop in hand?")
        if not confirm(self.args):
            print("Aborted, nothing was sent.")
            return False
        if self.sdk.SetSpeed(self.args.speed) != 0:
            print("SetSpeed failed, nothing moved.")
            return False
        if st["mode"] != 0 and (err := self.sdk.Mode(0)) != 0:
            print(f"Switching to automatic mode was refused (error {err}). Nothing moved.")
            return False
        if not st["enabled"] and self.sdk.RobotEnable(1) != 0:
            print("RobotEnable(1) failed.")
            set_manual(self.sdk)
            return False
        self.armed = True
        self.sign = j6_sign(self.robot, self.q())
        return True

    def turn(self, turn_deg: float, symmetric: bool, label: str):
        if not self.arm():
            return
        q = self.q()
        j6_new = plan_j6(q, turn_deg, self.sign, self.limits, symmetric)
        if j6_new is None:
            print(f"Can't: joint 6 would leave its limits {self.limits[5]} (now {np.degrees(q[5]):.1f} deg).")
            return
        delta = j6_new - np.degrees(q[5])
        if abs(delta) < 0.05:
            print(f"Already {label}.")
            return
        if abs(delta) > ASK_ABOVE_DEG and not self.args.sim:
            if self.ask(f"Turn joint 6 by {delta:+.1f} deg? [y/N] ").strip().lower() not in ("y", "yes"):
                print("Skipped.")
                return
        if read_status(self.sdk)["fault"] != (0, 0):
            print(f"Controller fault {read_status(self.sdk)['fault']}: clear it first (fairino_check.py --reset).")
            return
        target = np.array(q, float)
        target[5] = np.radians(j6_new)
        print(f"  joint 6: {np.degrees(q[5]):.1f} -> {j6_new:.1f} deg ({label})")
        from airo_robots.awaitable_action import ACTION_STATUS_ENUM

        try:
            status = self.robot.move_to_joint_configuration(target, joint_speed=self.args.joint_speed).wait(timeout=60)
        except KeyboardInterrupt:
            self.sdk.StopMotion()
            print("Stopped by Ctrl+C.")
            return
        if status != ACTION_STATUS_ENUM.SUCCEEDED:
            self.sdk.StopMotion()
            print(f"Turn not completed ({status}); fault {read_status(self.sdk)['fault']}")

    # ---- arrow keys: tap = fixed step (MoveJ, not waited for), hold = continuous joint-6 jog
    def step_nowait(self, finger_deg: float):
        """Queue a finger turn of finger_deg from the LAST commanded J6 target (taps add up)."""
        if not self.arm():
            return
        q = self.q()
        base = self._j6_target if getattr(self, "_j6_target", None) is not None else np.degrees(q[5])
        lo, hi = self.limits[5][0] + J6_MARGIN_DEG, self.limits[5][1] - J6_MARGIN_DEG
        new = base + self.sign * finger_deg
        if not lo <= new <= hi:
            print(f"\r  joint 6 limit reached ({np.degrees(q[5]):.1f} deg)")
            return
        target = np.array(q, float)
        target[5] = np.radians(new)
        self.robot.move_to_joint_configuration(target, joint_speed=self.args.joint_speed)  # don't wait
        self._j6_target = new

    def jog_start(self, finger_dir: int) -> bool:
        """Start a continuous J6 jog in the finger direction finger_dir (+1/-1) at --jog-speed deg/s."""
        if not self.arm():
            return False
        self.sdk.StopMotion()  # drop a queued tap step
        q6 = float(np.degrees(self.q()[5]))
        j_dir = 1 if self.sign * finger_dir > 0 else 0
        lo, hi = self.limits[5][0] + J6_MARGIN_DEG, self.limits[5][1] - J6_MARGIN_DEG
        max_dis = (hi - q6) if j_dir == 1 else (q6 - lo)  # the controller never goes past this
        if max_dis < 0.5:
            print("\r  joint 6 limit reached")
            return False
        v_max = self.cal["movej"]["max_joint_vel_deg_s"] * self.args.speed / 100.0
        vel_pct = self.args.jog_speed / v_max * 100.0 * self.jog_gain
        if vel_pct > 100:
            print(f"\r  (jog capped: {self.args.jog_speed} deg/s needs more than 100 %, raise --speed)")
            vel_pct = 100.0
        jog = lambda: self.sdk.StartJOG(0, 6, j_dir, float(max_dis), vel=float(max(vel_pct, 1.0)), acc=100.0)  # noqa: E731
        err = jog()
        self._jog_manual = False
        if err != 0 and not self.args.sim:
            # Not documented whether the controller jogs in automatic mode (the web app jogs in manual):
            # try once in manual mode, switch back to automatic after the jog.
            if self.sdk.Mode(1) == 0 and (err2 := jog()) == 0:
                self._jog_manual = True
                err = 0
                print("\r  (jogging in manual mode: StartJOG was refused in automatic mode)")
            else:
                self.sdk.Mode(0)
                err = err if err else err2
        if err != 0:
            print(f"\r  StartJOG refused (error {err}); taps still work")
            return False
        self._jog = (time.perf_counter(), q6)
        self._j6_target = None
        return True

    def jog_stop(self):
        if getattr(self, "_jog", None) is None:
            return
        self.sdk.StopJOG(1)  # 1 = stop a joint jog with deceleration
        t0, q0 = self._jog
        self._jog = None
        held = time.perf_counter() - t0
        t_end = time.time() + 3
        while time.time() < t_end and read_status(self.sdk)["robot_state"] == 2:
            time.sleep(0.02)
        if getattr(self, "_jog_manual", False):
            self.sdk.Mode(0)  # back to automatic for taps / h / v
            self._jog_manual = False
        q6 = float(np.degrees(self.q()[5]))
        if held > 0.4:  # measure the real jog speed and correct the next one (accel phases included)
            measured = abs(q6 - q0) / held
            if measured > 1.0:
                self.jog_gain = float(np.clip(self.jog_gain * self.args.jog_speed / measured, 0.2, 5.0))
            print(f"\r  held {held:.1f} s: joint 6 {q0:.1f} -> {q6:.1f} deg (~{measured:.0f} deg/s)")

    # ---- drag (hand-guiding) mode
    def _wait_state(self, cond, timeout=3.0) -> bool:
        t_end = time.time() + timeout
        while time.time() < t_end:
            if cond(read_status(self.sdk)):
                return True
            time.sleep(0.05)
        return False

    def drag_on(self) -> bool:
        """Hand-guiding on (needs manual mode). The arm then holds only its own weight + the payload."""
        if self.dragging:
            return True
        if not self.arm():
            return False
        if not self.drag_warned:
            err, kg = self.sdk.GetTargetPayload(0) if hasattr(self.sdk, "GetTargetPayload") else (1, None)
            kg = float(kg) if err == 0 and kg is not None else None
            print(f"\r  Drag mode: the arm becomes free to move by hand. Configured payload: "
                  f"{'unknown' if kg is None else f'{kg:.2f} kg'}.")
            if kg is not None and kg < 0.05:
                print("\r  !! Payload is ~0 kg: with a gripper mounted the arm can SAG or DRIFT. Hold the arm.")
            if not self.args.sim and self.ask("  Type 'yes' to enable drag mode: ").strip().lower() != "yes":
                return False
            self.drag_warned = True
        if getattr(self, "_jog", None) is not None:
            self.jog_stop()
        self.sdk.StopMotion()
        if self.sdk.Mode(1) != 0:
            print("\r  Could not switch to manual mode for dragging.")
            return False
        err = self.sdk.DragTeachSwitch(1)
        if err != 0 or not self._wait_state(lambda st: st["robot_state"] == 4, 2.0):
            print(f"\r  Drag mode refused (error {err}).")
            self.sdk.Mode(0)
            return False
        self.dragging = True
        self._j6_target = None
        print("\r  DRAG MODE ON: move the arm by hand. d = drag off, h / v = snap the fingers (stays in drag).")
        return True

    def drag_off(self) -> bool:
        """Hand-guiding off, back to automatic mode so joint 6 can be commanded."""
        if not self.dragging:
            return True
        self.sdk.DragTeachSwitch(0)
        self._wait_state(lambda st: st["robot_state"] != 4, 3.0)
        time.sleep(0.2)
        for _ in range(10):  # Mode(0) right after drag was refused once on the real controller (error 123)
            if self.sdk.Mode(0) == 0:
                break
            time.sleep(0.2)
        else:
            print("\r  !! Could not switch back to automatic mode after drag.")
            self.dragging = False
            return False
        self.dragging = False
        print("\r  drag mode off")
        return True

    def snap(self, mode: str):
        """h / v: works in or out of drag mode; in drag mode it returns to drag afterwards."""
        was_dragging = self.dragging
        if was_dragging:
            print("\r  snapping: hands off the wrist ...")
            if not self.drag_off():
                return
        self.to_mode(mode)
        if was_dragging:
            self.drag_on()

    def to_mode(self, mode: str):
        ang, why = describe(self.robot, self.q(), self.cal)[mode]
        print(f"{mode}: {why}")
        self.turn(ang, symmetric=True, label=mode)

    def calibrate(self):
        """The fingers are horizontal NOW: store the mount angle that makes that true."""
        T = tool_frame(self.robot, self.q())
        d, why = target_direction(T, "horizontal")
        phi = float(np.degrees(np.arctan2(d @ T[:3, 1], d @ T[:3, 0])))  # d in tool XY
        phi = (phi + 90) % 180 - 90
        print(f"Calibrating: fingers are horizontal now [{why}] -> finger mount angle {phi:.1f} deg")
        if self.args.sim:
            print("(sim: shown but not saved; calibrate on the real gripper)")
            self.cal["finger_axis_deg"] = phi
            return
        cal = load_calibration()
        cal["finger_axis_deg"] = phi
        cal["fitted_keys"] = sorted(set(cal.get("fitted_keys", [])) | {"finger_axis_deg"})
        cal["fitted"] = sorted(set(cal.get("fitted", [])) | {f"finger_axis_deg by fairino_fingers.py calibrate "
                                                              f"{time.strftime('%Y-%m-%d %H:%M')}"})
        CALIBRATION_FILE.write_text(json.dumps(cal, indent=2) + "\n")
        self.cal = cal
        print(f"Saved to {CALIBRATION_FILE}")

    def close(self):
        if self._jog is not None:
            self.sdk.ImmStopJOG()
        if self.dragging:
            self.sdk.DragTeachSwitch(0)
            self._wait_state(lambda st: st["robot_state"] != 4, 3.0)
            self.dragging = False
        if self.armed:
            set_manual(self.sdk)


def run_command(s: Session, cmd: list[str]) -> bool:
    """Execute one command. Returns False to quit."""
    c = cmd[0].lower()
    if c in ("q", "quit", "exit"):
        return False
    if c in ("s", "status"):
        s.status()
    elif c in ("h", "horizontal"):
        s.snap("horizontal")
    elif c in ("v", "vertical"):
        s.snap("vertical")
    elif c in ("d", "drag"):
        s.drag_off() if s.dragging else s.drag_on()
    elif c in ("c", "calibrate"):
        s.calibrate()
    elif s.dragging and c not in ("s", "status", "c", "calibrate"):
        print("leaving drag mode for this turn (press d to drag again)")
        s.drag_off()
        return run_command(s, cmd)
    elif c in ("+", "-", "++", "--"):
        s.turn({"+": 5, "-": -5, "++": 15, "--": -15}[c], symmetric=False, label=f"turn {c}")
    elif c == "rotate" and len(cmd) > 1:
        s.turn(float(cmd[1]), symmetric=False, label=f"turn {float(cmd[1]):+g}")
    else:
        try:
            s.turn(float(c), symmetric=False, label=f"turn {float(c):+g}")
        except ValueError:
            print("Commands: h, v, +5 / -5 (any number), + / - (5), ++ / -- (15), s, c, q")
    return True


class Keys:
    """Single-key input (macOS/Linux terminals): arrows + letters without pressing Enter."""

    def __init__(self):
        import termios
        import tty

        self.termios, self.tty = termios, tty
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)

    def __enter__(self):
        self.tty.setcbreak(self.fd)  # no Enter needed, Ctrl+C still works
        return self

    def __exit__(self, *exc):
        self.termios.tcsetattr(self.fd, self.termios.TCSADRAIN, self.saved)

    @contextlib.contextmanager
    def cooked(self):
        """Normal line input (for prompts) inside the key loop."""
        self.termios.tcsetattr(self.fd, self.termios.TCSADRAIN, self.saved)
        try:
            yield
        finally:
            self.tty.setcbreak(self.fd)

    def read(self, timeout: float) -> list[str]:
        r, _, _ = select.select([sys.stdin], [], [], timeout)
        if not r:
            return []
        data = os.read(self.fd, 64).decode(errors="ignore")
        out, i = [], 0
        while i < len(data):
            if data.startswith(("\x1b[A", "\x1bOA"), i):
                out.append("UP")
                i += 3
            elif data.startswith(("\x1b[B", "\x1bOB"), i):
                out.append("DOWN")
                i += 3
            elif data[i] == "\x1b":
                i += 3 if i + 2 < len(data) else 1  # other arrows/escapes: ignore
            else:
                out.append(data[i])
                i += 1
        return out


KEY_HELP = ("keys: UP / DOWN = turn +/-{step:g} deg per tap, hold = {jog:g} deg/s | h = horizontal  v = vertical  "
            "d = drag mode on/off (h / v snap and stay in drag)  s = status  c = calibrate  "
            ": = type a command (e.g. +12.5)  q = quit")


def key_loop(s: Session, args) -> None:
    """Arrow keys: tap = +/-step deg, hold (key repeat) = continuous jog at --jog-speed."""
    repeat_gap, release = args.repeat_gap, args.release
    if not s.arm():
        return
    print("\n" + KEY_HELP.format(step=args.step, jog=args.jog_speed))
    last_dir, last_t, jogging = 0, 0.0, False
    with Keys() as kb:
        s.prompt_ctx = kb.cooked
        while True:
            now = time.perf_counter()
            if jogging and now - last_t > release:  # key released
                s.jog_stop()
                jogging = False
                s.status()
            for k in kb.read(0.02):
                now = time.perf_counter()
                if k in ("UP", "DOWN") and s.dragging:
                    print("\r  leaving drag mode for arrow-key turns (press d to drag again)")
                    s.drag_off()
                    last_dir, last_t = 0, 0.0
                    continue
                if k in ("UP", "DOWN"):
                    d = 1 if k == "UP" else -1
                    if jogging and d != last_dir:
                        s.jog_stop()
                        jogging = False
                    if jogging:
                        pass  # still held
                    elif d == last_dir and now - last_t < repeat_gap:  # key repeat -> it's held
                        jogging = s.jog_start(d)
                    else:  # a new tap
                        s.step_nowait(d * args.step)
                    last_dir, last_t = d, now
                    continue
                if jogging:
                    s.jog_stop()
                    jogging = False
                last_dir = 0
                if True:
                    if k in ("q", "Q", "\x04"):
                        return
                    if k == ":":
                        line = s.ask("command> ").strip()
                        if line:
                            run_command(s, line.split())
                            s.status()
                    elif k in "hvscd":
                        s._j6_target = None
                        run_command(s, [k])
                        if k in "hv":
                            s.status()
                    elif k in ("\n", " "):
                        pass
                    else:
                        print(KEY_HELP.format(step=args.step, jog=args.jog_speed))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="*", help="status | horizontal | vertical | rotate <deg> | calibrate "
                                               "(none = interactive)")
    add_target_args(p)
    p.add_argument("--speed", type=int, default=20, help="global speed override %% (default 20)")
    p.add_argument("--joint-speed", type=float, default=0.5, help="joint speed rad/s (default 0.5)")
    p.add_argument("--step", type=float, default=2.0, help="arrow keys: degrees per tap (default 2)")
    p.add_argument("--jog-speed", type=float, default=30.0, help="arrow keys held: deg/s (default 30)")
    p.add_argument("--repeat-gap", type=float, default=0.15,
                   help="arrow keys: two presses closer than this [s] = key held (default 0.15)")
    p.add_argument("--release", type=float, default=0.25,
                   help="arrow keys: no repeat for this long [s] = key released (default 0.25)")
    p.add_argument("--lines", action="store_true", help="interactive with typed commands + Enter (no arrow keys)")
    args = p.parse_args()
    if not 1 <= args.speed <= 100:
        raise SystemExit("--speed must be between 1 and 100 %")

    with connect(args.ip, args.sim, args.viewer) as robot:
        sdk = robot.robot
        time.sleep(0.5)
        s = Session(robot, sdk, args)
        print()
        print_status(read_status(sdk))
        try:
            s.status()
            cmd = " ".join(args.command).split()  # also accepts "rotate -20" as one argument
            if cmd:
                if cmd[0] != "status":
                    run_command(s, cmd)
                    s.status()
                return
            if not args.lines and sys.stdin.isatty() and sys.platform != "win32":
                key_loop(s, args)
                return
            print("\nCommands: h = horizontal, v = vertical, +5 / -5 = turn (any number), + / - = 5 deg, "
                  "++ / -- = 15 deg, s = status, c = calibrate (fingers are horizontal now), q = quit")
            while True:
                try:
                    line = input("fingers> ").strip()
                except EOFError:
                    break
                if not line:
                    continue
                if not run_command(s, line.split()):
                    break
                if line.split()[0].lower() not in ("s", "status", "c", "calibrate"):
                    s.status()
        finally:
            s.close()


if __name__ == "__main__":
    main()
