"""Live gesture dialogue demo (no arm yet): open palm = wake / stop, point, thumbs up = yes, thumbs down = no.

    uv run python scripts/gesture_live.py                   # laptop webcam (index 0), mirrored selfie view
    uv run python scripts/gesture_live.py --camera zed-uvc  # the ZED over USB

Hold a pose still for ~0.8 s (the ring around your hand fills up). The window shows the current step and
which gestures it listens to; the terminal prints every gesture and the action the arm would do.
Arm actions are simulated (busy for --busy s). Keys: m = mirror, s = sound on/off, q / Esc = quit.
Logic: vision/gestures.py (poses), tasks/gesture_flow.py (dialogue).
"""

import _common  # noqa: F401

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import cv2

from tasks.gesture_flow import GestureFlow
from vision.camera import open_camera
from vision.gestures import PoseHold, classify_pose
from vision.hands import HandDetector, draw_hands

SOUNDS = {"nod": "Tink", "hover": "Pop", "set_table": "Glass", "clear_table": "Glass", "move": "Glass",
          "cancel": "Bottle", "stop": "Funk"}
STATE_COLORS = {"idle": (160, 160, 160), "listening": (255, 200, 0), "target": (255, 120, 0),
                "confirm": (0, 200, 255), "busy": (0, 220, 0)}  # BGR
POSE_NAMES = {"open_palm": "OPEN PALM", "point": "POINT", "thumbs_up": "THUMBS UP", "thumbs_down": "THUMBS DOWN"}


def play(action: str, enabled: bool) -> None:
    f = Path(f"/System/Library/Sounds/{SOUNDS.get(action, 'Tink')}.aiff")
    if enabled and f.exists() and shutil.which("afplay"):
        subprocess.Popen(["afplay", str(f)])


def text(img, s, org, scale=0.7, col=(255, 255, 255), th=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help="OpenCV index (default 0 = laptop cam), zed-uvc, replay:<dir>")
    ap.add_argument("--no-mirror", action="store_true", help="don't mirror the image (default: selfie view)")
    ap.add_argument("--busy", type=float, default=4.0, help="simulated arm action duration (s)")
    ap.add_argument("--no-sound", action="store_true")
    args = ap.parse_args()

    cam = open_camera(args.camera)
    det = HandDetector(num_hands=2, min_confidence=0.5)
    hold, flow = PoseHold(), GestureFlow()
    mirror, sound = not args.no_mirror, not args.no_sound
    marks = []  # (xy, label) of pointed spots
    win = "gestures (q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print("Open palm to wake. Hold each pose still for ~1 s.")
    try:
        while True:
            img = cam.read()
            if mirror:
                img = cv2.flip(img, 1)
            det.mirrored = mirror
            t = time.perf_counter()
            hands = det(img, t)
            ev = hold.update(hands, t)
            if flow.state == "busy" and t - flow._t_state > args.busy:
                print(f"[{time.strftime('%H:%M:%S')}]   arm: done ({flow.busy_with})", flush=True)
                flow.done(t)
                marks = []
            before = flow.state
            actions = flow.update(ev, t)
            if ev:
                used = "" if actions else "  (ignored here)"
                print(f"[{time.strftime('%H:%M:%S')}] gesture: {POSE_NAMES[ev.pose]}{used}", flush=True)
            for a in actions:
                print(f"[{time.strftime('%H:%M:%S')}]   arm: {a[0]}{a[1:] and ' ' + str([tuple(int(v) for v in p) for p in a[1:]])}"
                      f"   ({before} -> {flow.state})", flush=True)
                play(a[0], sound)
                if a[0] == "hover":
                    marks.append((tuple(int(v) for v in a[1]), "item" if flow.state == "target" else "to"))
                if a[0] in ("cancel", "stop"):
                    marks = []

            vis = draw_hands(img, hands, boxes=False)
            for h in hands:  # live pose label (before it is held long enough)
                p = classify_pose(h)
                if p:
                    x0, y0, _, _ = h.bbox
                    text(vis, POSE_NAMES[p], (x0, max(20, y0 - 12)), 0.6)
            if hold.hand is not None and hold.progress > 0:
                c = tuple(int(v) for v in hold.hand.points[[0, 5, 9, 13, 17]].mean(axis=0))
                r = int(1.3 * max(abs(hold.hand.points[0] - hold.hand.points[9]).max(), 20))
                col = (0, 255, 0) if hold.progress >= 1 else (255, 255, 255)
                cv2.ellipse(vis, c, (r, r), -90, 0, 360 * hold.progress, col, 6, cv2.LINE_AA)
            for xy, label in marks:
                cv2.drawMarker(vis, xy, (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
                text(vis, label, (xy[0] + 12, xy[1] - 12), 0.6, (0, 0, 255))
            col = STATE_COLORS[flow.state]
            w = vis.shape[1]
            cv2.rectangle(vis, (0, 0), (w, 80), (0, 0, 0), -1)
            text(vis, flow.state.upper(), (12, 34), 1.0, col, 2)
            text(vis, flow.prompt, (12, 66), 0.6, (255, 255, 255), 1)
            text(vis, f"m mirror  s sound {'on' if sound else 'off'}  q quit", (w - 300, 34), 0.5, (180, 180, 180), 1)
            cv2.imshow(win, vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("m"):
                mirror = not mirror
            if k == ord("s"):
                sound = not sound
    finally:
        det.close()
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
