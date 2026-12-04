"""Live gesture dialogue demo on the 3D ZED stream (+ optional 3D object matching via ObjectLocator).

    uv run python scripts/gesture_live.py                   # ZED 3D stream on this laptop
    uv run python scripts/gesture_live.py --camera zed:wolf.local
    uv run python scripts/gesture_live.py --camera 0        # laptop webcam (mirrored selfie view)

Hold a pose still for ~0.8 s (the ring around your hand fills up). Open palm = wake / stop,
point = select item / destination, thumbs up = yes, thumbs down = no.
When vision calibration (vision/calib/table.json) exists, pointed spots are mapped to 3D robot
coordinates and matched to the nearest detected object. Keys: o = rescan objects, d = depth panel,
m = mirror, s = sound on/off, q / Esc = quit.
"""

import _common  # noqa: F401

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from zed_live import depth_panel, open_live_camera

from tasks.gesture_flow import GestureFlow
from vision.api import ObjectLocator, match_object_at
from vision.calibration import DEFAULT_CALIB
from vision.camera import supports_depth
from vision.gestures import PoseHold, classify_pose
from vision.hand_point import pixel_to_robot_3d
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
    ap.add_argument("--camera", default="zed",
                    help="zed (USB 3D, default), zed:<host>, zed-uvc, OpenCV index, replay:<dir>")
    ap.add_argument("--calib", default=str(DEFAULT_CALIB), help="table calibration JSON for 3D object lookup")
    ap.add_argument("--seg", default="yoloe", choices=["yoloe", "background"])
    ap.add_argument("--conf", type=float, default=0.35, help="YOLOE confidence threshold (default 0.35)")
    ap.add_argument("--no-objects", action="store_true", help="skip ObjectLocator even if calibration exists")
    ap.add_argument("--depth", action="store_true", help="show side-by-side depth panel when available")
    ap.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout [s] for zed:<host>")
    ap.add_argument("--no-mirror", action="store_true", help="don't mirror the image (default: off for ZED, on for webcam)")
    ap.add_argument("--busy", type=float, default=4.0, help="simulated arm action duration (s)")
    ap.add_argument("--no-sound", action="store_true")
    args = ap.parse_args()

    cam = open_live_camera(args.camera, args.timeout)
    from vision.roi import load_optional_roi
    det = HandDetector(num_hands=2, min_confidence=0.5,  # ZED: hands only in/above the object ROI
                       roi=load_optional_roi() if args.camera.startswith("zed") else None)
    hold, flow = PoseHold(), GestureFlow()
    mirror = (not args.no_mirror) and (not args.camera.startswith("zed"))
    sound, show_depth = not args.no_sound, args.depth
    locator = None
    objs = []
    if not args.no_objects and supports_depth(cam) and Path(args.calib).exists():
        locator = ObjectLocator(cam, calib=args.calib, seg=args.seg, seg_kw={"conf": args.conf}, frames=3)
        objs = locator.get_objects()
        flow.table_set = bool(objs)
        print(f"Detected {len(objs)} object(s) on the table.")
    elif not args.no_objects and not Path(args.calib).exists():
        print(f"No table calibration at {args.calib}: running gesture dialogue without 3D object matching.")

    marks = []  # (xy, label) of pointed spots
    win = "gestures (q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print("Open palm to wake. Hold each pose still for ~1 s.")
    try:
        while True:
            try:
                img = cam.read()
            except Exception as e:
                print(f"read error: {e}", flush=True)
                time.sleep(0.2)
                continue
            depth = cam.read_depth() if supports_depth(cam) else None
            K = getattr(cam, "K", None)
            if mirror:
                img = cv2.flip(img, 1)
                if depth is not None:
                    depth = cv2.flip(depth, 1)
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
                    tip_px = a[1]
                    tag = "item" if flow.state == "target" else "to"
                    if locator is not None:
                        u_unm = (img.shape[1] - 1 - tip_px[0]) if mirror else tip_px[0]
                        d_unm = cv2.flip(depth, 1) if (mirror and depth is not None) else depth
                        xyz, used_d = pixel_to_robot_3d((u_unm, tip_px[1]), d_unm, K, locator.calib)
                        src = "3D" if used_d else "plane"
                        if flow.state == "target":
                            m = match_object_at(objs, xyz)
                            tag = f"{m.label}" if m else "none"
                            if m is not None:
                                ox, oy, oz = m.position
                                print(f"    -> matched {m.label} (conf {m.confidence:.2f}) at "
                                      f"({ox:+.3f}, {oy:+.3f}, {oz:+.3f}) m  [pointer {src}: "
                                      f"({xyz[0]:+.3f}, {xyz[1]:+.3f}, {xyz[2]:+.3f}) m]", flush=True)
                            else:
                                print(f"    -> no object near ({xyz[0]:+.3f}, {xyz[1]:+.3f}) m [{src}]", flush=True)
                        else:
                            print(f"    -> destination [{src}]: ({xyz[0]:+.3f}, {xyz[1]:+.3f}, {xyz[2]:+.3f}) m", flush=True)
                    marks.append((tuple(int(v) for v in tip_px), tag))
                if a[0] in ("cancel", "stop"):
                    marks = []

            vis = draw_hands(img, hands, boxes=False, depth=depth, K=K)
            if locator is not None and not mirror:
                for o in objs:
                    if len(o.footprint) >= 3:
                        pts3 = np.c_[o.footprint, np.full(len(o.footprint), o.table_z)]
                        T_cb = np.linalg.inv(np.asarray(locator.calib.T_base_cam, float))
                        pc = pts3 @ T_cb[:3, :3].T + T_cb[:3, 3]
                        uv = (pc @ np.asarray(K, float).T)
                        uv = (uv[:, :2] / uv[:, 2:]).astype(np.int32)
                        cv2.polylines(vis, [uv], True, (0, 255, 255), 2)
                        text(vis, f"{o.label} {o.confidence:.2f}", tuple(uv[0]), 0.5, (0, 255, 255), 1)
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
            hint = "o scan  d depth  m mirror  s sound  q quit" if locator else "d depth  m mirror  s sound  q quit"
            text(vis, hint, (w - 430, 34), 0.5, (180, 180, 180), 1)
            if show_depth and depth is not None:
                vis = np.hstack([vis, depth_panel(depth)])
            cv2.imshow(win, vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("o") and locator is not None:
                objs = locator.get_objects()
                flow.table_set = bool(objs)
                print(f"Rescanned: {len(objs)} object(s) on the table.")
            if k == ord("d"):
                show_depth = not show_depth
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
