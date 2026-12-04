"""Camera <-> robot calibration WITHOUT a board: tool tip on a spot -> read the arm's TCP -> click the tip in the image.

    uv run python scripts/calibrate_click.py --camera zed:localhost --drag   # ZED served by zed_node on this laptop
    uv run python scripts/calibrate_click.py --camera zed --drag             # ZED opened directly (nothing else may use it)

Needs a display (OpenCV window). Per point (~20 s): put the TOOL TIP on a spot (--drag = hand-guide the arm) and hold
it still, press

    t   tip TOUCHING the table      r   tip RAISED above the table (any height, still visible)

The window freezes the camera frame and the arm position at that moment; click the tool tip in the frozen frame (a
loupe top-right helps), ENTER = accept, Esc = discard. Take >= 6 points: ~5 on the table spread over the whole working
area (far corners, not in a line) + 2-3 raised 10-25 cm (raised points make the depth along the view direction
accurate, important for this shallow camera angle). Then q = solve: it prints per-point errors and a leave-one-out check,
draws the re-projection (magenta circles should sit on the green crosses), and s = save vision/calib/table.json (same
file as calibrate_camera.py / calibrate_touch.py). u = undo last, d + digit = delete that point, Esc = quit.
The controller's TCP must be the tool tip you click. Camera must not move afterwards. The arm is only READ here.
"""

from __future__ import annotations

import _common  # noqa: F401  (repo root on sys.path)

import argparse
from pathlib import Path

import cv2
import numpy as np
from fairino_check import add_target_args, confirm, connect, read_status, set_manual

from vision.calibration import DEFAULT_CALIB, camera_pose_from_points, table_calibration_from_pose
from vision.camera import open_camera

WIN = "calibrate_click"
MIN_POINTS = 6
LOUPE, ZOOM = 15, 8  # loupe half-size [px] and magnification
FONT = cv2.FONT_HERSHEY_SIMPLEX


def project(T_base_cam, K, xyz):
    """Robot-frame points -> (pixels, distance along the optical axis [m])."""
    pc = (np.asarray(xyz, float) - T_base_cam[:3, 3]) @ T_base_cam[:3, :3]
    uv = pc @ np.asarray(K, float).T
    return uv[:, :2] / uv[:, 2:], pc[:, 2]


def solve(xyz, px, K):
    """-> (T_base_cam, per-point reprojection error [px], leave-one-out error [px] or None if < MIN_POINTS)."""
    xyz, px = np.asarray(xyz, float), np.asarray(px, float)
    T, _ = camera_pose_from_points(xyz, px, K)
    err = np.linalg.norm(project(T, K, xyz)[0] - px, axis=1)
    loo = None
    if len(xyz) >= MIN_POINTS:
        loo = np.zeros(len(xyz))
        for i in range(len(xyz)):
            keep = np.arange(len(xyz)) != i
            Ti, _ = camera_pose_from_points(xyz[keep], px[keep], K)
            loo[i] = np.linalg.norm(project(Ti, K, xyz[i:i + 1])[0][0] - px[i])
    return T, err, loo


def loupe(img, xy) -> np.ndarray:
    r = LOUPE
    x = int(np.clip(xy[0], 0, img.shape[1] - 1))
    y = int(np.clip(xy[1], 0, img.shape[0] - 1))
    pad = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_CONSTANT)
    big = cv2.resize(pad[y:y + 2 * r + 1, x:x + 2 * r + 1], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    c = big.shape[0] // 2
    cv2.line(big, (c - 20, c), (c + 20, c), (0, 0, 255), 1)
    cv2.line(big, (c, c - 20), (c, c + 20), (0, 0, 255), 1)
    cv2.rectangle(big, (0, 0), (big.shape[1] - 1, big.shape[0] - 1), (255, 255, 255), 2)
    return big


class Session:
    """State + key/mouse handling (no window code, so it can be driven without a display)."""

    def __init__(self, cam, robot, K):
        self.cam, self.robot, self.K = cam, robot, np.asarray(K, float)
        self.pts: list[dict] = []  # {"xyz": tip in robot frame, "px": clicked pixel, "table": touching the table}
        self.frozen = None  # {"img", "xyz", "table"} while waiting for the click
        self.click = None
        self.mouse = None
        self.armed_delete = False
        self.result = None  # solution being reviewed
        self.msg = ""
        self.last_live = None

    def on_mouse(self, event, x, y, *_):
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and self.frozen:
            self.click = (x, y)

    def on_key(self, k: int) -> str | None:
        """Returns "save" / "quit" to end the session."""
        c = chr(k) if 0 <= k < 128 else ""
        if self.frozen:
            if k in (13, 10):
                if self.click is None:
                    self.msg = "click the tool tip first"
                else:
                    self.pts.append({"xyz": self.frozen["xyz"], "px": np.array(self.click, float),
                                     "table": self.frozen["table"]})
                    self.msg = f"point {len(self.pts)} saved"
                    self.frozen = self.click = self.result = None
            elif k == 27:
                self.frozen = self.click = None
                self.msg = "discarded"
            return None
        if self.result is not None:
            if c == "s":
                return "save"
            self.result = None
            self.msg = "back to recording"
            return None
        if self.armed_delete:
            self.armed_delete = False
            if c.isdigit() and 1 <= int(c) <= len(self.pts):
                self.pts.pop(int(c) - 1)
                self.msg = f"deleted point {c}"
            else:
                self.msg = "delete cancelled"
            return None
        if c in ("t", "r"):
            img = self.cam.read()
            xyz = np.asarray(self.robot.get_tcp_pose())[:3, 3].copy()
            self.frozen, self.click = {"img": img, "xyz": xyz, "table": c == "t"}, None
            print(f"    tip at {np.round(xyz, 4)} m ({'table' if c == 't' else 'raised'})")
        elif c == "u" and self.pts:
            self.pts.pop()
            self.msg = "undone"
        elif c == "d":
            self.armed_delete = True
            self.msg = "delete which point? press its number (1-9)"
        elif c == "q":
            self.solve_now()
        elif k == 27:
            return "quit"
        return None

    def solve_now(self) -> None:
        n, n_table = len(self.pts), sum(p["table"] for p in self.pts)
        if n < MIN_POINTS or n_table < 2:
            self.msg = f"need >= {MIN_POINTS} points with >= 2 on the table (have {n}, {n_table} on the table)"
            return
        xyz = np.array([p["xyz"] for p in self.pts])
        px = np.array([p["px"] for p in self.pts])
        T, err, loo = solve(xyz, px, self.K)
        depth = project(T, self.K, xyz)[1]
        mm = err * depth / self.K[0][0] * 1000
        tz = np.array([p["xyz"][2] for p in self.pts if p["table"]])
        self.result = dict(T=T, err=err, loo=loo, mm=mm, xyz=xyz, px=px, table_z=float(tz.mean()))
        print(f"\n{n} points ({n_table} table, {n - n_table} raised). Camera at {np.round(T[:3, 3], 3)} m, "
              f"viewing direction {np.round(T[:3, 2], 2)}")
        for i, p in enumerate(self.pts):
            print(f"  #{i + 1} {'table ' if p['table'] else 'raised'}  fit {err[i]:4.1f} px ({mm[i]:4.1f} mm)   "
                  f"leave-one-out {loo[i]:5.1f} px")
        worst = int(np.argmax(loo))
        rms_loo = float(np.sqrt(np.mean(loo ** 2)))
        print(f"  fit RMS {np.sqrt(np.mean(err ** 2)):.1f} px (~{mm.mean():.1f} mm), leave-one-out RMS {rms_loo:.1f} px; "
              f"table z = {self.result['table_z'] * 1000:.0f} mm (spread {tz.std() * 1000:.1f} mm)")
        notes = []
        if rms_loo > 5 or err.max() > 6:
            notes.append(f"BAD: point #{worst + 1} is the likeliest wrong click/touch (leave-one-out {loo[worst]:.1f} px): "
                         "press a key, then d + its number, and retake it")
        if n == n_table:
            notes.append("no raised points: the depth along the view direction is weakly determined, add 2-3 (r)")
        if tz.std() > 0.005:
            notes.append("table touches differ by > 5 mm in height: tip not really on the table, or TCP/tool offset wrong")
        print("  " + ("\n  ".join(notes) if notes else "looks good") + "\n  -> s = save, any other key = keep recording")
        self.msg = "solved: s = SAVE, any other key = keep recording"

    def render(self, live) -> np.ndarray:
        base = self.frozen["img"].copy() if self.frozen else live.copy()
        if not self.frozen:
            self.last_live = live
        raw = base.copy()
        h, w = base.shape[:2]
        for n, p in enumerate(self.pts, 1):
            u, v = (int(round(c)) for c in p["px"])
            cv2.drawMarker(base, (u, v), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
            cv2.putText(base, str(n), (u + 8, v - 8), FONT, 0.6, (0, 255, 0), 2)
        if self.result:
            for u, v in project(self.result["T"], self.K, self.result["xyz"])[0]:
                cv2.circle(base, (int(round(u)), int(round(v))), 9, (255, 0, 255), 2)
        if self.click:
            cv2.drawMarker(base, self.click, (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
        if self.frozen and self.mouse:
            lp = loupe(raw, self.click or self.mouse)
            base[70:70 + lp.shape[0], w - 10 - lp.shape[1]:w - 10] = lp
        n_table = sum(p["table"] for p in self.pts)
        if self.frozen:
            top = "CLICK THE TOOL TIP (loupe on the right), ENTER = accept, Esc = discard"
        elif self.result:
            top = "s = SAVE   any other key = keep recording   (green = clicked, magenta = re-projected)"
        else:
            top = (f"t = tip ON table   r = tip RAISED   u undo   d+N delete   q solve   Esc quit   |   "
                   f"{len(self.pts)} points ({n_table} table, {len(self.pts) - n_table} raised)")
        cv2.rectangle(base, (0, 0), (w, 52), (0, 0, 0), -1)
        cv2.putText(base, top, (8, 22), FONT, 0.6, (255, 255, 255), 2)
        cv2.putText(base, self.msg, (8, 44), FONT, 0.6, (0, 220, 255), 2)
        return base


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_target_args(p)
    p.add_argument("--camera", default="zed", help="zed | zed:<host> (default zed; zed:localhost if zed_node runs here)")
    p.add_argument("--drag", action="store_true", help="switch drag (hand-guiding) mode on while you place the tip")
    p.add_argument("--out", default=str(DEFAULT_CALIB))
    args = p.parse_args()

    with connect(args.ip, args.sim, args.viewer) as robot, open_camera(args.camera) as cam:
        sdk = robot.robot
        K = getattr(cam, "K", None)
        if K is None:
            raise SystemExit("This camera has no intrinsics (K): use a ZED.")
        h, w = cam.read().shape[:2]
        drag = False
        if args.drag:
            st = read_status(sdk)
            if st["fault"] != (0, 0):
                raise SystemExit(f"Controller fault {st['fault']}: clear it first (fairino_check.py --reset --manual).")
            print("Turning drag mode ON. Hold the arm: it can sag if the payload isn't configured.")
            if not confirm(args):
                return
            if sdk.Mode(1) != 0 or sdk.DragTeachSwitch(1) != 0:
                raise SystemExit("Could not enable drag mode.")
            drag = True
        s = Session(cam, robot, K)
        cv2.namedWindow(WIN)
        cv2.setMouseCallback(WIN, s.on_mouse)
        act = None
        try:
            while act is None:
                live = None if s.frozen else cam.read()
                cv2.imshow(WIN, s.render(live))
                k = cv2.waitKey(30)
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    act = "quit"
                elif k != -1:
                    act = s.on_key(k & 0xFF)
        finally:
            cv2.destroyAllWindows()
            if drag:
                sdk.DragTeachSwitch(0)
                print("Drag mode OFF.")
                set_manual(sdk)

    if act != "save" or s.result is None:
        print("Nothing saved.")
        return
    r = s.result
    cal = table_calibration_from_pose(r["T"], K, (w, h), r["table_z"], float(np.mean(r["mm"])), len(r["xyz"]))
    path = cal.save(args.out)
    chk = s.last_live.copy()
    for u, v in r["px"]:
        cv2.drawMarker(chk, (int(round(u)), int(round(v))), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
    for u, v in project(r["T"], K, r["xyz"])[0]:
        cv2.circle(chk, (int(round(u)), int(round(v))), 9, (255, 0, 255), 2)
    cv2.imwrite(str(Path(path).with_name("table_check.png")), chk)
    print(f"Saved {path} (table z = {r['table_z']:.3f} m) + table_check.png")


if __name__ == "__main__":
    main()
