"""Camera calibration by touching the board: lay the ChArUco board FLAT on the table, put the tool tip on a few
of its corners, press Enter. Needs no printed marker, no gripping and no hand measurements (~3 minutes).

    uv run python scripts/calibrate_touch.py --camera zed            # 8 touches on 8 well-spread corners
    uv run python scripts/calibrate_touch.py --camera zed --positions 2 --drag   # board at 2 places, hand-guide the arm

Steps it walks you through: (1) the camera photographs the board (the board must not move afterwards);
(2) it saves vision/calib/touch_targets.png (camera view, the corners to touch numbered 1, 2, ...) and asks for
each one: put the TOOL TIP exactly on that corner (where 4 squares meet), press Enter (s = skip); the arm is only
READ, nothing is commanded; --drag switches hand-guiding on for you (hold the arm: it sags if the payload isn't
set); (3) it fits the board pose in the robot frame from the touches, maps all 24 corners to robot coordinates and
solves the camera pose from them (PnP). table_z comes from the touched heights.
--positions N repeats this with the board moved to N places: spread them over the workspace, the accuracy
away from the board is limited by how far apart the touched points are.
The controller's TCP must be the tool tip you touch with (a wrong tool length shows up as a table_z error).
Writes vision/calib/table.json (same file as calibrate_camera.py) and table_check.png.
"""

from __future__ import annotations

import _common  # noqa: F401  (repo root on sys.path)

import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np
from fairino_check import add_target_args, confirm, connect, read_status, set_manual

from vision.calibration import (DEFAULT_CALIB, board_corners_page, camera_pose_from_points, detect_board,
                                fit_rigid, table_calibration_from_pose)
from vision.camera import open_camera

MIN_CORNERS = 12  # of 24 seen, else the photo is rejected


def capture_board(cam, n_frames: int) -> dict:
    """{corner id: (u, v)} averaged over n_frames (ids seen in at least half of them)."""
    per_id: dict[int, list] = {}
    for _ in range(n_frames):
        for i, uv in detect_board(cam.read()).items():
            per_id.setdefault(i, []).append(uv)
    return {i: np.mean(v, axis=0) for i, v in per_id.items() if len(v) >= max(1, n_frames // 2)}


def pick_targets(ids, n: int) -> list[int]:
    """n corners as far apart as possible (farthest-point sampling in board coordinates), starting at an extreme."""
    page = board_corners_page()
    ids = sorted(ids)
    chosen = [max(ids, key=lambda i: page[i].sum())]
    while len(chosen) < min(n, len(ids)):
        chosen.append(max((i for i in ids if i not in chosen),
                          key=lambda i: min(np.linalg.norm(page[i] - page[c]) for c in chosen)))
    return chosen


def describe(i: int) -> str:
    x, y = board_corners_page()[i] * 1000
    v = "top" if y > 20 else "bottom" if y < -20 else "middle"
    h = "right" if x > 20 else "left" if x < -20 else "centre"
    return f"{v}-{h} of the grid, reading the board with the calib.io text on the LEFT"


def touch_position(robot, ids: list[int]) -> tuple[list[int], np.ndarray]:
    """Ask for each corner in turn; returns the corner ids actually touched and the TCP positions [m]."""
    done, pts = [], []
    for k, i in enumerate(ids, 1):
        ans = input(f"[{k}/{len(ids)}] tool tip on corner {i} ({describe(i)}), then Enter (s = skip): ")
        if ans.strip().lower() == "s":
            continue
        done.append(i)
        pts.append(robot.get_tcp_pose()[:3, 3].copy())
        print(f"    tip at {np.round(pts[-1], 4)} m")
    return done, np.array(pts)


def board_in_robot(done, pts) -> tuple[np.ndarray, float]:
    """Board (page) frame -> robot base frame from the touched corners: T_base_page and fit RMS [mm]."""
    if len(done) < 3:
        raise SystemExit("Need >= 3 touched corners.")
    P = np.c_[board_corners_page()[done], np.zeros(len(done))]
    T, rms = fit_rigid(P, pts)
    for i, p, q in zip(done, P, pts):
        print(f"    corner {i:>2}: touch vs board fit {np.linalg.norm(T[:3, :3] @ p + T[:3, 3] - q) * 1000:5.1f} mm")
    tilt = np.degrees(np.arccos(np.clip(T[2, 2], -1, 1)))
    print(f"    board fit RMS {rms * 1000:.1f} mm, board tilted {tilt:.1f} deg from horizontal, "
          f"surface z = {T[2, 3] * 1000:.0f} mm")
    if rms > 0.004:
        print("    WARNING: touches don't match the board geometry (> 4 mm): tip not on the corners, wrong corner "
              "ids, board curled/not flat, or wrong TCP/tool offset.")
    return T, rms * 1000


def save_check(img, found, touched_px, path: Path, targets=None) -> None:
    out = img.copy()
    for i, uv in found.items():
        cv2.circle(out, tuple(int(round(c)) for c in uv), 3, (0, 255, 0), -1)
    pts = np.array(list(found.values()), dtype=float)
    gap = min(np.linalg.norm(p - pts, axis=1)[np.linalg.norm(p - pts, axis=1) > 0].min() for p in pts) if len(pts) > 1 else 40
    r = int(np.clip(gap * 0.4, 9, 18))  # badge radius: never wider than the corner spacing, so badges can't overlap
    for n, i in enumerate(targets or [], 1):  # numbered badge on the corner (the number = order of the prompts)
        u, v = (int(round(c)) for c in found[i])
        cv2.circle(out, (u, v), r, (0, 0, 255), -1)
        cv2.circle(out, (u, v), r, (255, 255, 255), 2)
        scale = r / 18 * 0.9
        (tw, th), _ = cv2.getTextSize(str(n), cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(out, str(n), (u - tw // 2, v + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
    for u, v in touched_px:
        cv2.drawMarker(out, (int(round(u)), int(round(v))), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
    cv2.imwrite(str(path), out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_target_args(p)
    p.add_argument("--camera", default="zed", help="zed | zed:<host> (default zed)")
    p.add_argument("--touches", type=int, default=8, help="corners to touch per board position (default 8, min 3)")
    p.add_argument("--positions", type=int, default=1, help="board positions (default 1)")
    p.add_argument("--frames", type=int, default=10, help="frames averaged per photo (default 10)")
    p.add_argument("--drag", action="store_true", help="switch drag (hand-guiding) mode on while you touch")
    p.add_argument("--out", default=str(DEFAULT_CALIB))
    args = p.parse_args()
    if args.touches < 3:
        raise SystemExit("--touches must be >= 3")

    with connect(args.ip, args.sim, args.viewer) as robot, open_camera(args.camera) as cam:
        sdk = robot.robot
        K = getattr(cam, "K", None)
        if K is None:
            raise SystemExit("This camera has no intrinsics (K): use a ZED.")
        time.sleep(0.3)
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
        xyz, px, z_board, rms_list, img_last = [], [], [], [], None
        touched_px, touched_xyz = [], []
        try:
            for pos in range(args.positions):
                if pos:
                    input(f"\nMove the board to a new place (flat, whole board in view, spread over the workspace), "
                          f"then Enter ({pos + 1}/{args.positions}): ")
                print(f"\nBoard position {pos + 1}/{args.positions}: photographing ...")
                found = capture_board(cam, args.frames)
                img_last = cam.read()
                if len(found) < MIN_CORNERS:
                    print(f"Only {len(found)}/24 corners seen (need {MIN_CORNERS}): whole board in view, flat, no glare?")
                    if pos == 0:
                        raise SystemExit(1)
                    continue
                targets = pick_targets(found, args.touches)
                chk = Path(args.out).with_name("touch_targets.png")
                save_check(img_last, found, [], chk, targets)
                print(f"{len(found)}/24 corners seen. Corners to touch, in order: {targets}  (picture: {chk})")
                done, pts = touch_position(robot, targets)
                T_bp, rms_mm = board_in_robot(done, pts)
                page = board_corners_page()
                for i, uv in found.items():
                    xyz.append(T_bp[:3, :3] @ [*page[i], 0.0] + T_bp[:3, 3])
                    px.append(uv)
                z_board.append(T_bp[2, 3])
                rms_list.append(rms_mm)
                for i, q in zip(done, pts):
                    touched_px.append(found[i])
                    touched_xyz.append(q)
        finally:
            if drag:
                sdk.DragTeachSwitch(0)
                print("Drag mode OFF.")
                set_manual(sdk)
        h, w = img_last.shape[:2]

    if not z_board:
        raise SystemExit("No board position was measured.")
    T, rms_px = camera_pose_from_points(xyz, px, K)
    # independent check: the TOUCHED points (not the board model) projected through the solved camera
    pc = (np.array(touched_xyz) - T[:3, 3]) @ T[:3, :3]
    uv = pc @ np.asarray(K).T
    chk_px = np.linalg.norm(uv[:, :2] / uv[:, 2:] - np.array(touched_px), axis=1)
    mm_per_px = float(np.mean(pc[:, 2]) / K[0][0] * 1000)
    print(f"\nCamera in robot base frame: position {np.round(T[:3, 3], 3)} m, viewing direction {np.round(T[:3, 2], 2)}")
    print(f"Reprojection of all board corners: RMS {rms_px:.2f} px; touched points: RMS {np.sqrt(np.mean(chk_px ** 2)):.2f} px "
          f"= about {np.sqrt(np.mean(chk_px ** 2)) * mm_per_px:.1f} mm at the board")
    if rms_px > 1.5 or np.sqrt(np.mean(chk_px ** 2)) * mm_per_px > 5:
        print("WARNING: large error: board moved during the touches? tip not exactly on the corners? Run again.")
    table_z = float(np.mean(z_board))
    cal = table_calibration_from_pose(T, K, (w, h), table_z, float(np.mean(rms_list)), len(xyz))
    path = cal.save(args.out)
    save_check(img_last, {}, [tuple(u) for u in uv[:, :2] / uv[:, 2:]], path.with_name("table_check.png"))
    print(f"Saved {path} (table z = {table_z:.3f} m, from the touched heights)")


if __name__ == "__main__":
    main()
