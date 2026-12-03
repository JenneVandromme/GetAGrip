"""Record raw ZED frames (colour + depth + K + capture time) to work on offline.

    uv run python scripts/record_zed.py --tag board          # live window: SPACE save, A auto-save on/off, Q quit
    uv run python scripts/record_zed.py --tag objects --every 1 --count 30   # no keys needed (also headless)

Frames go to data/<session>/<tag>_NNNN.npz (+ .jpg preview); the session folder is shared by all tags, so
record every scenario of one camera setup into the same session. Replay them anywhere:
    uv run python scripts/calibrate_camera.py --camera "replay:data/<session>/board_*.npz"
    uv run python scripts/locate_objects.py  --camera "replay:data/<session>/objects_*.npz" --show

Suggested tags: board (board flat on the table, nothing else), empty (empty table), single_<label>
(one object, several positions), objects (all objects, incl. touching), arm (arm in view).
Don't move the camera within a session; if it moves, start a new --session.
"""

import _common  # noqa: F401

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from vision.calibration import detect_board
from vision.camera import open_camera, save_frame


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="zed", help="zed (USB on this laptop) | zed:<host> (Jetson node)")
    ap.add_argument("--session", default=time.strftime("zed_%Y%m%d"), help="folder name under --root")
    ap.add_argument("--root", default="data")
    ap.add_argument("--tag", required=True, help="scenario name, e.g. board, empty, objects, single_coffee_cup")
    ap.add_argument("--every", type=float, default=0.0, help="auto-save every N seconds (0 = keys only)")
    ap.add_argument("--count", type=int, default=0, help="stop after N saved frames (0 = until Q)")
    ap.add_argument("--note", default="", help="free text stored in the session's notes.jsonl")
    ap.add_argument("--no-window", action="store_true", help="headless: needs --every and --count")
    args = ap.parse_args()
    if args.no_window and not (args.every > 0 and args.count > 0):
        ap.error("--no-window needs --every and --count")

    out = Path(args.root) / args.session
    out.mkdir(parents=True, exist_ok=True)
    n = len(list(out.glob(f"{args.tag}_*.npz")))
    saved, auto, last = 0, args.every > 0, 0.0
    with open_camera(args.camera) as cam:
        meta = {"t": time.time(), "camera": args.camera, "tag": args.tag, "K": np.asarray(cam.K).tolist(),
                "note": args.note, "argv": sys.argv[1:]}
        with open(out / "notes.jsonl", "a") as f:
            f.write(json.dumps(meta) + "\n")
        print(f"Recording '{args.tag}' into {out} (existing {args.tag} frames: {n}). "
              + ("" if args.no_window else "SPACE save, A auto on/off, Q quit."))
        while True:
            img = cam.read()
            depth = cam.read_depth()
            now = time.time()
            save = auto and now - last >= args.every
            if not args.no_window:
                valid = float(np.isfinite(depth).mean()) if depth is not None else 0.0
                vis = img.copy()
                txt = (f"{args.tag}  saved {saved}  depth valid {valid:.0%}  board corners {len(detect_board(img))}"
                       f"  auto {'ON' if auto else 'off'}")
                cv2.putText(vis, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(vis, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow("record_zed (SPACE save, A auto, Q quit)", vis)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("a"):
                    if args.every > 0:
                        auto = not auto
                    else:
                        print("auto-save needs --every SECONDS")
                save |= k == ord(" ")
            if save:
                n += 1
                name = out / f"{args.tag}_{n:04d}"
                save_frame(name.with_suffix(".npz"), img, depth, cam.K, getattr(cam, "stamp", now))
                cv2.imwrite(str(name.with_suffix(".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                saved, last = saved + 1, now
                print(f"  {name.name}.npz")
                if args.count and saved >= args.count:
                    break
            elif args.no_window:
                time.sleep(0.01)
    print(f"Saved {saved} frames to {out}")


if __name__ == "__main__":
    main()
