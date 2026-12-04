"""Measure the plate vs onderleggertje colour threshold on the real table (no arm, no table calibration needed).

Put paper plates AND onderleggertjes in view (all the positions you care about, incl. far corners), then:
    uv run python scripts/calibrate_colour.py --camera zed:wolf.local --plates 0,2 --save

It numbers the objects (printed + logs/colour_calib.png), you say which are plates (--plates, or type them when
asked); the rest are onderleggertjes. Chroma is the median over --frames frames. The threshold is the middle of the
gap between the classes; it refuses to save when they overlap (then colour alone is not enough).
"""

import _common  # noqa: F401

import argparse
import json

import cv2

import numpy as np

from vision.camera import open_camera
from vision.learned import YoloeSegmenter
from vision.roi import load_optional_roi
from vision.segments import COLOUR_FILE, FLAT_ROUND, FLAT_ROUND_CHROMA, fit_flat_round_threshold, mask_chroma, to_lab


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--plates", default=None, help="comma-separated object numbers that are plates (default: ask)")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    seg = YoloeSegmenter(conf=args.conf, roi=load_optional_roi())
    objs: list[dict] = []  # {"c": (cx, cy), "chroma": [...]}
    with open_camera(args.camera) as cam:
        for _ in range(args.frames):
            img = cam.read()
            lab = to_lab(img)
            for lbl, _sc, m in seg.segment(img):
                if lbl not in FLAT_ROUND:
                    continue
                ys, xs = np.nonzero(m)
                c = (float(xs.mean()), float(ys.mean()))
                o = next((o for o in objs if np.hypot(o["c"][0] - c[0], o["c"][1] - c[1]) < 40), None)
                if o is None:
                    o = {"c": c, "chroma": []}
                    objs.append(o)
                o["chroma"].append(mask_chroma(lab, m))
    objs = [o for o in objs if len(o["chroma"]) >= max(2, args.frames // 3)]  # seen in several frames
    objs.sort(key=lambda o: o["c"])
    vis = img.copy()
    for i, o in enumerate(objs):
        o["med"] = float(np.median(o["chroma"]))
        print(f"  #{i} at px ({o['c'][0]:.0f},{o['c'][1]:.0f}): chroma {o['med']:.1f} "
              f"(range {min(o['chroma']):.1f}-{max(o['chroma']):.1f}, {len(o['chroma'])} frames)")
        cv2.putText(vis, f"#{i}", (int(o["c"][0]) - 20, int(o["c"][1])), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 5)
        cv2.putText(vis, f"#{i}", (int(o["c"][0]) - 20, int(o["c"][1])), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
    out = _common.REPO_ROOT / "logs" / "colour_calib.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), vis)
    print(f"numbered view: {out}; current threshold {FLAT_ROUND_CHROMA:.1f}")
    if not objs:
        return
    spec = args.plates if args.plates is not None else input("which numbers are PLATES (comma separated)? ")
    plate_ids = {int(x) for x in spec.replace(" ", "").split(",") if x}
    plates = [o["med"] for i, o in enumerate(objs) if i in plate_ids]
    doilies = [o["med"] for i, o in enumerate(objs) if i not in plate_ids]
    fit = fit_flat_round_threshold(plates, doilies)
    if fit is None:
        print(f"plates {sorted(plates)} vs onderleggertjes {sorted(doilies)}: classes overlap or one is empty; "
              "colour (chroma) alone cannot separate them here.")
        return
    thr, margin = fit
    print(f"onderleggertjes <= {max(doilies):.1f} < threshold {thr:.1f} < {min(plates):.1f} <= plates (margin +-{margin:.1f})")
    if margin < 1.5:
        print("WARNING: tiny margin, expect confusions in other lighting / positions.")
    if args.save:
        COLOUR_FILE.write_text(json.dumps({"flat_round_chroma": round(thr, 2), "margin": round(margin, 2)}, indent=2) + "\n")
        print(f"saved {COLOUR_FILE}")


if __name__ == "__main__":
    main()
