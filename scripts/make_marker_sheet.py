"""Generate the printable ArUco calibration sheet (A4 PDF at exact scale + PNG preview + layout JSON).

    uv run python scripts/make_marker_sheet.py                 # -> vision/markers_A4.pdf
    uv run python scripts/make_marker_sheet.py --marker-mm 40

PRINT AT 100 % ("actual size", no "fit to page") and check that the bar measures 100 mm.
"""

import _common  # noqa: F401

import argparse

from vision.aruco_markers import DEFAULT_MARKER_MM, make_marker_sheet

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="vision/markers_A4.pdf")
    ap.add_argument("--marker-mm", type=float, default=DEFAULT_MARKER_MM)
    args = ap.parse_args()
    p = make_marker_sheet(args.out, marker_mm=args.marker_mm)
    print(f"Wrote {p} (+ .png preview, + .json layout). Print at 100 % and verify the 100 mm bar.")
