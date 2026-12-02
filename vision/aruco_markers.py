"""ArUco markers: printable sheet + textures for the simulation.

Dictionary: DICT_4X4_50 (big cells, robust at low resolution).

Sheet frame (used by vision/calibration.py): millimetres, origin = sheet centre,
+X = right on the page, +Y = up the page. Markers are printed upright (marker top = page top).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ARUCO_DICT = cv2.aruco.DICT_4X4_50
QUIET_ZONE = 0.25  # white border around each marker, as a fraction of the marker side
CACHE = Path(__file__).resolve().parent / ".cache"

# Default A4 layout: 4 markers near the corners of the printable area (sheet frame, mm).
DEFAULT_MARKER_MM = 50.0
DEFAULT_LAYOUT_MM = {0: (-60.0, 95.0), 1: (60.0, 95.0), 2: (60.0, -95.0), 3: (-60.0, -95.0)}


def dictionary():
    return cv2.aruco.getPredefinedDictionary(ARUCO_DICT)


def marker_image(marker_id: int, side_px: int = 400, quiet_zone: float = QUIET_ZONE) -> np.ndarray:
    """Grayscale marker with a white quiet zone (needed for detection)."""
    img = cv2.aruco.generateImageMarker(dictionary(), marker_id, side_px)
    pad = int(round(side_px * quiet_zone))
    return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def marker_texture_png(marker_id: int) -> Path:
    """PNG for the simulator (cached)."""
    CACHE.mkdir(exist_ok=True)
    p = CACHE / f"aruco_{marker_id}.png"
    if not p.exists():
        cv2.imwrite(str(p), cv2.cvtColor(marker_image(marker_id, 240), cv2.COLOR_GRAY2BGR))
    return p


def make_marker_sheet(out_pdf: str | Path, layout_mm: dict | None = None, marker_mm: float = DEFAULT_MARKER_MM) -> Path:
    """A4 PDF at exact physical scale + layout JSON. PRINT AT 100 % / 'actual size'."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layout_mm = layout_mm or DEFAULT_LAYOUT_MM
    W, H = 210.0, 297.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-W / 2, W / 2)
    ax.set_ylim(-H / 2, H / 2)
    ax.set_aspect("equal")
    ax.axis("off")
    for mid, (cx, cy) in layout_mm.items():
        img = cv2.aruco.generateImageMarker(dictionary(), int(mid), 400)
        s = marker_mm / 2
        ax.imshow(img, cmap="gray", extent=(cx - s, cx + s, cy - s, cy + s), interpolation="nearest", vmin=0, vmax=255)
        ax.text(cx, cy - s - 6, f"id {mid}  ({cx:+.0f}, {cy:+.0f}) mm", ha="center", fontsize=7)
    ax.plot([0], [0], "k+", markersize=12)
    ax.text(2, 2, "sheet origin", fontsize=6)
    ax.annotate("", xy=(0, 40), xytext=(0, 0), arrowprops=dict(arrowstyle="->"))
    ax.text(2, 40, "+Y (page up)", fontsize=6)
    ax.annotate("", xy=(40, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->"))
    ax.text(40, 2, "+X", fontsize=6)
    # Scale check bar: must measure exactly 100 mm on paper.
    ax.plot([-50, 50], [-40, -40], "k-", lw=2)
    ax.text(0, -37, "this bar must measure 100 mm - otherwise print at 100% / actual size", ha="center", fontsize=6)
    ax.text(0, 140, f"ArUco DICT_4X4_50, marker side {marker_mm:.0f} mm", ha="center", fontsize=8)
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_pdf.with_suffix(".png"), dpi=150)
    plt.close(fig)
    layout = {"marker_size_m": marker_mm / 1000, "frame": "sheet", "markers": {str(k): [v[0] / 1000, v[1] / 1000] for k, v in layout_mm.items()}}
    out_pdf.with_suffix(".json").write_text(json.dumps(layout, indent=2))
    return out_pdf
