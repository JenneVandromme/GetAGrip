"""One drawing routine for segmentation results, shared by every viewer (zed_live, perception node, MJPEG stream, sim)."""

from __future__ import annotations

import cv2
import numpy as np

from vision.segments import FLAT_ROUND, lace_score, mask_chroma, to_lab

COLORS = {
    "coffee_cup": (255, 255, 0),
    "paper_plate": (0, 255, 0),
    "paper_napkin": (0, 165, 255),
    "onderleggertje": (255, 0, 255),
}


def draw_segments(img: np.ndarray, segs: list[tuple[str, float, np.ndarray]],
                  depth: np.ndarray | None = None) -> np.ndarray:
    """Translucent masks, contours, ``idx:label score depth`` and, for plate/onderleggertje, ``lace=<score>``
    (>= 1: onderleggertje; the value vision.segments decides on) next to the colour ``c=<chroma>`` (display only)."""
    if not segs:
        return img.copy()
    overlay = img.copy()
    for lbl, _, mask in segs:
        overlay[mask] = COLORS.get(lbl, (0, 255, 255))
    vis = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    flat = any(lbl in FLAT_ROUND for lbl, _, _ in segs)
    lab = to_lab(img) if flat else None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if flat else None
    for idx, (lbl, sc, mask) in enumerate(segs):
        col = COLORS.get(lbl, (0, 255, 255))
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, col, 2)
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        extra = ""
        if depth is not None:
            vals = depth[mask]
            vals = vals[np.isfinite(vals)]
            if len(vals) > 0:
                extra += f" {np.median(vals):.2f}m"
        if lab is not None and lbl in FLAT_ROUND:
            lace = lace_score(gray, mask)
            extra += f" c={mask_chroma(lab, mask):.0f}" + ("" if lace is None else f" lace={lace:.1f}")
        pos = (max(10, int(xs.mean()) - 70), max(25, int(ys.mean())))
        txt = f"{idx}:{lbl} {sc:.2f}{extra}"
        cv2.putText(vis, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(vis, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis


def detections_to_segments(dets, shape: tuple[int, int]) -> list[tuple[str, float, np.ndarray]]:
    """``Detection`` list (contours from Locator / sim camera) -> segments for draw_segments."""
    out = []
    for d in dets:
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [np.asarray(d.contour, np.int32).reshape(-1, 1, 2)], 1)
        out.append((d.label, float(d.score), m > 0))
    return out
