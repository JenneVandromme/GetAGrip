"""Segment post-processing shared by every consumer of segmentation masks (live viewers, perception node, Locator,
simulator): spike removal and the plate vs onderleggertje colour rule. Pure numpy/OpenCV (no torch).

A segment is ``(label, score, mask)`` with a full-resolution bool mask.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

# Plate (kraft, coloured) vs onderleggertje (white lace): decided by Lab chroma of the mask, NOT by height (ZED depth
# noise ~8 mm is as thick as the difference). >= threshold -> plate. Measure it on site (scripts/calibrate_colour.py
# writes vision/calib/colour.json); the viewers print c=<chroma> per object. Seen live: doilies 5-9, plates 11-16.
FLAT_ROUND = ("paper_plate", "onderleggertje")
COLOUR_FILE = Path(__file__).resolve().parent / "calib" / "colour.json"
DEFAULT_FLAT_ROUND_CHROMA = 10.0


def load_flat_round_chroma(path: Path = COLOUR_FILE) -> float:
    try:
        return float(json.loads(Path(path).read_text())["flat_round_chroma"])
    except (OSError, ValueError, KeyError, TypeError):
        return DEFAULT_FLAT_ROUND_CHROMA


FLAT_ROUND_CHROMA = load_flat_round_chroma()


def to_lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)


def mask_chroma(lab: np.ndarray, mask: np.ndarray) -> float:
    """Median Lab chroma of the brighter half of the mask: a lace doily's holes show the table, so only its
    bright threads count (a solid kraft plate is unaffected)."""
    px = lab[mask]
    if len(px) == 0:
        return 0.0
    px = px[px[:, 0] >= np.median(px[:, 0])]
    return float(np.median(np.linalg.norm(px[:, 1:] - 128, axis=1)))


def mask_b_star(lab: np.ndarray, mask: np.ndarray) -> float:
    """Median signed Lab b* (yellowness: >0 warm kraft plate, <=0 cool/neutral white doily) of the brighter half
    of the mask. Cleanly separates plates (+2..+23) from doilies (-20..-4) even under cool light or sun stripes."""
    px = lab[mask]
    if len(px) == 0:
        return 0.0
    px = px[px[:, 0] >= np.median(px[:, 0])]
    return float(np.median(px[:, 2] - 128.0))


FLAT_ROUND_B_STAR = 0.0


def flat_round_b_label(b_star: float, threshold: float = FLAT_ROUND_B_STAR) -> str:
    return "paper_plate" if b_star > threshold else "onderleggertje"


def flat_round_label(chroma: float, threshold: float | None = None) -> str:
    return "paper_plate" if chroma >= (FLAT_ROUND_CHROMA if threshold is None else threshold) else "onderleggertje"


# --- lace (the onderleggertje's embroidered eyelet ring) --------------------------------------------------------------
# Colour proved useless under venue light (doilies read blue, c=9-18, kraft plates in sun read white, c=3-17, and auto
# exposure moves both). The lace is lighting-independent: a ring of small dark eyelets in the outer ~40 % of the radius.
# lace_score = min(blobs/5, area%/1.8) of compact dark spots (black-hat) in that annulus. Measured on 109 labelled masks
# (near/far/occluded/sun): plates <= 0.5, doilies >= 2.0 (even the tiny far one). min() = "dense AND covering": a single
# dark pen or shadow on a plate has area but no density, so it can't fake lace.
LACE_THRESHOLD = 1.0
LACE_BAND = (0.6, 1.6)  # ambiguous: trust the segmentation model's own label
MIN_LACE_RADIUS = 14.0  # px (inscribed radius): smaller masks have no resolvable lace


def lace_score(gray: np.ndarray, mask: np.ndarray) -> float | None:
    """Eyelet-ring score of a (cleaned) mask: ~0 for smooth or fluted plates, >= 2 for lace doilies, None if too small."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 300:
        return None
    pad = 12
    y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad + 1, max(xs.min() - pad, 0), xs.max() + pad + 1
    m = mask[y0:y1, x0:x1]
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    R = float(dt.max())
    if R < MIN_LACE_RADIUS:
        return None
    ann = m & (dt > 3) & (dt < 0.42 * R)  # rim annulus, minus the contour's own dark edge
    n_ann = int(ann.sum())
    if n_ann < 100:
        return None
    g = gray[y0:y1, x0:x1].astype(np.float32)
    # Fluted plate rims & upturned dish lips produce bright ridges/highlights at least as strong as their dark valleys
    # (p90 - p50 >= p50 - p10, asym <= 0.87), whereas flat lace doilies have dark holes punched into a flat bright
    # sheet (p50 - p10 > p90 - p50, asym >= 1.22). Dimensionless ratio -> invariant to exposure, gain, and WB.
    g_sm = cv2.GaussianBlur(g, (0, 0), max(2.0, 0.08 * R))
    hp_ann = g[ann] - g_sm[ann]
    p10, p50, p90 = np.percentile(hp_ann, [10.0, 50.0, 90.0])
    asym = float(p50 - p10) / max(float(p90 - p50), 1.0)
    if asym < 1.1:
        return 0.0
    ctr = m & (dt > 0.55 * R)  # the doily's plain centre: pure sensor noise -> don't count noise specks as eyelets
    hp = g - cv2.GaussianBlur(g, (0, 0), 2.0)
    sigma = 1.4826 * float(np.median(np.abs(hp[ctr] - np.median(hp[ctr])))) if ctr.sum() > 50 else 0.0
    k = max(3, int(round(0.09 * R))) | 1
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    spots = ((bh > max(0.10 * max(float(g[ann].mean()), 1.0), 4.0 * sigma)) & ann).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(spots, connectivity=8)
    if n <= 1:
        return 0.0
    area, w, h = st[1:, cv2.CC_STAT_AREA], st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]
    ok = (area >= 2) & (area <= max(6.0, (0.25 * R) ** 2)) & (np.maximum(w, h) < 3.5 * np.minimum(w, h))
    blobs = ok.sum() / n_ann * 1000.0
    cover = area[ok].sum() / n_ann * 100.0
    return float(min(blobs / 5.0, cover / 1.8))


def lace_label(score: float | None, model_label: str | None = None) -> str | None:
    """plate / onderleggertje from a lace score; the model's own label settles the ambiguous band. None = undecided."""
    if score is None:
        return model_label if model_label in FLAT_ROUND else None
    if LACE_BAND[0] <= score <= LACE_BAND[1] and model_label in FLAT_ROUND:
        return model_label
    return "onderleggertje" if score >= LACE_THRESHOLD else "paper_plate"


def classify_flat_round(gray: np.ndarray, lab: np.ndarray, mask: np.ndarray,
                        model_label: str | None = None) -> tuple[str, float | None]:
    """The one plate-vs-onderleggertje decision: clear lace first, signed Lab b* in the ambiguous band or tiny masks."""
    score = lace_score(gray, mask)
    if score is not None and score > LACE_BAND[1]:
        return "onderleggertje", score
    if score is not None and score < LACE_BAND[0]:
        return "paper_plate", score
    return flat_round_b_label(mask_b_star(lab, mask)), score


def clean_mask(m: np.ndarray) -> np.ndarray:
    """Drop thin spikes/corner leaks of a raw mask: open (kernel ~6 % of the object size), keep the biggest blob,
    fill holes (lace doilies are speckled). Spikes inflate the hull / min-area rect downstream."""
    m8 = m.astype(np.uint8)
    n = int(m8.sum())
    if n < 50:
        return m
    k = max(3, int(0.06 * np.sqrt(n))) | 1
    opened = cv2.morphologyEx(m8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return m
    out = np.zeros_like(m8)
    cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 1, -1)
    return out > 0


def deduplicate_segments(
    segs: list[tuple[str, float, np.ndarray]],
    min_overlap: float = 0.55,
) -> list[tuple[str, float, np.ndarray]]:
    """Drop lower-scoring same-label masks that largely overlap an already-kept mask (e.g. partial + full YOLOE hit).
    Different labels (e.g. paper_plate on onderleggertje, lid on coffee_cup) are always preserved."""
    if len(segs) <= 1:
        return segs
    ranked = sorted(segs, key=lambda s: (-float(s[1]), -int(np.count_nonzero(s[2]))))
    kept: list[tuple[str, float, np.ndarray, int]] = []
    for lbl, sc, mask in ranked:
        area = int(np.count_nonzero(mask))
        if area == 0:
            continue
        is_dup = False
        for k_lbl, _, k_mask, k_area in kept:
            if k_lbl != lbl:
                continue
            inter = int(np.count_nonzero(k_mask & mask))
            if inter / min(k_area, area) >= min_overlap:
                is_dup = True
                break
        if not is_dup:
            kept.append((lbl, sc, mask, area))
    return [(lbl, sc, m) for lbl, sc, m, _ in kept]


def refine_segments(bgr: np.ndarray, segs: list[tuple[str, float, np.ndarray]]) -> list[tuple[str, float, np.ndarray]]:
    """clean_mask every segment, settle plate vs onderleggertje by their lace, and drop same-label duplicates."""
    if not segs:
        return segs
    lab = to_lab(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    out = []
    for lbl, sc, m in segs:
        m = clean_mask(m)
        if lbl in FLAT_ROUND and m.any():
            lbl = classify_flat_round(gray, lab, m, lbl)[0]
        out.append((lbl, sc, m))
    return deduplicate_segments(out)


def fit_flat_round_threshold(plates: list[float], doilies: list[float]) -> tuple[float, float] | None:
    """Labelled chromas -> (threshold, margin): midpoint of the gap between the classes and half the gap width.
    None when they overlap (colour alone can't separate them) or a class is empty."""
    if not plates or not doilies:
        return None
    lo, hi = max(doilies), min(plates)
    if hi <= lo:
        return None
    return (lo + hi) / 2, (hi - lo) / 2
