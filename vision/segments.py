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


def flat_round_label(chroma: float, threshold: float | None = None) -> str:
    return "paper_plate" if chroma >= (FLAT_ROUND_CHROMA if threshold is None else threshold) else "onderleggertje"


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


def refine_segments(bgr: np.ndarray, segs: list[tuple[str, float, np.ndarray]]) -> list[tuple[str, float, np.ndarray]]:
    """clean_mask every segment, then settle plate vs onderleggertje by colour."""
    if not segs:
        return segs
    lab = to_lab(bgr)
    out = []
    for lbl, sc, m in segs:
        m = clean_mask(m)
        if lbl in FLAT_ROUND and m.any():
            lbl = flat_round_label(mask_chroma(lab, m))
        out.append((lbl, sc, m))
    return out


def fit_flat_round_threshold(plates: list[float], doilies: list[float]) -> tuple[float, float] | None:
    """Labelled chromas -> (threshold, margin): midpoint of the gap between the classes and half the gap width.
    None when they overlap (colour alone can't separate them) or a class is empty."""
    if not plates or not doilies:
        return None
    lo, hi = max(doilies), min(plates)
    if hi <= lo:
        return None
    return (lo + hi) / 2, (hi - lo) / 2
