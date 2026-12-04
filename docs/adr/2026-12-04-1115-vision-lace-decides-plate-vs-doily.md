# Plate vs onderleggertje: the lace decides, not the colour

Status: Accepted (verified on 28 recorded ZED frames + live camera; unit tests not re-run to completion)
Area: vision
Supersedes (partly): 2026-12-04-1040-vision-one-detection-path-live-and-sim.md (colour threshold / `calibrate_colour.py`)

## Context
- Under the venue light (sun stripes, auto exposure) Lab chroma is useless: doilies read bluish (b* -6..-15, c=9-18), a
  kraft plate in a sun patch reads white (c=3, L=254), and auto exposure moves both. Same scene gave plate / napkin /
  onderleggertje for one object from frame to frame (baseline: 67/140 labels correct on the recorded frames).
- `Locator.measure` kept only pixels with measured height > 8 mm (= ZED noise) for flat objects, so a plate randomly lost half
  its footprint (18x9 cm), failed the plate size bounds and was relabelled napkin.

## Decision
- `vision/segments.py::lace_score`: the doily's embroidered eyelet ring. Black-hat (kernel 0.09 R) on the unblurred gray image in the
  rim annulus (3 px .. 0.42 R from the contour), count compact dark blobs; `score = min(blobs/1000px / 5, covered% / 1.8)`.
  Threshold 1.0, ambiguous band 0.6-1.6 -> trust the model's own label. Detection threshold is noise-adaptive (>= 4 sigma of
  the plain doily centre). `min()` so one dark pen/shadow on a plate cannot fake lace. Masks with inscribed radius < 14 px: colour fallback.
- One decision function `classify_flat_round` used by `refine_segments` (segmenter), `Locator.measure`, and the tracker votes on the
  median `Detection.lace` over the window (chroma only when no lace was measured, i.e. the sim). Overlay prints `lace=`.
- Flat objects (< 3 cm) use ALL mask pixels for the footprint; only tall objects (cup) are trimmed to measured-raised pixels.
- Dropped: chroma threshold for real images (kept for the sim and as display), pre-blurring (kills the eyelets).

## Findings
- 109 labelled masks (near/far/occluded/sun): plates lace <= 0.5, doilies >= 2.0, incl. the tiny far doily (R ~ 25 px).
- Recorded frames after the change: every plate/doily label correct, 0 extra detections, footprints stable (plate 18.6x18.5 +-0.1 cm,
  before 18.3x15.2 +-4.7). Live camera: 2 doilies / 2 plates / napkin / cup stable over 10 frames (doily lace 1.8-4.0, plates 0-0.6).
- Synthetic stress (gain 0.6-1.8, warm/cool WB, gamma 0.7-1.5, noise): fine except a doily whose highlights are blown out (lace washes
  out): then the model label decides. Keep the exposure from saturating the white objects.
- Remaining misses are YOLOE recall (napkin conf 0.15-0.28, a far plate that turns white in a sun patch), not label confusion; conf 0.25 did not help.

## Open
- `tests/test_locate.py` renders eyelets on the synthetic doily now; the suite was not run to completion after that change.
- Recordings: `data/zed_20261204/now_{a,b}_*.npz` (gitignored). Re-check the margins at midday: `lace=` in the HUD, plates should stay < 0.6.
