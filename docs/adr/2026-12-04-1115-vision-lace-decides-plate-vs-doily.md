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

## Log
- 2026-12-04 11:30: Live check on `zed:wolf.local` + 28 recorded frames (`data/zed_20261204/`):
  - **Flat-object occluder & step fix (`vision/locate.py`)**: a 65 px (`1.7%`) overlap between the coffee cup rim (`h=94 mm`) and a napkin mask stretched the napkin hull to `341×111 mm` and shifted its center by `62 mm`, while the hard `h > 8 mm` step squashed plates. Now flat objects (`h_top < 0.03`) drop tall occluder pixels (`h >= 0.03`) and project `0 < h < 0.03` smoothly with `P[..., :2]` (napkins `204..225 mm`, zero blowups; plates `185×181 mm` median).
  - **Cup hull spike fix (`vision/locate.py`)**: 2–5 flying depth pixels at `h = 10–15 mm` behind the cup spiked length to `99–134 mm` on 4/28 frames. Tall objects (`h_top >= 0.03`) now build the hull from `h > max(min_height, 0.5*h_top)` with MAD radial outlier trimming (all 28/28 cups `70..76 mm`, zero spikes). Updated stale `PROTOTYPES["coffee_cup"]["height"]` `0.11 -> 0.094` (matches `CUP_HEIGHT_M`).
  - **Signed Lab `b*` tie-break (`vision/segments.py`)**: a fluted kraft plate hit `lace=1.18` inside `LACE_BAND` (`0.6..1.6`), while signed `b*` cleanly separated all 131 plate/doily masks across 34 frames (plates `+2..+23`, doilies `-20..-4`). `classify_flat_round` now settles `LACE_BAND` and small (`score=None`) masks by `mask_b_star > 0` instead of unsigned chroma / model label.
  - **Flat-object +3.5..5% scale note**: RGB edge profiles are within `±0.5 px` of the physical edge and raw ZED depth measures all 5 flat objects within ~1% of true size (`T_base_cam` sits `553 mm` vs raw ZED `535 mm` above the table); left `table.json` untouched so live arm grasps aren't disturbed.
- 2026-12-04 12:04: Fixed fluted kraft-plate `onderleggertje` false positive (`lace=11.9`, `c=20` in screenshot `11:50:52`): close side-lit plate flutes escaped `LACE_BAND` (`> 1.6`). Added a lighting-invariant rim-asymmetry gate (`asym = (p50 - p10) / max(p90 - p50, 1.0) < 1.1 -> 0.0` on high-pass `g[ann] - g_blur[ann]`) in `vision/segments.py::lace_score` (fluted plates `0.32..0.87`, real doilies `1.22..2.68`, 0/120 errors across all recorded clips, screenshot plate `11.9 -> 0.0`), and wired `b_star` into `vision/detect.py`, `vision/locate.py`, and `vision/tracker.py` (`majority_label` now honours `LACE_BAND` + `median(b_stars)` instead of falling back to `labels[-1]`).
