# Plate vs onderleggertje by colour, shared segment cleanup, sim through the same path

Status: Accepted (tests + sim render; real-colour threshold still to be measured on site)
Area: vision

## Context
- Depth height (12 mm cutoff) could not separate the kraft plate from the white lace onderleggertje (ZED noise ~8 mm): confusions and dropped detections.
- Raw YOLOE masks leak thin spikes/corners that inflate hull and min-area rect; live viewers (`zed_live`) bypassed `Locator`, so they never saw any relabelling; the sim bypassed vision entirely.

## Decision
- `vision/segments.py` (single source): `clean_mask` (open, biggest blob, fill holes), `mask_chroma` (median Lab chroma of the brighter half, lace holes show the table), `flat_round_label` (`FLAT_ROUND_CHROMA = 12.0`), `refine_segments`.
- `YoloeSegmenter.segment()` ends with `refine_segments`, so every consumer (zed_live, perception node, Locator, MJPEG) gets the same labels/masks. `Locator.measure` uses the same rule; `HEIGHT_RANGE` for plate/onderleggertje relaxed to 0-60 mm.
- `vision/overlay.py::draw_segments` is the one drawing routine (prints `c=<chroma>` for plate/onderleggertje); used by `zed_live`, `vision/node.py` HUD and `perception_mjpeg.py` (`--seg`).
- Sim: `SimSegmenter` / `make_segmenter(cam)` feed the simulated camera's ground-truth shapes through the same refine + overlay (`zed_live --camera sim`, MJPEG sim stream). Test asserts sim labels survive the colour rule.
- Dropped: a height-based tie-break (noise), separate relabel code in each viewer.

## Open
- 12.0 is a guess (sim: doily c=1, plate c=34). Measure real plate/doily `c=` under venue light, set `FLAT_ROUND_CHROMA`; switch to L/b* if they overlap.
- Missing detections may also be YOLOE scoring the doily < 0.35 conf (try `--conf 0.2`).

## Log
- 2026-12-04: implemented; `locate.draw()` no longer crashes on sim detections (no chroma).
