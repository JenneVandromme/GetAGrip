# One detection path for scans, live views and the simulator

Status: Accepted (tests + sim end-to-end; real-colour threshold to be measured with scripts/calibrate_colour.py)
Area: vision
Supersedes (partly): 2026-12-04-1017-vision-colour-plate-vs-doily-and-shared-segments.md (SimSegmenter dropped)
Superseded in part by: 2026-12-04-1115-vision-lace-decides-plate-vs-doily.md (the colour threshold no longer decides)

## Context
- `zed_live` ran raw YOLOE per frame, the perception node HUD showed the last Locator scan, the sim bypassed vision:
  three views of "what the robot sees" that disagreed (labels, masks, rate).
- Seen live: doilies chroma 5-9, plates 11-16 (far plate 11): the guessed cutoff 12 misclassified; unsupervised
  clustering can't resolve that without labels.
- `ImageROI.filter_segments` clipped masks at the exclusion zone: objects touching it got a wrong centre/size/colour.

## Decision
- `ObjectLocator.detect(img, depth, K)` is the single detection path (lock-protected; sim = rendered ground truth
  run through the same colour rule on the *visible* pixels). `get_objects` (scans) uses it.
- `vision/live.py::LiveDetector` = `detect` + `TemporalObjectTracker` (label vote; flat-round tracks vote by median
  chroma). Used by `zed_live` (when a table calibration exists, else raw segmenter), the perception node (background
  thread, `--live-hz`, `--no-live`) and `perception_mjpeg` (`--seg`, auto for sim). One overlay: `vision/overlay.py`.
- `ObjectLocator.set_roi` updates the Locator too (node/zed_live `r` key had only updated the outer object).
- ROI no longer clips masks, only drops objects mostly outside it.
- Colour threshold: default 10.0, overridden by `vision/calib/colour.json`, written by `scripts/calibrate_colour.py`
  from labelled objects (refuses when classes overlap). Dropped: unsupervised 2-means (ambiguous on real data).

## Open
- Measure the threshold on site (plates incl. far corners + onderleggertjes). If the margin is < 1.5, add brightness.
- Node HUD footprints from `task/objects` are hidden while live masks are drawn.
