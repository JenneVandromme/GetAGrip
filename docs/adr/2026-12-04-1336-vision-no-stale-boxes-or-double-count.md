# Fix stale ghost boxes after object moves and duplicate same-label detections

Status: Accepted (unit + tracker + live/sim tests)
Area: vision
Branch: fix/vision-double-count-boxes   Owner: fix-vision-boxes worktree

## Context
- Live segmentation (`scripts/zed_live.py`, `vision/node.py`, `scripts/perception_mjpeg.py` via `vision/live.py::LiveDetector`) showed an object's old contour/label remaining at its original empty-table location after the object moved (`3:coffee_cup` next to `4:coffee_cup` -> `5 objs` instead of 4 in screenshot `2026-12-04T13:28:03`).
- Root causes:
  1. `TemporalObjectTracker.confirmed_tracks()` emitted every track with `hits >= min_hits` even when `misses > 0`. With `LiveDetector(..., max_misses=3)`, moving an object > `match_radius_m` (6 cm) kept the old track visible with its stale mask for 3 update cycles, and once the new location reached `min_hits=2`, both old and new tracks were counted simultaneously.
  2. Duplicate detections of the same object (e.g. overlapping partial/full YOLOE masks with box IoU < 0.7, or two same-label hits within `match_radius_m` in one frame) could spawn parallel tracks in `TemporalObjectTracker` and `_stabilize_frames`.

## Decision
- Added `emit_missed: bool = True` to `TemporalObjectTracker` (`vision/tracker.py`) and defaulted `LiveDetector` (`vision/live.py`) to `emit_missed=False`. Track history is still kept warm for `max_misses` frames so stationary objects recover immediately from a brief miss, while moved/removed objects disappear immediately (`misses > 0`) instead of leaving ghost boxes or double-counting. Batch scans (`Locator.locate_multiframe`) keep `emit_missed=True`.
- Added same-label duplicate suppression:
  - `vision/segments.py::deduplicate_segments()` (called at the end of `refine_segments`) drops lower-scoring same-label masks with intersection / min-area `>= 0.55`, while preserving different-label stacked objects (`paper_plate` on `onderleggertje`, `lid` on `coffee_cup`).
  - `TemporalObjectTracker.update()` and `vision/api.py::_stabilize_frames()` skip spawning a new track/cluster when an unmatched detection has the same label and is within `match_radius_m` of an already-matched track/cluster in the same frame.
- Alternative dropped: setting `max_misses=0` in `LiveDetector` (would discard track ID and label-voting history on every 1-frame occlusion/miss).

## Consequences / open questions
- Live overlays never draw stale masks on frames where an object was not detected.
- Same-label objects closer than `match_radius_m` (6 cm) or overlapping >= 55% in 2D image space are treated as one object (physically safe for cups/plates/doilies/napkins; stacked objects have distinct labels).

## Log
- 2026-12-04 13:36: implemented tracker `emit_missed=False` for `LiveDetector`, same-label mask/track/cluster deduplication, and regression tests in `tests/test_vision_tracker.py`.
