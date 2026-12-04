# ADR: Vision Cup-Lid Prototype, Multi-Frame Temporal Tracker, and Stack Detector

- **Date**: 2026-12-04 01:20
- **Area**: vision
- **Branch**: `feat/vision-lid-and-temporal-tracker`

## Context
1. `vision/locate.py` only defined prototypes and height ranges for 4 objects (`coffee_cup`, `paper_plate`, `paper_napkin`, `onderleggertje`) — missing the coffee-cup `"lid"` needed for the full Lid-on-Cup bonus task.
2. Modifying default `PROMPTS` in `vision/learned.py` would change the MD5 hash of the cached offline YOLOE text embeddings (`yoloe-26s-seg-pe-*.pt`) and fail on the offline venue router.
3. Single-frame ZED RGB-D scans suffer from transient phantom blobs, single-frame XY/depth spikes, YOLOE doily/plate label flicker, and 180-degree `closing_yaw` wrap-around.

## Decision
1. Add `"lid"` (Ø75 mm, h=12 mm, height range 6–30 mm) to `PROTOTYPES` and `HEIGHT_RANGE` in `vision/locate.py` (100% offline geometry + RGB-D classification), and expose `PROMPTS_WITH_LID` in `vision/learned.py` as an opt-in constant while keeping default `PROMPTS` byte-for-byte unchanged.
2. Add `vision/tracker.py`:
   - `TemporalObjectTracker`: nearest-neighbor multi-frame tracking with sliding-window median XY/height filtering, doubled-angle circular mean for π-periodic `closing_yaw`, majority-vote label stabilization, and `min_hits` phantom rejection.
   - `detect_stack_relations()`: reports `paper_plate` on `onderleggertje` and `lid` on `coffee_cup` by XY proximity.
3. Add `Locator.locate_multiframe()` convenience method in `vision/locate.py`.

## Consequences
- Existing offline YOLOE caches and 4-object `test_locate.py` tests remain 100% intact.
- Multi-frame scans drop 1-frame phantom blobs and eliminate 180-degree yaw wrap bugs with zero new dependencies.
