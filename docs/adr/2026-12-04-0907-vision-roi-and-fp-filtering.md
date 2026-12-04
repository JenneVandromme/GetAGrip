# Object-detection ROI filter and robot/clutter false-positive rejection

Status: Accepted (verified with pytest + recorded ZED clips + uploaded venue frame)
Area: vision
Branch: feat/calibrate-click

## Context
- Live ZED YOLOE segmentation (`scripts/zed_live.py`, `vision/learned.py`, `vision/locate.py`) produced frequent false-positive `coffee_cup` detections on the Fairino FR3 base pedestal (`conf=0.58–0.85`), wrist/elbow orange rings (`conf=0.29–0.65`), left-side filament spools, and right-side desk clutter.
- `Locator.measure()` (`vision/locate.py`) silently discarded pixels above `max_height` (`0.30` m) rather than rejecting tall objects, lacked per-label physical `SIZE_RANGE` bounds and robot-base keepout (`min_base_radius`), and allowed `depth_ok == False` blobs to skip height validation.
- An image-space ROI was needed to restrict object detection to the table work zone without restricting MediaPipe hand/gesture tracking across the full frame.

## Decision
- **Image-space ROI (`vision/roi.py`, `vision/calib/roi.json`)**:
  - Added `ImageROI` (default in `vision/calib/roi.json`: `rect=[0.32, 0.34, 0.74, 0.96]` with `exclude_rects=[[0.0, 0.0, 0.36, 0.65]]`, matched to the `second calibration` `table.json` pose) with `crop()`, `filter_segments()`, `draw()`, and `select_roi_interactive()` (`r` key in `scripts/zed_live.py` and `vision/node.py`, `--roi` / `--no-roi` CLI flags).
  - Applied ROI only to object detection (`YoloeSegmenter.segment()`, `Locator`, `ObjectLocator`, `scripts/zed_live.py`, `scripts/locate_objects.py`); `PerceptionNode` and `gesture_live.py` continue running `HandDetector` on the full uncropped camera image.
- **False-positive filtering (`vision/locate.py`, `vision/learned.py`, `vision/api.py`)**:
  - Raised default YOLOE / `ObjectLocator` confidence threshold from `0.25` to `0.35`.
  - Tightened `HEIGHT_RANGE["coffee_cup"]` to `(0.045, 0.18)` m and added `SIZE_RANGE` + `APPARENT_SIZE_RANGE` (`filter_segments_by_depth()` for uncalibrated `zed_live.py`).
  - Updated `Locator` (`max_height=0.20`, `min_base_radius=0.15`, `min_depth_coverage=0.15`) to reject tall robot links/people (`>25%` pixels `>= max_height`), under-table clutter, robot-base blobs inside `r < 0.15` m, and blobs failing physical `SIZE_RANGE`/`HEIGHT_RANGE` for every known class (while allowing stacked `"lid"` detections up to `0.16` m above the table).

## Consequences
- Eliminates robot-base, wrist, left-clutter, and background false positives on the venue ZED view while keeping full-frame hand/gesture detection intact.
- Interactive ROI adjustment (`r` key) updates `vision/calib/roi.json` live if the camera is repositioned.
