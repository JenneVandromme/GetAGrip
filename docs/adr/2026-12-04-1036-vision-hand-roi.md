# Hand ROI: hands only count in / straight above the object ROI

Status: Accepted (2026-12-04)

## Decision
On the ZED, hand detection uses the object ROI (`vision/calib/roi.json`) to derive a hand area: the object
ROI's columns, from the top of the image down to the ROI's bottom edge (`vision.roi.hand_roi_box`). Exclusion
boxes of the object ROI are ignored for hands. `HandDetector(roi=...)` crops the frame to that box before
MediaPipe (so people outside it can't take the hand slots) and drops hands whose palm centre is outside it.
Wired in `vision/node.py` (perception node, drawn as green "HAND ROI" in the HUD), `tasks/perception_client.py`
(`VisionGestureSource`), `scripts/handshake.py`, `scripts/gesture_live.py`: only for `--camera zed*`;
webcams and sim keep the full image. No extra file to calibrate: re-selecting the object ROI moves both.

## Alternatives dropped
- Separate hand ROI file: one more thing to calibrate; the requirement is "object ROI + above it".
- Filter only (no crop): an out-of-ROI person could still use one of the 2 MediaPipe hand slots.

## Open
Not yet tested with real hands on the ZED. "Above" = smaller image y, valid as long as the camera looks at the
table from the front/side (not from straight above).
