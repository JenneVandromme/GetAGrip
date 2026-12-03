# 3D localisation of the test objects with the ZED

Status: Partly superseded by 2026-12-03-1259-vision-yoloe-segmentation.md (segmentation step; the 3D measurement stays)
Area: vision
Branch: vision/localize   Owner: vision session

## Context
Objects (photo 2026-12-03): kraft-brown paper plate (Ø ~23 cm, fluted rim ~2 cm high), cream paper
napkin (folded rectangle ~20x33 cm), white coffee cup with lid (Ø ~9 cm, ~11 cm tall), white lace
paper doily = onderleggertje (Ø ~25-28 cm, ~flat). Table: light wood. All paper/white, so the existing
saturation-based `ColorDetector` cannot see them. ZED gives RGB + depth + K via `zed_node/` on the Jetson.

## Decision
- Fixed camera above the table. Camera pose `T_base_cam` from solvePnP on the ArUco sheet with the ZED
  intrinsics (`calibrate_camera.py --camera zed:<host>`, stored in `vision/calib/table.json`). Also
  prints ZED depth vs PnP depth at the markers as a sanity check.
- Segmentation (`vision/locate.py`): foreground = height above table > 8 mm OR Lab colour distance
  > 18 to an empty-table background (`locate_objects.py --background`). Flat objects (napkin, doily)
  are below depth noise, so they rely on the background diff.
- Per blob: robot-frame footprint hull, centre (cup: from the rim points), length/width, closing yaw,
  95th-percentile height, chroma. Label = nearest prototype on (log area, aspect, circularity,
  height, chroma). Defaults guessed from the photo; `--enroll <label>` replaces them with measured values
  (`vision/calib/objects.json`).
- Output for the arm: `logs/objects.json` (label, score, x, y, z_top, height, length, width,
  closing_yaw, footprint), robot base frame, metres/radians.
- Dropped: colour thresholds (white objects), depth-only (flat objects invisible), homography-only
  (no true 3D for the cup), learned/open-vocab detector (more setup, weights offline; next step if
  objects touch).

## Consequences / open questions
- Touching objects merge into one blob (doily next to plate in the photo). Keep them apart or add a
  learned segmenter (Jetson GPU).
- Flat objects read 6-9 mm tall from depth noise; real ZED noise is larger: tune `--min-height`.
- 50 mm markers on one A4: at 640x360 only one marker was found and PnP flipped. At HD720 the pose
  error is ~7 mm. Bigger/spread markers or `--touch` calibration for better accuracy.
- Re-capture the background whenever light or the table changes.
- Untested on the real ZED: the node was not serving yet (see the infra ADR).

## Log
- 2026-12-03 11:44: implemented; synthetic HD720 test (`tests/test_locate.py`): all four labelled
  correctly, xy error 3-7 mm, cup height 115 vs 110 mm; 0.1 s/frame on laptop CPU; full suite 47 passed.
- 2026-12-03 14:05: calibration target: the A4 sheet is replaced by the ChArUco board, see
  `2026-12-03-1405-vision-charuco-board-and-recording.md`.
