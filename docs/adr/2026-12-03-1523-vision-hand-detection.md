# Live hand detection on the ZED without CUDA (MediaPipe Hand Landmarker)

Status: Accepted
Area: vision
Branch: F_HandDetection   Owner: hand-detection session (Jenne)

## Context
- Wanted: see the user's hands live in the stereo camera on a MacBook. The ZED SDK (depth) needs an
  NVIDIA GPU, so `zed` / `LocalZedCamera` doesn't work on macOS.
- The ZED 2i also enumerates as a plain UVC webcam: one side-by-side frame (2560x720 for HD720, left |
  right, not rectified). On this MacBook it is OpenCV index 0 and delivers 30 fps when asked.
- The EatingDetection repo already uses MediaPipe Hand Landmarker (`hand_landmarker.task`, float16,
  21 landmarks/hand, CPU). Same file here (sha256 fbc2a300... matches).

## Decision
- `vision/camera.py`: `ZedUvcCamera` / `open_camera("zed-uvc[:index]")`, auto-finds the side-by-side
  camera, `read()` = left image, `read_pair()` = both.
- `vision/hands.py`: `HandDetector` (VIDEO mode, tracks between frames), `Hand` (pixels, relative z,
  handedness corrected for a non-mirrored image, world landmarks), `draw_hands`. Model cached in
  `vision/.cache/models/` by `fetch_assets.py` (no runtime download).
- `scripts/hand_live.py` + `make hands`: live window, fps, `m` mirror, `b` boxes, `--stereo`.
- New optional extra `hands = ["mediapipe>=1.2.3"]` (resolves with opencv-contrib 4.14, numpy 2.5).
- Dropped: YOLO hand models (would need training/weights; MediaPipe gives landmarks out of the box).

## Consequences / open questions
- Measured: 30 fps on the ZED (capture + detection) on the MacBook CPU.
- No metric depth yet. Possible without CUDA: OpenCV stereo matching on the left/right pair, rectified
  with the ZED's factory calibration (per serial number from Stereolabs). Not built.
- MediaPipe's handedness assumes a selfie image; `Hand.side` is flipped for normal (non-mirrored) cameras.

## Log
- 2026-12-03 15:23: built and tested on the ZED 2i over USB (30 fps, hands detected); `uv run pytest` 85 passed.
