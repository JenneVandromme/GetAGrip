# Hand gestures: clap, triple tap, wave

Status: Superseded by 2026-12-03-2012-vision-gesture-dialogue.md

## Decision
Gesture recognition on top of the MediaPipe hand landmarks (`vision/hands.py`), pure 2D heuristics, no
training: `vision/gestures.py` (`GestureRecognizer.update(hands, t, width)`), live demo
`scripts/gesture_live.py` (laptop webcam by default, mirrored selfie view, `--camera zed-uvc` for the ZED).
- clap: two palms go from > 2 to < 1 hand sizes apart within 0.8 s (one hand vanishing while close counts as touching).
- triple tap: 3 down/up strokes of the index tip (>= 0.2 hand size) with < 0.8 s between them.
- wave: palm moves >= 30 % of the image width within 0.9 s, mostly horizontal; reports direction.
Distances are normalised by hand size (wrist -> middle knuckle), so camera distance doesn't matter.
No tap/wave while two hands are visible (+0.5 s) to avoid clap motion triggering them.

## Alternatives dropped
Trained gesture classifier (MediaPipe Gesture Recognizer): static poses only, no clap/tap/wave motion.

## Open
Thresholds (top of `vision/gestures.py`) tuned on synthetic tracks only; tune on the real camera.
Not yet wired to the arm/gripper.

## Log
