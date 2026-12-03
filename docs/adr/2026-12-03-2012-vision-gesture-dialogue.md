# Gesture dialogue: held static poses + robot proposes, user confirms

Status: Accepted (2026-12-03)

## Decision
Clap / triple tap / wave (camera, motion-based) were unreliable on the webcam: dropped.
Replaced by 4 static poses held still ~0.8 s (`vision/gestures.py`: `classify_pose`, `PoseHold`):
open_palm (upright) = wake / stop, point = select item or spot, thumbs_up = yes, thumbs_down = no.
Dialogue state machine in `tasks/gesture_flow.py` (`GestureFlow`): idle -> palm -> listening (robot nods)
-> thumbs up = do the suggestion (set table / clear table) or point item -> point destination -> thumbs up.
Each state only listens to its own gestures (main defence against false positives); listening times out
after 6 s; open palm always stops a busy arm. Demo with simulated arm + macOS sounds: `scripts/gesture_live.py`.
Finger extension from MediaPipe world (3D) landmarks; up/down from the image (camera must be upright).

## Alternatives dropped
- MediaPipe Gesture Recognizer model: needs another download (venue has no internet); landmark rules suffice.
- Clap via camera: hands overlap -> tracking lost. If wanted later: double clap via the microphone.

## Open
Not wired to the arm yet (actions: nod, hover xy, set_table, clear_table, move src dst, cancel, stop;
xy = pixel -> robot via vision/hand_point.py). table_set is a flag until vision reports table contents.
Thresholds tuned on synthetic hands only.

## Log
