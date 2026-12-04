# Post-lift camera pick verification and alternate-side retry

Status: Accepted
Area: task
Branch: main

## Context
Occasionally a flat scrape or cup grasp misses on the first attempt, leaving the object sitting on the table. Carrying an empty gripper to the target wastes time and corrupts tracked poses, while a naive camera check risks falsely aborting a successful pick due to ZED/pipeline lag, arm occlusion, low-confidence ghosts, or seeing the object lifted in the air.

## Decision
Add conservative post-lift verification (`verify_object_picked`) and alternate-side retry directly in `tasks/motion_executor.py` (`grab_object` / `_resolve_reachable_grasp_plan`), wired into `tasks/table_demo.py` (`set_the_table`, `handle_interactive_taps`, `clean_the_table`, `TableDemoPipeline`, `watch_and_move_objects`; opt-out via `--no-verify-pick`):
- **Conservative failure criterion (never falsely restart)**: right after `execute_grasp()` finishes lifting to `T_lift`, wait `settle_s = 0.35 s` and only declare a failed pick if `confirm_scans = 2` consecutive fresh scans (`scan_interval_s = 0.25 s`) ALL confidently (`conf >= 0.45`, `depth_coverage >= 0.30`) see the object still resting steadily on the table (`d_xy <= 4.5 cm`, `height_above_rest <= 3.5 cm`, inter-scan drift `<= 3 cm`, capture timestamp `>= lift_done_ts`). Missing detections (arm occlusion / lifted out of ROI), camera errors, stale timestamps, low confidence/depth, XY motion, or elevated Z all return `picked_ok = True`.
- **Alternate-side retry**: on confirmed miss, reopen fingers, update the object pose to the freshly observed position, exclude the failed direction (`exclude_dirs`, minimum separation `35 deg`), and retry (up to `max_pick_retries = 2`):
  - `paper_napkin`: retries the exact opposite short side (`-outward_dir`), stopping cleanly if both sides fail.
  - Round flat objects (`paper_plate`, `onderleggertje`) & `coffee_cup`: retries 180 deg opposite first, then other distinct angles around the center point.
- If all attempts fail, `grab_object()` returns `None` so `move_object()` skips `drop_held_object()` and returns `False`.

## Consequences / open questions
- Automatically skipped in `--dry-run`, `--from-json`, and `--fake-detections` (non-live vision) modes.
- Settle/interval timings (`0.35 s` / `0.25 s`) add ~`0.35 s` on successful picks (scan 1 immediately confirms gone/lifted) and ~`0.60 s` to confirm a real miss before retrying.

## Log
- 2026-12-04 12:08: Implemented in `tasks/motion_executor.py` and `tasks/table_demo.py`; verified with unit tests (lag, stale timestamps, occlusion, lifted-in-air height, noise, serviette opposite side, round/cup multi-angle retries, exhausted abort) and full MuJoCo sim control-flow test.
