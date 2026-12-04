# Per-object hard-coded grasp strategy (scrape grasp for flat objects)

Status: Accepted
Area: task
Branch: main   Owner: task / grasp strategy session

## Context
Flat test objects (`bord`/`paper_plate`, `onderlegger`/`onderleggertje`, `serviette`/`paper_napkin`)
cannot be picked reliably with a standard top-down pinch; they need a perpendicular-to-surface scrape
grasp where the right fingertip anchors inside the border while the left fingertip sweeps inward from
outside the border.

Measured object dimensions (cm):
- `onderlegger` (`onderleggertje`): diameter 18.8 cm
- `bord` (`paper_plate`): diameter 18.1 cm
- `serviette` (`paper_napkin`): length 19.7 cm, width 10.3 cm
- `cup` (`coffee_cup`): bottom diameter 4.7 cm, top diameter 7.0 cm
- `lid`: diameter 7.5 cm

## Decision
- Implemented in `tasks/hard_code_per_object.py` (moved from `robot/hard_code_per_object.py`, since
  `robot/` is for low-level drivers/transforms and `tasks/` is for manipulation behaviour).
- **Perpendicular-to-surface scrape grasp** for `bord`, `onderlegger`, `serviette`:
  1. Open both fingers completely (open span 7.9 cm = `2 * 39.5 mm` from finger compensation geometry).
  2. Approach perpendicular to the table, hovering 5 cm above `table_z`:
     - Right finger placed 4 cm inside the object border (`radius - 4 cm` for round objects;
       `serviette_width / 2 - 4 cm` along the short/width axis for `serviette`).
     - Left finger placed outward from the center (~3.9 cm outside the border).
     - Orientation: for round objects (`bord`, `onderlegger`), pick the border point closest to the
       current arm XY; for `serviette`, align along the short axis (perpendicular to `SeenObject.yaw`)
       on whichever side is closer to the arm.
  3. Descend linearly (`move_linear_to_tcp_pose`) until both fingertips touch `table_z`.
  4. Close while keeping the right fingertip fixed on the table (delegates to
     `tasks/finger_compensation.py` once merged from `gripper/finger-compensation`, or custom
     `close_left_fn`; falls back to `HalberdFingers.close_left()`).
  5. Lift linearly from the **actual post-close TCP pose** (since compensated mirrored closing shifts
     the TCP ~39.5 mm sideways and +14.2 mm up), keeping the hand perpendicular to the table.
- Tool-frame orientation uses `--closing-axis` (`y`, `-y`, `x`, `-x`, left finger -> right finger),
  matching `scripts/fairino_finger_close.py`.
- `lid` and `cup`/`coffee_cup` (parallel-to-surface grasp) raise `NotImplementedError` for now.
- Accepts both Dutch shorthand names and `vision/api.py` `LABELS`, plus `SeenObject` / `objects.json`.

## Consequences / open questions
- `gripper/finger-compensation` is not merged into `main` yet: once pushed, wire `_default_close_left`
  to the exact function signature in `tasks/finger_compensation.py`.
- `--closing-axis` (default `y`), `tcp_to_fingertip_z_m` (default `0.0`), and `surface_z_offset_m`
  must be verified on the real Fairino + Halberd hardware (start with hover run).
- `lid` and `cup` parallel-to-surface grasps remain to be implemented.

## Log
- 2026-12-03 15:11: moved `robot/hard_code_per_object.py` -> `tasks/hard_code_per_object.py`,
  implemented planner/executor/CLI aligned with `fairino_finger_close.py` (`--closing-axis` +
  post-close lift); added 18 unit tests in `tests/test_hard_code_per_object.py` (all passing).
- 2026-12-03 15:35: integrated `tasks/finger_compensation.py` (`FingerCompensation`,
  `ParallelogramFinger`) and `scripts/fairino_finger_close.py` (`ServoCart` streaming, `armed`,
  `preflight`, `save_log`, IK/soft-limit pre-check, verified defaults `--closing-axis -x`,
  `--arm-lag 0.085`, `--finger-speed 150`, `--finger-delay 0.01`), plus live `--camera` support.
- 2026-12-03 20:39: split `execute_scrape_grasp` into step helpers (`move_to_hover`, `open_fingers`,
  `descend_to_table`, `compensated_close`, `lift`). Added the cup flow `execute_cup_grasp`: hover 10 cm in front
  of the cup with the hand horizontal (TCP +z = approach, from the arm side), open fingers, MoveL in (`approach_cup`),
  `HalberdFingers.grab_cup` (open, then both 55 %), lift 10 cm. Fingertips 3 cm below the rim (rim from
  `SeenObject`, else table_z + 11 cm). `plan_grasp`/`execute_plan` pick the flow by label. Not tested on the real arm;
  sim IK check rejects both the flat and cup plans (pre-existing sim issue, unrelated to the split).
- 2026-12-03 20:44: cup grasp height hard-coded: fingertips `CUP_GRASP_HEIGHT_M` = 7 cm above table_z (no longer from the vision rim height).
- 2026-12-03 20:58: `scripts/test_grasp_flow.py` (testing only): choose `--flow scrape|cup`, the arm goes to the grasp pose, then typed y = compensated close / grab_cup, lift, y = release (open fingers). Flow order checked with a fake arm; not run on the real arm.
- 2026-12-03 21:15: re-applied audit fixes (`--workspace -0.8 0.8 -1.0 0.8` for Fairino table,
  `poses/touch2.json` IK seed, verified `move_to_joint_configuration` via IK); added drop/place
  planning & execution (`plan_place_object`, `execute_place_object`, `pick_and_place_object`) with
  `place_tcp_xy = target_center_xy - (half_extent - inset) * closing_dir` and 5 mm release clearance
  above closed tip height; built high-level demo in `tasks/table_demo.py` (set table -> interactive
  triple-tap move -> reverse-order cleanup, gesture & cup placeholders); 24 tests passing.
- 2026-12-03 21:29: implemented horizontal-wrist side grasp & place for `coffee_cup`
  (`tcp_pose_horizontal`, `finger_pct_for_width`, `plan_cup_grasp`, `execute_cup_grasp`,
  `plan_place_cup`, `execute_place_cup`): approaches 10 cm above `table_z`, moves linearly 5 cm
  past cup center, squeezes to `CUP_DIAMETER_BOTTOM_M` (4.7 cm -> 50.0 %), keeps wrist strictly
  horizontal via `MoveL` throughout lift/transit/drop/retreat; enabled in `tasks/table_demo.py`
  (`lid` remains `NotImplementedError`); 29 tests passing.
- 2026-12-03 22:33: ran full `tasks/table_demo.py --sim` end-to-end on the MuJoCo Fairino FR3
  simulator with fake detections (`logs/sim_fake_objects.json`). Discovered exact Fairino FR3
  reach envelopes: vertical flat-object grasps work across `r in [0.30, 0.54] m`, while horizontal
  cup grasps need `r_cup in [0.58, 0.65] m` because the 310 mm flange+tool reaches forward (the
  old `coffee_cup` target `(0.22, -0.36)` failed IK on pre-grasp!). Updated `TABLE_SETTING_TARGETS`
  in `tasks/table_demo.py` to reachable poses; full set -> interactive point -> reverse cleanup
  completed with 0 faults and 31/31 tests passing.
- 2026-12-03 22:42: wired `tasks.table_demo` into the G.R.I.P. Control UI (`ui/programs.py`,
  "Table setting demo" under Demo), added `--fake-detections`, and switched `--sim` mode to use
  `sim/fairino/fake_gripper.py` (`FakeHalberdFingers`) + real `ServoCart` so the 3D hologram
  animates both the arm compensation and the parallelogram fingers live; verified end-to-end (32/32 tests).
- 2026-12-03 22:44: enabled live MediaPipe finger/hand detection directly in SIM UI (`SIM + webcam
  finger gestures` preset using `--gesture-camera 0`, plus `ZED + 3D finger gestures` using shared
  `--camera zed --gesture-camera zed`); added `allow_uncalibrated` fallback in `VisionGestureSource`
  for SIM testing when `table.json`/`hand_point.json` aren't present yet.
- 2026-12-03 22:48: merged origin/main into `gripper/grab-cup`. Main's `tasks/hard_code_per_object.py`
  (place, cup side grasp, IK-seeded MoveJ) and its tests are the base; the branch's own cup planner
  (`side_tcp_pose`, `plan_grasp`, `execute_plan`, `CUP_GRASP_HEIGHT_M`) is dropped for main's
  (`tcp_pose_horizontal`, `plan_object_grasp`, `execute_grasp`). Kept from the branch: step helpers
  (`move_to_hover`, `open_fingers`, `descend_to_table`, `approach_cup`, `grab_cup`, `lift`), release helpers
  (`release_left_then_right`, `release_lid`, `release_both_fast`), `LID_CLOSE_PCT`, `LID2_CLOSE_SPEED`; the
  scrape and cup flows now call these helpers. Cup: `cup_grasp_height_m` 10 -> 7 cm (branch decision), order
  hover -> open -> approach -> squeeze (`squeeze_pct` = 50 %) -> lift (main opened before the pre-grasp move).
- 2026-12-03 22:53: added live 3D table objects (napkin box, bord/onderlegger discs, tapered cup
  cylinder) to G.R.I.P. Control UI (`ui/server.py`, `ui/static/app.js`, `SceneObjectTracker`);
  switched `VisionGestureSource` to use `tasks/gesture_flow.py` (`GestureFlow`: OPEN PALM wake ->
  THUMBS UP / POINT -> THUMBS UP confirm, ignoring stray poses without open-palm wake).
- 2026-12-03 23:13: lid onto the cup (`plan_lid_on_cup`, `execute_lid_on_cup`, CLI `--object lid --xy <lid>
  --cup-xy <cup>`, test script `--flow lid2`). Decided with Wolf: no scrape; centred over the lid with the fingers fully
  open, open fingertips 6 mm above the table; close both to 52 % at 20 %/s while the arm only rises (new
  `VerticalCompensation`, +16.8 mm, so the tips don't dig into the table); lift, carry the lid centre over the cup
  centre, fingertips 1 cm above the rim (cup 9.4 cm); release both at max speed; up 5 cm; close fully; tap down 5 cm
  and back up at 0.1 m/s. Lid detection is a placeholder (`locate_lid` raises): lid position typed, cup from
  `--cup-xy` or the camera. Runs end to end in the sim; not run on the real arm. `table_demo` still skips the lid.
- 2026-12-03 23:39: integrated lid-on-cup into the G.R.I.P. Control UI simulation: added 3D lid disc
  (`LID_DIAMETER_M = 7.5 cm`) + `CUP_HEIGHT_M = 9.4 cm` cup height + companion-riding in `SceneObjectTracker`,
  wired `put_lid_on_cup` into `tasks/table_demo.py` (`set_the_table` + `make_fake_detections`), updated
  `coffee_cup` set-table target to `(0.24, -0.50)` with `--cup-standoff 0.06` so horizontal cup grasp/place
  and top-down lid-on-cup all pass Fairino FR3 IK, wired `FakeHalberdFingers` + `SceneObjectTracker` in
  `tasks/hard_code_per_object.py --sim`, and added a 1-click "Lid onto cup" preset in `ui/programs.py`.
- 2026-12-04 09:56: wired live camera & IPC `perception_node` detections into `scripts/test_grasp_flow.py`
  (`--camera`, `--bus`, `--seg`, `--conf`, `--frames`, `--workspace`, `--roi`/`--no-roi`) and removed the hardcoded
  `--from-json logs/objects.json` from all `grasp_test` UI variants in `ui/programs.py`. In REAL mode it
  automatically uses the running `perception_node` on the IPC bus (falling back to live `ObjectLocator("zed")` and
  refreshing `logs/objects.json`), in SIM mode it uses `ObjectLocator("sim")` (auto-spawning the demo set if empty),
  and `--xy` / `--from-json` still work as extra-arg overrides.
