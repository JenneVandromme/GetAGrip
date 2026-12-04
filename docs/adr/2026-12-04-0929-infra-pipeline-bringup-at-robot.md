# Pipeline bring-up at the robot, step by step

Status: Accepted
Area: infra

## Decision
`scripts/pipeline_steps.py <step>` checks one layer at a time: `net`, `arm`, `bus`, `vision`, `plan` are read-only
(`all` runs them in order and stops at the first FAIL). `gripper`, `grasp` and `demo` move hardware and ask before moving
(by default with a 20 mm hover and 20 % speed). It reuses `fairino_check`, `BusPerceptionClient`, `_resolve_reachable_grasp_plan`,
`test_grasp_flow.py` and `table_demo`.

## Log
- 2026-12-04 09:30: net + arm OK (FR3 SDK V2.3.2 / Robot V4.0.2, manual, no fault, TCP (-0.05,-0.46,+0.17)).
  Camera calib `table.json` table_z=-0.054, RMS 4.4 mm. The lid has no pick/place in `TABLE_SETTING_TARGETS`, so `plan` skips it.
- 2026-12-04 09:40: `perception_node --camera zed` fails with "CAMERA STREAM FAILED TO START" when `zed_node/app.py` already
  holds the ZED (port 8554). Fix without killing it: `perception_node.py --camera zed:127.0.0.1`. Bus OK. gripper_node up but
  `connected=False`: MEGAGRIPPER not advertising at all in a BLE scan (off / flat battery / held by another client).
- 2026-12-04 09:50: gripper reconnected after power-cycle; net/arm/bus all OK. vision: 0 objects. `scripts/vision_debug.py`
  (raw YOLOE at conf 0.05 + which filter drops each segment + `logs/vision_debug.jpg`): no task objects were on the table
  (only taped paper target squares), the arm was in view, YOLOE picked up filament spools / gripper parts at conf 0.06-0.43 and
  measure() rejected them. Depth is 97 % valid. The table sits +26 mm above calib table_z at the image centre: recheck once
  objects are out. Careful: `pkill -f <pattern>` also kills the shell running it when the pattern appears in its own command line.
- 2026-12-04 10:05: **ZED depth vs click calibration: depth 4.7-5.2 % short** (measured = 0.95*expected - 6 mm, -30 mm at
  0.6 m up to -68 mm at 1.3 m), so everything measured from depth sat about +26 mm high and was pulled toward the camera. The cup
  footprint came out 274 mm long and was rejected. Fix: optional `depth_scale`/`depth_offset` in `TableCalibration`, applied in
  `Locator.geometry`, fitted on the table plane by `scripts/fit_depth_scale.py --save` (now 1.0543, +6.8 mm; residual 19 mm).
  **Rerun it after every recalibration.** Second cup fix in `Locator.measure`: for tall objects (top >= 30 mm) the footprint
  comes from raised pixels only (no-depth pixels hit the table plane far behind the cup). Result: cup 71x50x92 mm at
  (+0.12,-0.55), napkin OK.
  Open: (a) the paper plate rim is not visible in depth (top 0 mm), so the 12 mm height rule relabels a conf-0.85 plate as
  onderleggertje; (b) real-controller IK: "no IK solution" for the cup pregrasp at (+0.12,-0.55) while sim plans it (cup IK
  is seeded with the CURRENT joints; the arm was parked high); (c) 10:05 ethernet link to the arm went DOWN (no carrier).
- 2026-12-04 10:25: after merging 41b6563 (plate/onderlegger by chroma) + 766cae2 (ROI): all read-only steps PASS on the real
  setup (net, arm, bus with gripper connected, vision 5 objects, plan all reachable via the pose IK seeds). Cup IK needs the
  `poses/demo.json` elbow branch: play `demo` first so the first MoveJ is not a ~100 deg J5/J6 jump. Next: motion steps.
- 2026-12-04 10:35: camera is now shared. `zed_node/app.py` runs on the robot laptop (HD720/NEURAL, :8554, `/frame.npz`), and
  perception_node is a client of it (`--camera zed:127.0.0.1`). Other laptops: `--camera zed:192.168.58.10`.
  Same resolution/depth mode as direct USB, so table.json (incl. depth_scale) applies. First real scrape (napkin) gripped and
  lifted OK; finger_close timing: arm lag 116 ms (cfg 85), fingers +68 ms (cfg 10). The TCP is ~5 cm off the napkin centre
  BY DESIGN (edge scrape: right finger 4 cm inside the border).
- 2026-12-04 10:50: **table_z was 18 mm too high.** At `--hover-mm 0` the TCP went to table_z (-54.2 mm), but the open
  fingertips stayed ~20 mm above the table. Measured: open fingers touching the table = TCP z -0.072. Likely cause: the
  calibrate_click touches were made with CLOSED fingers (tip 16 mm lower than open, `closed_z_offset_m`). Fix: table_z and
  T_base_cam z both shifted by -17.8 mm (a pure vertical shift; camera x/y and depth_scale stay valid). Napkin grasp vs a
  hand-placed reference: -3 mm along the closing direction (40 mm inset OK), 25 mm along the long edge (harmless).
  **Next calibration: touch the table with the fingers OPEN (0 %), or redo this shift afterwards.**
- 2026-12-04 11:00: napkin first grasp OK with the corrected table_z. Pipeline restarted on 4678685 (vision colour rule):
  zed_node, ipc.bus broker, gripper_node, perception_node (`zed:127.0.0.1`). Restarting gripper_node left BlueZ holding the
  old BLE link (MEGAGRIPPER stops advertising): `bluetoothctl disconnect EA:3D:94:4F:E4:13` fixes it. A ~square napkin got
  yaw=None (round test) and the napkin planner refused it, so paper_napkin is now never "round" (`SeenObject.from_detection`).
  Cup grasp height 7 -> 8 cm (team decision at the robot). `--lift-mm 300/400` cup plans are reachable (flat objects are not).
- 2026-12-04 11:20: **Horizontal (cup) grasp: gripper rolled 180 deg, connector on TOP** (it hit the table side).
  `ScrapeGraspConfig.cup_roll_180=True` flips tool x/y in `tcp_pose_horizontal` (grasp + place). The J6-only roll is
  impossible (needs J6=180, soft limit +-175), so the arm uses the wrist-flipped branch (J4 ~+70, J5 ~-62). New
  `poses/cup_ready.json` = rolled pregrasp +150 mm in that branch (max 35 deg joint change to the pregrasp); it is the first
  IK seed in `_pose_seeds`. Play `cup_ready` before a cup grasp so the wrist flip happens high, not next to the table.
- 2026-12-04 11:10: **depth correction refit on the ROI only** (`fit_depth_scale.py` now masks to `vision/calib/roi.json`). The whole-field fit
  (1.0543, +6.8 mm; pixels out to 1.5 m) overshot by +11 mm in the working area (0.5-0.75 m): plates measured 188-191 mm instead of the
  hard-coded 181 and the bare table read 10 mm too low. ROI fit: depth * 1.090 - 24.3 mm, bare-table residual 3 mm, within 1 mm of the table
  plane at 0.5-1.5 m. Live check: plates 184-188 mm (+2..3 %, i.e. ~3 mm mask halo per side), doilies 195 (true 188), flat items 2-5 mm high.
  Still wrong, NOT depth: napkin 228x212 (true 197x103; mask merges with something), cup 62x49 / top 98 mm (true Ø70 / 110: rim is thin in
  depth), one plate 184x129 (occluded). Plate rim is only 6-10 mm in depth (true 20). Rerun `fit_depth_scale.py --save` after every recalibration.
  Colour rule finding for the plate/doily labels: under the cool light unsigned chroma overlapped (plates 9.1 / 14.0, doilies 13.0 / 11.2; wrong
  3 of 6), but the SIGNED Lab b* separates cleanly (plates +9.7 / +14.1, doilies -11.1 / -9.0) and so does lightness L (plates 184, doilies 217).
  Not applied: another session was editing `vision/segments.py` (colour.json threshold work) at the same time.
- 2026-12-04 11:40: **SUPERSEDES the 11:20 entry. The wrist-flipped cup_ready made the arm move into itself** (no fault,
  stopped). Now: J6-ONLY roll. `cup_roll_deg=172` (J6 soft limit +-175, `limit_problems` keeps 2 deg margin, and the
  controller IK refuses 175 anyway). Fingers end 8 deg short of upright, ~11 mm tip height difference. `_cup_ik_j6_roll`
  solves the UNROLLED pose from the demo/touch2/handshake seeds (never from the current joints), adds the roll to J6 and
  REJECTS any rolled solution whose joints 1-5 differ by >10 deg, so no wrist flips. Verified on the real controller: pregrasp
  [73,-48,137,-88,62,172] = unrolled + J6. New `poses/cup_ready.json` = that branch +150 mm [73,-87,129,-42,62,172].
  Transitions from the recorded poses to cup_ready all need big J5/J6 swings, so DRAG the arm near cup_ready by hand first.
- 2026-12-04 11:45: cup grasp stopped short of the cup on the real arm: `cup_overshoot_m` 5 -> 8 cm (TCP 8 cm past the cup centre; place uses the same offset, so the cup still lands centred).
- 2026-12-04 11:55: cup grasp works end to end on the real arm (connector up, 8 cm overshoot, 8 cm height). Cup approach + lift after grabbing now MoveL at `cup_linear_speed` 1.2 m/s (60 % of max, times the global override; was 0.02 m/s = 1 %, i.e. ~1 cm/s at global 50 %). Team choice over a 0.2 m/s middle option.
- 2026-12-04 12:00: `pipeline_steps.py grasp` used the saved logs/objects.json, so after the cup was moved it went to the OLD spot. It now passes `--bus` (fresh perception_node scan right before planning); `--last-scan` keeps the old behaviour.
- 2026-12-04 12:10: table demo now looks again before EVERY pick (set + cleanup): `refresh_pose` parks the arm at `poses/park.json` (record it out of camera view; without it the demo warns and scans anyway), rescans, and takes the detection of that label closest to its last pose (not seen -> last known). `--no-rescan` turns it off. Static-scene tests pass `rescan_each_move=False`.
- 2026-12-04 12:20: cup at (-0.124,-0.551) (r 0.565 m): the RADIAL horizontal approach has no IK at all (unrolled too, any J1 seed). Cup grasp now tries radial, then +-15/30/45/60 deg off radial (`cup_approach_dirs`, `reachable_cup_plan` in test_grasp_flow; same list first in the demo's candidates). There -15 deg works: [79,-48,142,-93,106,172], same arm branch, J6-only roll intact. Plan printout now shows the real overshoot (8 cm).
- 2026-12-04 12:30: from the cup config (after a cup run) to the plate hover, one MoveJ would turn J5 188, J6 207, J4 113 deg. `test_grasp_flow` now refuses a first move that turns any joint > 90 deg (`MAX_FIRST_JUMP_DEG`) and says to drag the arm near the start pose first (from touch2 to the plate hover it's <= 17 deg).
- 2026-12-04 12:40: after dragging the arm east of the plate, the round-plate edge facing the TCP was unreachable (no IK). test_grasp_flow now tries 12 edges around flat objects (`_best_scrape_plan`) and keeps the reachable one with the smallest joint move. To get from a cup/odd pose to the top-down start: `fairino_teach.py play touch2 --joint-by-joint` (first pose one joint at a time: J6, J5, J4, then J1-J3).
- 2026-12-04 12:50 INCIDENT: `fairino_teach.py play touch2 --joint-by-joint` (my advice) turned J4 ~190 deg on its own and swept the gripper + Halberd wrist into the arm (wrist crushed). Cause: URDF/IK/limits end at the flange, nothing models the mounted gripper; one-joint-at-a-time does not help when that one joint swings through the arm. Fix: `--joint-by-joint` removed; `fairino_check.big_joint_moves` refuses a MoveJ that turns J4/J5 > 45 deg or J1-3/J6 > 90 deg, used by `fairino_teach.py play` and `test_grasp_flow.py` (replaces the 90 deg-only check). Big reorientations (cup <-> flat): drag by hand, never a scripted move.
- 2026-12-04 13:15: user asked to drop the J1-J3/J6 move limits (blocked a plate grasp needing J1 126, J6 116 deg: a base swing + gripper spin, no self-collision risk). Only J4/J5 > 45 deg stays refused.
- 2026-12-04 13:30: on user request ALL scripted move limits removed (`big_joint_moves` deleted from fairino_check/teach/test_grasp_flow). Blocked a cup grasp needing J5 196 deg. Gripper-vs-arm self-collision is now covered by the whole-body planner (2026-12-04-1133-arm-whole-body-path-planning.md), which checks interpolated MoveJ paths but is not yet validated on the real arm.
- 2026-12-04 14:10: (1) crash `http.client.CannotSendRequest` + "inverse kinematics failed: Idle" in the table demo: the UI object tracker thread (`SceneObjectTracker`, 30 Hz get_tcp_pose while holding) and the main thread's ServoCart shared one xmlrpc ServerProxy (not thread-safe). `fairino_check.connect` now wraps it in `_LockedProxy` (RLock, one call at a time); 4 threads x 150 reads on the real arm: 0 errors. (2) table demo: before every pick (= after every placement) the arm returns to the START pose (joints where the program started, `home_q`) collision-free, then rescans; poses/park.json only used when no start pose. (3) set-table destinations all +15 cm in x (`SET_TABLE_SHIFT_X`): ond/plate (+0.20,-0.45), napkin (-0.01,-0.45), cup (+0.33,-0.58); all place poses pass real IK + collision.
- 2026-12-04 12:41: WORKING VERSION confirmed by the user on the real arm: 8262317 (retry_when_fail merged, diner far-side layout, start pose + rescan before every pick, thread-safe SDK proxy). Tagged `working-2026-12-04-1241`.
- 2026-12-04 12:51: interactive step: every OPEN PALM wake (arm to listen pose) now rescans the table (`rescan_scene`, per label the detection closest to its last pose) before the POINT is taken, so pointing uses the objects' current positions. Test `test_interactive_wake_rescans_before_point`. Not yet run on the real arm.
- 2026-12-04 13:06: 'no retries during cleanup': cleanup does pass verify_grab_fn (fake-arm run: 3/2/3/3 attempts). Real IK at the set-table spots: napkin, plate, onderleggertje have 2nd/3rd reachable sides, the CUP at (+0.07,-0.58) has only ONE -> retry gave up at once. Fix: if no other side was ever reachable, retry the same side once on the observed pose. Live camera check (objects lying still, arm low over the table) answers 'still on table' correctly for all 4; every 'assume picked' path of verify_object_picked now prints its reason (suspect: plate stacked on the onderleggertje not seen as paper_plate). Next cleanup run: read the [Verify] lines.
