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
