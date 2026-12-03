# Vision -> arm interface: `vision/api.py` (SeenObject, ObjectLocator, objects.json schema 1)

Status: Accepted
Area: vision
Branch: vision/api   Owner: vision session

## Context
The arm module (Fairino via airo: 4x4 TCP poses in metres; or the Robot API / `tasks/pick_place.py`
`PickTarget`) needs unambiguous object data. The first output (`logs/objects.json` with ad-hoc keys,
`Detection` with attributes added on the fly) had no frame/units/version, no pose, a meaningless yaw for
round objects, processing time instead of capture time, and no quality flags.

## Decision
- `vision/api.py` is the only vision interface for other modules:
  - `SeenObject` (frozen): `label`, `confidence` (segmentation-model score), `T_base_object` (4x4, robot
    base frame; origin = top-surface centre, z up, x = footprint long axis, robot +x if round),
    `size` (length >= width, height), `yaw` (long axis in [-pi/2, pi/2), `None` if round), `table_z`,
    `footprint` (Nx2), `stamp` (ZED capture time from the node), `relabelled` + `model_label`
    (depth check overrode the model), `depth_coverage`. Helpers: `position`, `is_round`, `age`,
    `to_pick_target()`, `to_dict()/from_dict()`.
  - `ObjectLocator(camera, calib, seg="yoloe"|"background"|segmenter)`: loads calibration + model once;
    `get_objects(labels=None)` grabs one fresh frame, most confident first.
  - `save_json/load_json`: `{"schema": 1, "frame": "robot_base", "units": {...}, "stamp", "objects"}`;
    `load_json` refuses another schema/frame. `scripts/locate_objects.py` uses the same code.
- Split: vision says WHAT/WHERE; grasp strategy (per-label `T_object_grasp`) belongs to the arm code.
- Confidence stays the model score when the depth check relabels (the prototype score is ~0 for
  correct fixes and would get them filtered out); `relabelled` tells the consumer instead.
- Dropped: HTTP service for detections (arm code runs on the same laptop: a function call is simpler;
  JSON stays for other processes and logs); grasp poses inside vision.

## Consequences / open questions
- `age` compares the Jetson capture clock with the laptop clock: unverified that they are in sync.
- Arm side still to write the per-object grasp offsets and a Fairino touch-off calibration.
- Old `vision/locate.to_dict` removed; `Detection` (pixel + metric) remains internal to vision.

## Log
- 2026-12-03 13:34: implemented; tests `tests/test_api.py` (conventions, PickTarget, JSON round trip,
  capture stamp) + full suite 59 passed; `locate_objects.py` run end to end against a fake ZED node with
  YOLOE, its JSON loads back with `load_json`.
