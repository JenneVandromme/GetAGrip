# YOLOE instance segmentation for the objects, depth to check labels

Status: Accepted (tested on the object photo + synthetic ZED frames; not yet on the real ZED)
Area: vision
Branch: vision/localize   Owner: vision session
Supersedes (segmentation step of): 2026-12-03-1144-vision-object-localisation.md

## Context
Empty-table background difference is fragile (light, shadows, bumped camera) and merges touching objects
(the doily touches the plate in the photo). Open-vocabulary segmentation separates instances and needs
no background capture.

## Decision
- `vision/learned.py` `YoloeSegmenter`: Ultralytics YOLOE-26s-seg with text prompts per label
  (PROMPTS: "paper coffee cup"/"cup", "paper plate"/"plate", "paper napkin"/"napkin",
  "lace paper doily"/"doily"), class-agnostic NMS, full-resolution masks. Default in
  `scripts/locate_objects.py` (`--seg yoloe`); `--seg background` stays as the fallback.
- imgsz 640: on the photo, 640 gives clean masks in 0.16 s (laptop CPU); 1280 clips masks to wrong boxes
  (plate cut off straight) in 0.52 s. At 640 YOLOE calls the lace doilies "paper_plate" (0.87).
- Labels are checked with depth: HEIGHT_RANGE per label (cup 5-25 cm, plate rim 1.2-6 cm, napkin < 3 cm,
  doily < 1.2 cm). A label outside its range is replaced by the nearest prototype among labels that fit,
  only when > 50 % of the mask has valid depth. Output keeps `model_label` for debugging.
- The 3D measurement (footprint, centre, height, closing yaw, robot frame) is unchanged.
- YOLOE-26 instead of YOLOE-11: 11 needs the 600 MB `mobileclip_blt` text encoder, 26 the 254 MB
  `mobileclip2_b`. Weights (31 MB) + prompt embeddings are cached in `vision/.cache/models`
  (`scripts/fetch_assets.py --yoloe`); the text encoder is then no longer needed (offline OK).
  The encoder is downloaded into a temp dir and dropped; only the embeddings are kept.
- Linux uses CPU-only PyTorch (`pyproject.toml` `[tool.uv.sources]` -> download.pytorch.org/whl/cpu):
  PyPI's Linux torch pulls ~5 GB of CUDA libs, the laptops have no NVIDIA GPU, and that filled the disk.
  `uv sync --extra detector` then needs `--reinstall-package opencv-contrib-python` (cv2 clash).
- Dropped: YOLO-World (boxes only, no masks -> no footprint/orientation); fine-tuned YOLO-seg
  (best for a fixed set, but needs ~50 annotated ZED frames: next step if YOLOE misses objects on the
  real camera).

## Consequences / open questions
- Untested on the real ZED view (node not serving yet). The photo was a handheld oblique shot.
- Height thresholds depend on real ZED noise on flat paper; tune HEIGHT_RANGE after the first frames.
- Laptop CPU: ~0.2 s inference + ~1 s frame transfer/measurement. Running YOLOE on the Jetson GPU is
  possible later if speed matters.

## Log
- 2026-12-03 12:59: photo test (7 objects found, touching doily/plate split), synthetic segmenter test
  (doily mislabelled "paper_plate" corrected by height), fake-ZED-node end-to-end run of
  `locate_objects.py --camera zed:127.0.0.1:8555`; full suite 48 passed.
- 2026-12-03 13:08: rebased on main (Fairino arm, Halberd gripper); 57 tests pass. The arm is a Fairino
  FR3: output (robot base frame, metres, radians) matches airo's `get_tcp_pose` units, but
  `calibrate_camera.py --touch` still uses the Franka backend, so calibrate with `--sheet-origin` (or
  add a Fairino touch-off). Worktree moved to `.claude/worktrees/vision-localize`.
