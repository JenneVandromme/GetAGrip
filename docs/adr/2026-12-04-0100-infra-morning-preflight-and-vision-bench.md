# Day-2 Morning Preflight, Offline Vision Replay/Noise Benchmark, and Browser MJPEG HUD Streamer

Status: Proposed (verified via pytest + live CLI runs against sim & recorded ZED clips)
Area: infra / vision
Branch: feat/morning-preflight-and-vision-bench   Owner: overnight engineering session

## Context
- Venue bringup on Day 2 requires checking offline assets, pose files, camera/table calibration, Fairino soft-limit reachability, and persistent IPC bus nodes quickly without ad-hoc guesswork.
- The repo already contains recorded ZED venue clips (`data/zed_20261203/clip5s_0001.npz`, `clip5s_0002.npz`), and `vision/locate.py` relies on a 12 mm depth boundary separating `onderleggertje` from `paper_plate`.
- OpenCV `cv2.imshow` windows are awkward on projector setups compared to a browser-viewable stream.

## Decision
- **`scripts/morning_preflight.py`**: read-only readiness audit (assets, `fingers_calibration.h`, `calibration.json` finger-axis mismatch warning, `touch2.json`/`handshake.json` joint margins, `table.json` RMS, IPC bus node health, and full `SET_ORDER` + `LidOnCupPlan` IK verification) printing actionable fix commands.
- **`scripts/vision_replay_bench.py`**: stress-tests `vision.locate.Locator` across realistic stereo depth noise (`0..8 mm`) on synthetic overhead RGB-D frames and inspects real recorded ZED `.npz` clips, exporting a Markdown report (`logs/vision_bench_report.md`).
- **`scripts/perception_mjpeg.py`**: zero-dependency stdlib HTTP MJPEG streamer (`http://127.0.0.1:8770/stream.mjpg` + `/snapshot.jpg`) with live IPC bus phase/prompt HUD overlay.
- Registered all three tools in `ui/programs.py`.

## Log
- 2026-12-04 01:00: implemented preflight, vision bench, MJPEG streamer, UI registration, and verified with `tests/test_preflight_and_bench.py`.
