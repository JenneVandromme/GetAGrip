# ZED SDK directly on the laptop (USB), next to the Jetson node

Status: Accepted (working on wolf's laptop: image, NEURAL depth, YOLOE on live frames)
Area: vision
Branch: vision/zed-sdk   Owner: zed-sdk session

## Context
The vision pipeline (`vision/locate.py` on `vision/localize`) reads the ZED through `zed_node/` on the Jetson,
which was not serving yet. Earlier notes said "the laptops have no NVIDIA GPU": wolf's laptop has an
RTX 4070 Laptop GPU (Ubuntu 26.04, kernel 7.0.0-44), so the SDK can run locally.

## Decision / findings
- ZED SDK 5.6.0, `ZED_SDK_Ubuntu24_cuda13.0_tensorrt10.13_v5.6.0.zstd.run`
  (`https://download.stereolabs.com/zedsdk/5.6/cu13/ubuntu24`), installed with
  `-- silent skip_cuda skip_python`. Same SDK version as the Jetson image (`stereolabs/zed:5.6-...`).
- No CUDA toolkit needed: `libsl_zed.so` links only libcuda/libnvcuvid/libnvidia-encode (driver), TensorRT
  10.13 ships in the installer. The installer's CUDA auto-install would use NVIDIA's ubuntu2604 repo, hence skip.
- Installer accepts any CUDA 13.x (detected via /usr/local/cuda), warns on Ubuntu 26.04 vs 24 but continues
  in silent mode; Qt5 tool deps resolve (libqt5opengl5 -> libqt5opengl5t64).
- NVIDIA driver was not loaded: `linux-modules-nvidia-595-open` was only installed for kernel 7.0.0-34, not the
  running 7.0.0-44. Fixed by installing the module package for the running kernel.
- Installer bug with `skip_cuda`: it copies TensorRT into /usr/local/cuda/lib64 but skips its
  `chmod a+rx`, leaving the libs root-only -> "libnvinfer.so.10 ... missing". Fix:
  `sudo chmod a+rx /usr/local/cuda/lib64/libnvinfer* /usr/local/cuda/lib64/libnvonnxparser*`.
  (/usr/local/cuda here comes from Ubuntu's cuda-libraries-13-1, installed on the way.)
- Python: `pyzed` 5.6 wheel as optional extra `zed` (direct URL, marker linux x86_64 + Python 3.12; needs hatch `allow-direct-references`) in
  `pyproject.toml`/`uv.lock`, so `uv sync` doesn't remove it. Only depends on numpy.
- `vision/camera.py`: `LocalZedCamera`, spec `"zed"` (vs `"zed:<host>"` for the Jetson node). Same surface
  (`read()` BGR, `read_depth()` metres NaN-invalid, `K`), so `locate_objects.py --camera zed` should work as is.
- Dropped: Docker image on the laptop (no docker installed, more moving parts); CUDA toolkit from Ubuntu
  multiverse (`cuda-toolkit-13-1`, not needed).

## Consequences / open questions
- NEURAL depth downloads + optimises its model on the first open per machine: do it once with internet.
- Not yet run: table calibration + `locate_objects.py --camera zed` with the camera mounted over the table.
- Torch stays CPU-only (from vision/localize) even on this GPU laptop: YOLOE ~1 s/frame on CPU here. CUDA torch
  is an option if speed matters (needs its own index for this machine only).
- ZED 2i minimum depth ~0.3 m: closer pixels are NaN.

## Log
- 2026-12-03 13:24: driver fixed, installer downloaded to ~/Downloads/zed-sdk and inspected, code + docs written.
- 2026-12-03 13:31: SDK installed; ZED 2i S/N 34670760 (FW 1523) opens over USB on wolf's laptop, HD720 left image
  OK with depth NONE (factory calibration auto-downloaded to /usr/local/zed/settings). Depth waits on the chmod fix.
- 2026-12-03 13:45: chmod fix applied; NEURAL depth works (first open optimised the model in ~25 s on the
  RTX 4070 although its ETA said 6 min; cached after; 31 fps HD720). Merged origin/vision/localize; YOLOE (`fetch_assets.py --yoloe`) segments live
  ZED frames, depth read per mask. `uv sync --extra zed --extra detector --reinstall-package opencv-contrib-python`.
- 2026-12-03 14:00: on main (64ce4d0); `LocalZedCamera.stamp` = ZED image timestamp for `vision/api`. Branches
  vision/localize, vision/api, vision/zed-sdk deleted (all content on main).
