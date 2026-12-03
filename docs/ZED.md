# ZED camera on a laptop (USB)

Two ways to use the ZED:

* **On a laptop with an NVIDIA GPU** (this page): ZED on the laptop's USB 3 port, `open_camera("zed")`.
* **On the Jetson** (`zed_node/`, `wendy run`): laptop reads frames over HTTP, `open_camera("zed:<host>")`.
  Use this one on laptops without an NVIDIA GPU.

Both give the same Python surface: `read()` (left image, BGR uint8), `read_depth()` (metres, NaN = invalid), `K`.

## Install (Ubuntu 24.04/26.04, x86_64, NVIDIA GPU)

ZED SDK 5.6 is self-contained: TensorRT is bundled and `libsl_zed` only needs the NVIDIA driver, so no CUDA
toolkit is required (hence `skip_cuda`; on 26.04 the installer's own CUDA install would look for a
non-existent NVIDIA ubuntu2604 repo).

```bash
# 1. NVIDIA driver must be loaded. If nvidia-smi fails after a kernel update, the driver module for the
#    running kernel is missing:  sudo apt install linux-modules-nvidia-595-open-$(uname -r)
nvidia-smi

# 2. SDK (1.7 GB, download at home / on venue Wi-Fi). Installs into /usr/local/zed, asks for sudo.
wget -O ZED_SDK.zstd.run https://download.stereolabs.com/zedsdk/5.6/cu13/ubuntu24
sudo apt install -y zstd
bash ZED_SDK.zstd.run -- silent skip_cuda skip_python
# Installer bug: with skip_cuda it leaves the bundled TensorRT libs root-only (rwx------), so depth fails with
# "libnvinfer.so.10 missing". Make them readable:
sudo chmod a+rx /usr/local/cuda/lib64/libnvinfer* /usr/local/cuda/lib64/libnvonnxparser*

# 3. Python API into the project venv (pyzed 5.6 wheel, Python 3.12, pinned in uv.lock)
uv sync --all-extras          # or at least: uv sync --extra zed

# 4. Check (camera on a USB 3 port)
/usr/local/zed/tools/ZED_Diagnostic
uv run python -c "from vision.camera import open_camera; c=open_camera('zed'); print(c.read().shape, c.K)"
```

The 26.04 installer warns "possibly unsupported OS version" (it targets Ubuntu 24); `silent` continues.
AI models for NEURAL depth are downloaded and optimised on first open (takes minutes, needs internet once).
Then use it anywhere a camera spec is accepted, e.g. `--camera zed`.
