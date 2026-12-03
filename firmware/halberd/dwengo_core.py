# PlatformIO pre-script: fetch Dwengo's Halberd board variant + libraries (once, needs internet).
# Pinned to the Dwengo nRF52 core release that the Arduino Boards Manager index points to.
import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

Import("env")  # noqa: F821  (provided by PlatformIO/SCons)

VERSION = "1.0.1"
URL = f"https://github.com/dwengovzw/dwengo_nrf52_core/releases/download/{VERSION}/dwengo-nrf52-{VERSION}.tar.bz2"
SHA256 = "fd31eb3a24ab138a4f26ebb4662cb3dcca46484fbbf1254615cf1b3512cb4176"
KEEP = ("variants/halberd/", "libraries/HalberdGripper/", "libraries/HalberdGripperSensor/",
        "libraries/DwengoCompatibilityLayer/")

dest = Path(env.subst("$PROJECT_DIR")) / ".dwengo"  # noqa: F821
stamp = dest / f".version-{VERSION}"

if not stamp.exists():
    print(f"Fetching Dwengo nRF52 core {VERSION} (Halberd variant + libraries) ...")
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    archive = dest / "core.tar.bz2"
    try:
        urllib.request.urlretrieve(URL, archive)
    except OSError as e:
        raise SystemExit(f"Could not download {URL}: {e}\nRun the first build with internet access.")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"Checksum mismatch for {URL}")
    with tarfile.open(archive) as tar:
        for m in tar.getmembers():
            rel = m.name.split("/", 1)[1] if "/" in m.name else ""
            if rel.startswith(KEEP) and (m.isfile() or m.isdir()):
                m.name = rel
                tar.extract(m, dest, filter="data")
    archive.unlink()
    stamp.touch()
