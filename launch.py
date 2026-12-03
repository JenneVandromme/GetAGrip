#!/usr/bin/env python3
"""GetAGrip control UI: `python3 launch.py` (macOS/Linux) or `py launch.py` / `python launch.py` (Windows).

Any Python 3.8+ works: this file only uses the standard library. It
  1. finds uv (installs it if missing, needs internet once),
  2. makes .venv match pyproject.toml/uv.lock (`uv sync --all-extras`; only when they changed;
     falls back to --offline at the venue, uv also installs the right Python version),
  3. fetches the 3D/hand models if they are missing (needs internet once),
  4. starts the UI server (ui/server.py) inside .venv and opens the browser.

    python3 launch.py                 # normal
    python3 launch.py --no-browser    # don't open a browser tab
    python3 launch.py --skip-sync     # don't touch .venv (fastest start)
    python3 launch.py --port 8800
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
VENV = REPO / ".venv"
WIN = os.name == "nt"
VENV_PY = VENV / ("Scripts/python.exe" if WIN else "bin/python")
STAMP = VENV / ".getagrip-sync"
SYNC = ["sync", "--all-extras"]  # CLAUDE.md: always all extras (uv sync removes the ones you don't list)
HAND_MODEL = REPO / "vision" / ".cache" / "models" / "hand_landmarker.task"
FAIRINO_CACHE = Path(os.environ.get("GETAGRIP_CACHE", "~/.cache/getagrip")).expanduser()

C = sys.stdout.isatty() and not WIN or os.environ.get("WT_SESSION")  # colours where they work
CYAN, DIM, RED, GREEN, RESET = (("\033[96m", "\033[2m", "\033[91m", "\033[92m", "\033[0m") if C else ("",) * 5)


def say(msg: str, col: str = CYAN) -> None:
    print(f"{col}[launch]{RESET} {msg}", flush=True)


def find_uv() -> str | None:
    exe = "uv.exe" if WIN else "uv"
    cands = [shutil.which("uv")]
    home = Path.home()
    cands += [str(home / ".local" / "bin" / exe), str(home / ".cargo" / "bin" / exe)]
    if WIN and os.environ.get("LOCALAPPDATA"):
        cands.append(str(Path(os.environ["LOCALAPPDATA"]) / "uv" / exe))
    return next((c for c in cands if c and Path(c).is_file()), None)


def install_uv() -> str | None:
    say("uv not found: installing it (needs internet, once) ...")
    try:
        if WIN:
            subprocess.run(["powershell", "-ExecutionPolicy", "ByPass", "-NoProfile", "-c",
                            "irm https://astral.sh/uv/install.ps1 | iex"], check=True)
        elif shutil.which("curl"):
            subprocess.run(["sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"], check=True)
        else:
            subprocess.run(["sh", "-c", "wget -qO- https://astral.sh/uv/install.sh | sh"], check=True)
    except (OSError, subprocess.CalledProcessError):
        say("the uv installer failed; trying pip ...", RED)
        subprocess.run([sys.executable, "-m", "pip", "install", "--user", "uv"], check=False)
    uv = find_uv()
    if uv is None:  # pip --user puts it in the user scripts dir
        try:
            import sysconfig

            p = Path(sysconfig.get_path("scripts", f"{os.name}_user")) / ("uv.exe" if WIN else "uv")
            uv = str(p) if p.is_file() else None
        except Exception:
            uv = None
    return uv


def lock_hash() -> str:
    h = hashlib.sha256()
    for f in ("pyproject.toml", "uv.lock"):
        p = REPO / f
        h.update(p.read_bytes() if p.exists() else b"")
    h.update(f"{platform.system()}-{platform.machine()}".encode())
    return h.hexdigest()


def sync(uv: str, force: bool) -> bool:
    want = lock_hash()
    if not force and VENV_PY.exists() and STAMP.exists() and STAMP.read_text().strip() == want:
        say(f"{DIM}environment up to date{RESET}")
        return True
    say("syncing the Python environment (uv sync --all-extras) ...")
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(VENV))
    if subprocess.run([uv, *SYNC], cwd=REPO, env=env).returncode != 0:
        say("online sync failed (no internet?): retrying from uv's cache (--offline) ...", RED)
        if subprocess.run([uv, *SYNC, "--offline"], cwd=REPO, env=env).returncode != 0:
            if VENV_PY.exists():
                say("sync failed again: starting with the EXISTING environment (may be outdated)", RED)
                return True
            return False
    STAMP.write_text(want)
    say("environment ready", GREEN)
    return True


def fetch_assets() -> None:
    fairino_ok = any(FAIRINO_CACHE.rglob("*.STL")) if FAIRINO_CACHE.exists() else False
    if HAND_MODEL.exists() and fairino_ok:
        return
    say("downloading the 3D arm / hand models (scripts/fetch_assets.py, needs internet) ...")
    r = subprocess.run([str(VENV_PY), str(REPO / "scripts" / "fetch_assets.py")], cwd=REPO)
    if r.returncode != 0:
        say("asset download failed: the UI still runs, the 3D view may be empty. Retry with internet.", RED)


def main() -> int:
    argv = sys.argv[1:]
    if "-h" in argv or "--help" in argv:
        print(__doc__)
        return 0
    skip = "--skip-sync" in argv
    argv = [a for a in argv if a != "--skip-sync"]
    say(f"G.R.I.P. launcher  {DIM}({platform.system()} {platform.machine()}, launcher Python "
        f"{platform.python_version()}){RESET}")
    if not skip:
        uv = find_uv() or install_uv()
        if uv is None:
            say("could not get uv. Install it by hand: https://docs.astral.sh/uv/getting-started/installation/",
                RED)
            if not VENV_PY.exists():
                return 1
        elif not sync(uv, force=not VENV_PY.exists()):
            say("could not create the environment. Connect to the internet once and run launch.py again.", RED)
            return 1
        fetch_assets()
    if not VENV_PY.exists():
        say(f"no environment in {VENV}: run without --skip-sync", RED)
        return 1
    import signal

    signal.signal(signal.SIGINT, signal.default_int_handler)
    cmd = [str(VENV_PY), "-m", "ui.server", *argv]
    proc = subprocess.Popen(cmd, cwd=REPO)
    while True:  # Ctrl+C reaches the server too: let it stop running programs cleanly, then exit
        try:
            return proc.wait()
        except KeyboardInterrupt:
            continue


if __name__ == "__main__":
    sys.exit(main())
