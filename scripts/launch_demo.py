#!/usr/bin/env python3
"""One-command launcher for the complete GetAGrip demo (IPC bus + perception + gripper + table_demo).

Examples:
    uv run python scripts/launch_demo.py --sim --yes
    uv run python scripts/launch_demo.py --sim --handshake
    uv run python scripts/launch_demo.py --hover-mm 20
    uv run python scripts/launch_demo.py --zed-node --hover-mm 20
"""

from __future__ import annotations

try:
    import _common  # noqa: F401
except ImportError:
    from scripts import _common  # noqa: F401

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Sequence

from ipc.bus import DEFAULT_HOST, DEFAULT_PORT, connect_bus
from robot.gripper_node import SERVICE_GRIPPER_CMD, TOPIC_GRIPPER_STATE
from vision.node import SERVICE_SCAN_OBJECTS

REPO = _common.REPO_ROOT
DEFAULT_ZED_NODE_URL = "http://127.0.0.1:8554/health"


def is_zed_node_running(url: str = DEFAULT_ZED_NODE_URL, timeout: float = 0.3) -> bool:
    """Return True if a local `zed_node/app.py` HTTP server responds on `:8554`."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= int(getattr(resp, "status", 200)) < 500
    except Exception:
        return False


def has_gui_display() -> bool:
    """Return True when an OpenCV GUI window can be opened on this platform."""
    if sys.platform in ("win32", "darwin"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def resolve_camera_spec(explicit_camera: str | None, *, sim: bool, zed_node_up: bool) -> str:
    """Choose the right `--camera` spec for `perception_node`."""
    if explicit_camera:
        return explicit_camera
    if sim:
        return "sim"
    return "zed:127.0.0.1" if zed_node_up else "zed"


def _tail_log(path: Path, max_lines: int = 20) -> str:
    if not path.exists():
        return ""
    try:
        lines = deque(path.read_text(errors="replace").splitlines(), maxlen=max_lines)
        return "\n".join(lines)
    except OSError:
        return ""


def _spawn_background(cmd: list[str], log_path: Path) -> tuple[subprocess.Popen, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "w", encoding="utf-8", buffering=1)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO),
        stdin=subprocess.DEVNULL,
        stdout=fh,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=(os.name != "nt"),
    )
    return proc, fh


def _wait_for_zed_node(proc: subprocess.Popen, log_path: Path, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = _tail_log(log_path)
            raise RuntimeError(f"zed_node exited early (code {proc.returncode}):\n{tail}")
        if is_zed_node_running(timeout=0.3):
            return
        time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting for zed_node on :8554 (see {log_path})")


def wait_for_bus_services(
    bus,
    required_services: Sequence[str],
    spawned: Sequence[tuple[str, subprocess.Popen, Path]],
    *,
    timeout: float = 35.0,
    poll_interval: float = 0.25,
) -> None:
    """Block until every service in `required_services` is registered, or fail fast if a spawned child dies."""
    deadline = time.monotonic() + timeout
    req = list(required_services)
    while True:
        for name, proc, log_path in spawned:
            if proc.poll() is not None:
                tail = _tail_log(log_path)
                raise RuntimeError(f"{name} exited early (code {proc.returncode}). Log ({log_path}):\n{tail}")
        info = bus.info(timeout=2.0)
        svcs = set(info.get("services", {}).keys())
        if all(s in svcs for s in req):
            return
        if time.monotonic() >= deadline:
            missing = [s for s in req if s not in svcs]
            logs = ", ".join(f"{n}={p}" for n, _, p in spawned)
            raise TimeoutError(f"Timed out waiting for bus services {missing} (logs: {logs})")
        time.sleep(poll_interval)


def _terminate_children(children: list[tuple[str, subprocess.Popen, Any]]) -> None:
    for name, proc, fh in reversed(children):
        if proc.poll() is None:
            print(f"[launch_demo] Stopping {name}...")
            try:
                proc.terminate()
                proc.wait(timeout=4.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        try:
            fh.close()
        except Exception:
            pass


def build_table_demo_args(args: argparse.Namespace) -> list[str]:
    """Build CLI args passed to `python -m tasks.table_demo`."""
    cmd = ["--bus", "--bus-addr", args.bus_addr, "--ip", args.ip, "--gripper-name", args.gripper_name]
    if args.sim:
        cmd.append("--sim")
    if args.viewer:
        cmd.append("--viewer")
    if args.hover_mm is not None:
        cmd.extend(["--hover-mm", str(args.hover_mm)])
    if args.speed is not None:
        cmd.extend(["--speed", str(args.speed)])
    if args.joint_speed is not None:
        cmd.extend(["--joint-speed", str(args.joint_speed)])
    if args.linear_speed is not None:
        cmd.extend(["--linear-speed", str(args.linear_speed)])
    if args.handshake:
        cmd.append("--handshake")
    if args.no_rescan:
        cmd.append("--no-rescan")
    if args.verify_rescan:
        cmd.append("--verify-rescan")
    if args.watch:
        cmd.append("--watch")
    if args.spawn_preset:
        cmd.append("--spawn-preset")
    if args.no_gripper:
        cmd.append("--no-gripper")
    if args.real_gripper:
        cmd.append("--real-gripper")
    if args.yes:
        cmd.append("--yes")
    if args.dry_run:
        cmd.append("--dry-run")
    if args.listen_pose != "listen":
        cmd.extend(["--listen-pose", args.listen_pose])
    return cmd


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Launch the complete GetAGrip demo stack (IPC bus + perception + gripper + table_demo) in one command."
    )
    p.add_argument("--sim", action="store_true", help="run in MuJoCo simulation instead of the real Fairino FR3")
    p.add_argument("--viewer", action="store_true", help="open MuJoCo 3D viewer in --sim mode")
    p.add_argument("--ip", default="192.168.58.2", help="Fairino controller IP (default 192.168.58.2)")
    p.add_argument("--bus-addr", default=f"{DEFAULT_HOST}:{DEFAULT_PORT}", help="IPC bus address host:port")
    p.add_argument("--camera", default=None, help="override perception_node --camera (default: auto zed / zed:127.0.0.1 / sim)")
    p.add_argument("--zed-node", action="store_true", help="auto-start zed_node/app.py on :8554 if not already running")
    p.add_argument("--gripper-name", default="MEGAGRIPPER", help="Halberd BLE gripper name (default MEGAGRIPPER)")
    p.add_argument("--no-gripper", action="store_true", help="skip gripper_node and run without a gripper")
    p.add_argument("--real-gripper", action="store_true", help="with --sim: attach to real MEGAGRIPPER instead of sim gripper")
    p.add_argument("--hands", action="store_true", help="enable MediaPipe hands even in --sim mode")
    p.add_argument("--headless", action="store_true", help="run perception_node without an OpenCV HUD window")
    p.add_argument("--spawn-preset", action="store_true", help="with --sim: reset/spawn the 4-object challenge set")
    p.add_argument("--hover-mm", type=float, default=None, help="safety hover height in mm (e.g. 20 on first real run)")
    p.add_argument("--speed", type=int, default=None, help="Fairino global speed 1..100")
    p.add_argument("--joint-speed", type=float, default=None, help="joint speed [rad/s]")
    p.add_argument("--linear-speed", type=float, default=None, help="linear speed [m/s]")
    p.add_argument("--handshake", action="store_true", help="start with open-palm handshake in drag mode")
    p.add_argument("--no-rescan", action="store_true", help="disable rescanning before each pick")
    p.add_argument("--verify-rescan", action="store_true", help="verify each placement via vision rescan")
    p.add_argument("--watch", action="store_true", help="continuously poll and set newly placed objects")
    p.add_argument("--listen-pose", default="listen", help="poses/<name>.json for open-palm listen (default listen)")
    p.add_argument("--yes", action="store_true", help="skip the typed 'yes' confirmation prompt")
    p.add_argument("--dry-run", action="store_true", help="plan/print only without moving hardware")
    p.add_argument("--nodes-only", action="store_true", help="start and wait for bus/perception/gripper nodes, then exit 0")
    p.add_argument("--timeout", type=float, default=35.0, help="seconds to wait for nodes to register on the bus")
    args = p.parse_args(argv)

    log_dir = REPO / "logs" / "launch"
    spawned: list[tuple[str, subprocess.Popen, Any]] = []
    wait_specs: list[tuple[str, subprocess.Popen, Path]] = []

    try:
        # 1. Start/attach to the IPC bus first so child nodes never race spawning it.
        bus = connect_bus(args.bus_addr, name="launch_demo", auto_start=True)
        try:
            info = bus.info(timeout=2.0)
            services = set(info.get("services", {}).keys())

            # 2. Seed sim objects if needed before perception_node runs --scan-on-start.
            if args.sim:
                from sim.fairino.sim_objects import load_sim_objects, spawn_demo_set

                if args.spawn_preset or not load_sim_objects():
                    print("[launch_demo] Spawning 4-object challenge set on simulated table...")
                    spawn_demo_set()

            # 3. Optionally ensure zed_node is running, and choose camera spec.
            zed_up = False if args.sim else is_zed_node_running()
            if args.zed_node and not args.sim and not zed_up and not args.camera:
                zed_log = log_dir / "zed_node.log"
                print("[launch_demo] Starting zed_node/app.py on :8554...")
                proc, fh = _spawn_background([sys.executable, "-u", str(REPO / "zed_node" / "app.py")], zed_log)
                spawned.append(("zed_node", proc, fh))
                _wait_for_zed_node(proc, zed_log, timeout=args.timeout)
                zed_up = True

            cam_spec = resolve_camera_spec(args.camera, sim=args.sim, zed_node_up=zed_up)

            # 4. Launch perception_node if not already registered on the bus.
            required_services: list[str] = []
            if SERVICE_SCAN_OBJECTS not in services:
                p_log = log_dir / "perception_node.log"
                p_cmd = [
                    sys.executable, "-u", str(REPO / "scripts" / "perception_node.py"),
                    "--camera", cam_spec, "--bus", args.bus_addr, "--scan-on-start",
                ]
                if args.sim and not args.hands:
                    p_cmd.append("--no-hands")
                if args.headless or not has_gui_display():
                    p_cmd.append("--headless")
                print(f"[launch_demo] Starting perception_node (--camera {cam_spec})...")
                proc, fh = _spawn_background(p_cmd, p_log)
                spawned.append(("perception_node", proc, fh))
                wait_specs.append(("perception_node", proc, p_log))
            else:
                print("[launch_demo] perception_node already registered on bus.")
            required_services.append(SERVICE_SCAN_OBJECTS)

            # 5. Launch gripper_node if needed and not already registered.
            if not args.no_gripper:
                if SERVICE_GRIPPER_CMD not in services:
                    g_log = log_dir / "gripper_node.log"
                    g_cmd = [
                        sys.executable, "-u", str(REPO / "scripts" / "gripper_node.py"),
                        "--bus", args.bus_addr,
                    ]
                    if args.sim and not args.real_gripper:
                        g_cmd.append("--sim")
                    else:
                        g_cmd.extend(["--name", args.gripper_name])
                    print("[launch_demo] Starting gripper_node...")
                    proc, fh = _spawn_background(g_cmd, g_log)
                    spawned.append(("gripper_node", proc, fh))
                    wait_specs.append(("gripper_node", proc, g_log))
                else:
                    print("[launch_demo] gripper_node already registered on bus.")
                required_services.append(SERVICE_GRIPPER_CMD)

            # 6. Wait for all required nodes to register on the bus.
            print("[launch_demo] Waiting for bus services...")
            wait_for_bus_services(bus, required_services, wait_specs, timeout=args.timeout)

            if not args.no_gripper:
                g_state = bus.get_latest(TOPIC_GRIPPER_STATE) or {}
                if not g_state.get("connected", False):
                    # Give BLE a brief window to finish initial connect if it just registered.
                    deadline = time.monotonic() + 8.0
                    while time.monotonic() < deadline:
                        g_state = bus.get_latest(TOPIC_GRIPPER_STATE) or {}
                        if g_state.get("connected", False):
                            break
                        time.sleep(0.25)
                if g_state.get("connected", False):
                    print(f"[launch_demo] Gripper connected ({g_state.get('name', args.gripper_name)}).")
                else:
                    print(
                        "[launch_demo] WARNING: gripper_node is online but BLE gripper is not connected yet.\n"
                        "  If stuck on Linux BlueZ, run: bluetoothctl disconnect EA:3D:94:4F:E4:13"
                    )
        finally:
            bus.close()

        if args.nodes_only:
            print("[launch_demo] Stack ready (--nodes-only).")
            return 0

        # 7. Run table_demo in the foreground attached to the warm bus nodes.
        if args.sim and not args.hands and not args.watch and not args.dry_run:
            print(
                "[launch_demo] Tip: SIM runs with --no-hands by default; trigger gestures from the Web UI "
                "(👍 UP / CLICK: POINT), pass --hands to use webcam, or run `uv run python scripts/gesture_inject.py`."
            )
        demo_cmd = [sys.executable, "-u", "-m", "tasks.table_demo", *build_table_demo_args(args)]
        print(f"[launch_demo] Launching: {' '.join(demo_cmd)}")
        rc = subprocess.call(demo_cmd, cwd=str(REPO))
        return int(rc)
    except KeyboardInterrupt:
        print("\n[launch_demo] Interrupted.")
        return 130
    finally:
        _terminate_children(spawned)


if __name__ == "__main__":
    raise SystemExit(main())
