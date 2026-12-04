"""Tests for the 1-command `scripts/launch_demo.py` launcher and UI stack helpers."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ipc.bus import Bus, BusServer
from scripts import launch_demo
from ui import programs as ui_programs
from ui import server as ui_server


def test_resolve_camera_spec():
    assert launch_demo.resolve_camera_spec("zed:192.168.58.10", sim=False, zed_node_up=True) == "zed:192.168.58.10"
    assert launch_demo.resolve_camera_spec(None, sim=True, zed_node_up=True) == "sim"
    assert launch_demo.resolve_camera_spec(None, sim=False, zed_node_up=True) == "zed:127.0.0.1"
    assert launch_demo.resolve_camera_spec(None, sim=False, zed_node_up=False) == "zed"


def test_is_zed_node_running_probes_http():
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        assert launch_demo.is_zed_node_running(f"http://127.0.0.1:{port}/health", timeout=0.5) is True
        assert launch_demo.is_zed_node_running("http://127.0.0.1:1/health", timeout=0.1) is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_wait_for_bus_services_succeeds_and_detects_early_exit(tmp_path):
    with BusServer(port=0) as srv:
        with Bus(srv.address, name="test-wait", auto_start=False) as bus:
            def _register_later():
                time.sleep(0.1)
                bus.register_service("vision/scan_objects", lambda _p: [])
                bus.register_service("gripper/cmd", lambda _p: {"ok": True})

            threading.Thread(target=_register_later, daemon=True).start()
            launch_demo.wait_for_bus_services(
                bus,
                ["vision/scan_objects", "gripper/cmd"],
                [],
                timeout=3.0,
                poll_interval=0.05,
            )

            # Dead child process fails fast with log tail instead of hanging until timeout
            import subprocess

            log_file = tmp_path / "dead.log"
            proc = subprocess.Popen(
                [sys.executable, "-c", "import sys; print('boom-err'); sys.exit(2)"],
                stdout=open(log_file, "w"),
                stderr=subprocess.STDOUT,
            )
            proc.wait(timeout=3.0)
            with pytest.raises(RuntimeError, match="boom-err"):
                launch_demo.wait_for_bus_services(
                    bus,
                    ["missing/svc"],
                    [("perception_node", proc, log_file)],
                    timeout=2.0,
                    poll_interval=0.05,
                )


def test_build_table_demo_args():
    ns = argparse.Namespace(
        bus_addr="127.0.0.1:7667",
        ip="192.168.58.2",
        gripper_name="MEGAGRIPPER",
        sim=True,
        viewer=False,
        hover_mm=20.0,
        speed=80,
        joint_speed=1.5,
        linear_speed=0.25,
        handshake=True,
        no_rescan=True,
        verify_rescan=False,
        watch=False,
        spawn_preset=True,
        no_gripper=False,
        real_gripper=False,
        yes=True,
        dry_run=False,
        listen_pose="none",
    )
    out = launch_demo.build_table_demo_args(ns)
    assert "--bus" in out
    assert "--sim" in out
    assert "--hover-mm" in out and "20.0" in out
    assert "--handshake" in out
    assert "--no-rescan" in out
    assert "--yes" in out
    assert "--listen-pose" in out and "none" in out


def test_ui_programs_and_stack_variant_lookup(monkeypatch):
    progs = {p["id"]: p for p in ui_programs.PROGRAMS}
    assert "launch_demo" in progs
    assert "zed_node" in progs
    assert "demo_showreel" in progs

    sim_idx = ui_server._find_variant_index("perception_node", "sim")
    assert "sim" in progs["perception_node"]["variants"][sim_idx]["args"]

    shared_idx = ui_server._find_variant_index("perception_node", "zed:127.0.0.1")
    assert "zed:127.0.0.1" in progs["perception_node"]["variants"][shared_idx]["args"]

    ui_st = ui_server._find_variant_index("perception_node", "zed")
    assert "zed" in progs["perception_node"]["variants"][ui_st]["args"]

    # Also ensure ui.server._launch_demo_stack respects mode=sim without needing live HTTP
    assert ui_server._find_variant_index("gripper_node", "--sim") == 1
    assert ui_server._find_variant_index("gripper_node", "MEGAGRIPPER") == 0
