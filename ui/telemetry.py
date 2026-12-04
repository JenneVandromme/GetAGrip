"""Tiny UDP telemetry from robot scripts to the UI (stdlib only, best effort, never raises).

The UI starts scripts with GETAGRIP_TELEMETRY=127.0.0.1:<port>. Without that variable everything here
is a no-op, so scripts run exactly as before from the terminal.

    send({"fingers": {"left": 40, "right": 40}})       # one-shot
    stop = publish_fairino(sdk, "sim")                 # 30 Hz joints/TCP/status thread; stop() to end
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time

ENV = "GETAGRIP_TELEMETRY"
_sock = None


def _target():
    v = os.environ.get(ENV, "")
    host, _, port = v.rpartition(":")
    return (host, int(port)) if host and port.isdigit() else None


def send(msg: dict) -> None:
    global _sock
    tgt = _target()
    if tgt is None:
        return
    try:
        if _sock is None:
            _sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        msg.setdefault("t", time.time())
        _sock.sendto(json.dumps(msg).encode(), tgt)
    except Exception:
        pass


def publish_fairino(sdk, source: str, hz: float = 30.0):
    """Stream the arm's joints (deg), TCP and status from the SDK state stream. Returns stop()."""
    if _target() is None:
        return lambda: None
    stop = threading.Event()

    def loop():
        while not stop.wait(1.0 / hz):
            try:
                s = sdk.robot_state_pkg
                pkt = {"arm": {"source": source, "q": [float(v) for v in s.jt_cur_pos],
                               "tcp": [float(v) for v in s.tl_cur_pos], "mode": int(s.robot_mode),
                               "state": int(s.robot_state), "enabled": int(s.rbtEnableState),
                               "estop": int(s.EmergencyStop), "fault": [int(s.main_code), int(s.sub_code)]}}
                if hasattr(sdk, "sim_objects"):
                    pkt["objects"] = sdk.sim_objects
                send(pkt)
            except Exception:
                pass

    threading.Thread(target=loop, daemon=True, name="ui-telemetry").start()
    return stop.set
