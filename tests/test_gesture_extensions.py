"""Tests for extended gestures (peace/fist), GestureFlow vision sync + timeout countdown, and gesture_inject."""

from __future__ import annotations

import threading
import time

from ipc.bus import BusServer, connect_bus
from scripts.gesture_inject import build_gesture_payload, publish_gesture
from tasks.gesture_flow import GestureFlow
from tests.test_gestures import held, make_hand
from vision.gestures import PoseHold, classify_pose


def test_extended_gestures_opt_in_without_breaking_defaults():
    peace = make_hand(ext=(5, 9), thumb="in")
    fist = make_hand(ext=(), thumb="in")

    # Default mode remains 100% backward compatible with test_gestures.py
    assert classify_pose(peace) is None
    assert classify_pose(fist) is None

    # Extended mode unlocks peace and fist without affecting base poses
    assert classify_pose(peace, extended=True) == "peace"
    assert classify_pose(fist, extended=True) == "fist"
    assert classify_pose(make_hand(ext=(5, 9, 13, 17)), extended=True) == "open_palm"
    assert classify_pose(make_hand(rot_deg=90), extended=True) == "thumbs_up"
    assert classify_pose(make_hand(rot_deg=-90), extended=True) == "thumbs_down"
    assert classify_pose(make_hand(ext=(5,), thumb="in"), extended=True) == "point"

    h = PoseHold(hold_time=0.2, extended=True)
    assert held(h, peace, 0.0, 0.5) == ["peace"]


def test_gesture_flow_peace_fist_vision_sync_and_timeout():
    flow = GestureFlow(listen_timeout=4.0)
    assert flow.timeout_remaining(0.0) is None

    # Vision sync flips table_set automatically
    assert flow.sync_from_objects(["coffee_cup"]) is False
    assert flow.suggestion == "set the table"
    assert flow.sync_from_objects(["paper_plate", "coffee_cup"]) is True
    assert flow.suggestion == "clear the table"

    # Wake with open_palm -> listening with countdown
    hold = PoseHold(hold_time=0.1, extended=True)
    ev_wake = None
    for i in range(6):
        ev_wake = hold.update([make_hand(ext=(5, 9, 13, 17))], i * 0.03) or ev_wake
    assert flow.update(ev_wake, 1.0) == [("nod",)]
    assert flow.state == "listening"
    assert abs(flow.timeout_remaining(2.5) - 2.5) < 1e-6

    # Peace triggers cap_cup
    hold2 = PoseHold(hold_time=0.1, extended=True)
    ev_peace = None
    for i in range(6):
        ev_peace = hold2.update([make_hand(ext=(5, 9), thumb="in")], i * 0.03) or ev_peace
    assert flow.update(ev_peace, 2.6) == [("cap_cup",)]
    assert flow.state == "busy"
    flow.done(3.0)
    assert flow.state == "idle"

    # Wake again -> fist triggers handshake
    assert flow.update(ev_wake, 4.0) == [("nod",)]
    hold3 = PoseHold(hold_time=0.1, extended=True)
    ev_fist = None
    for i in range(6):
        ev_fist = hold3.update([make_hand(ext=(), thumb="in")], i * 0.03) or ev_fist
    assert flow.update(ev_fist, 4.5) == [("handshake",)]
    assert flow.state == "busy"


def test_gesture_inject_publishes_to_ipc_bus():
    srv = BusServer("127.0.0.1", 0)
    srv.start()
    addr = f"127.0.0.1:{srv.port}"
    try:
        got: list[dict] = []
        done = threading.Event()
        with connect_bus(addr, name="sub", auto_start=False) as sub, connect_bus(addr, name="inj", auto_start=False) as inj:
            sub.subscribe("vision/gestures", lambda d: (got.append(d), done.set()))
            time.sleep(0.05)
            payload = publish_gesture(inj, "point", (0.14, -0.44))
            assert payload["xy"] == [0.14, -0.44]
            assert done.wait(timeout=2.0)
            assert got[0]["pose"] == "point" and got[0]["xy"] == [0.14, -0.44]
        assert build_gesture_payload("peace")["pose"] == "peace"
    finally:
        srv.close()
