"""Tests for ipc.recorder (BusRecorder, load_session, summarize_session, replay_session, synthetic demo)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from ipc.bus import BusServer, connect_bus
from ipc.recorder import (
    BusRecorder,
    build_synthetic_demo_events,
    format_session_report,
    load_session,
    replay_session,
    save_session,
    summarize_session,
)


def _start_ephemeral_bus() -> tuple[BusServer, str]:
    srv = BusServer("127.0.0.1", 0)
    srv.start()
    return srv, f"127.0.0.1:{srv.port}"


def test_record_summarize_and_replay_roundtrip(tmp_path: Path):
    srv, addr = _start_ephemeral_bus()
    try:
        log_path = tmp_path / "trial.jsonl"
        with connect_bus(addr, name="pub", auto_start=False) as pub:
            # Latch one initial value before recorder attaches
            pub.publish("task/state", {"phase": "wait_start", "detail": "ready"})
            time.sleep(0.05)

            with BusRecorder(log_path, bus_addr=addr, pattern="*", snapshot_latched=True) as rec:
                time.sleep(0.05)
                pub.publish("vision/gestures", {"pose": "thumbs_up", "xy": None})
                pub.publish("task/state", {"phase": "set_table", "detail": "paper_plate"})
                pub.publish("vision/objects", {"objects": [{"label": "paper_plate", "xy": [0.05, -0.45]}]})
                pub.publish("gripper/state", {"left": 0.0, "right": 0.0, "grasped": False})
                pub.publish("gripper/state", {"left": 85.0, "right": 85.0, "grasped": True})
                pub.publish("gripper/state", {"left": 0.0, "right": 0.0, "grasped": False})
                pub.publish("task/state", {"phase": "done", "detail": "ok"})
                time.sleep(0.15)
                st = rec.stats()
                assert st["events"] >= 7

        meta, events = load_session(log_path)
        assert meta["_meta"] == "getagrip_bus_log"
        assert len(events) >= 7

        summary = summarize_session(events)
        assert summary["objects_seen"] == ["paper_plate"]
        assert [p["phase"] for p in summary["phases"]] == ["wait_start", "set_table", "done"]
        assert len(summary["gestures"]) == 1 and summary["gestures"][0]["pose"] == "thumbs_up"
        assert summary["gripper"]["transitions"] >= 2
        assert summary["gripper"]["grasped_events"] == 1

        report = format_session_report(meta, events)
        assert "Phase Timeline" in report and "paper_plate" in report

        # Replay back onto the bus and verify subscriber receives replayed topics
        received: list[tuple[str, object]] = []
        done_ev = threading.Event()
        with connect_bus(addr, name="sub", auto_start=False) as sub, connect_bus(addr, name="rep", auto_start=False) as rep:
            sub.subscribe("task/state", lambda t, d, _e: (received.append((t, d)), done_ev.set() if d.get("phase") == "done" else None))
            time.sleep(0.05)
            sent = replay_session(events, rep, speed=50.0, topic_filter="task/*")
            assert sent >= 3
            assert done_ev.wait(timeout=2.0)
            assert any(d.get("phase") == "done" for _, d in received)
    finally:
        srv.close()


def test_load_session_tolerates_truncated_tail(tmp_path: Path):
    meta, events = build_synthetic_demo_events(duration_scale=0.1)
    p = save_session(tmp_path / "demo.jsonl", meta, events)
    # Append simulated crash-truncated line
    with p.open("a", encoding="utf-8") as fp:
        fp.write('{"ts": 123.0, "topic": "broken')

    meta2, events2 = load_session(p)
    assert meta2.get("synthetic") is True
    assert len(events2) == len(events)
    summary = summarize_session(events2)
    assert "cap_cup" in [ph["phase"] for ph in summary["phases"]]
    assert "lid" in summary["objects_seen"]
    assert summary["gripper"]["grasped_events"] == 5
