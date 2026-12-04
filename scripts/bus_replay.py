#!/usr/bin/env python3
"""Replay a recorded IPC bus session or print its Mission Telemetry Report.

Examples:
    uv run python scripts/bus_replay.py logs/sessions/bus_20261204_093000.jsonl --summary
    uv run python scripts/bus_replay.py logs/sessions/bus_20261204_093000.jsonl --speed 2.0
    uv run python scripts/bus_replay.py --demo --speed 1.5 --loop     # drive the 3D UI offline!
"""

from __future__ import annotations

try:
    import _common  # noqa: F401
except ImportError:
    from scripts import _common  # noqa: F401

import argparse
from pathlib import Path
import threading

from ipc.bus import connect_bus
from ipc.recorder import (
    build_synthetic_demo_events,
    format_session_report,
    load_session,
    replay_session,
    save_session,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", nargs="?", type=Path, default=None, help="path to recorded .jsonl session")
    p.add_argument("--demo", action="store_true", help="use built-in 5-Act Barista synthetic telemetry session")
    p.add_argument("--save-demo", type=Path, default=None, help="write synthetic demo session to this .jsonl path")
    p.add_argument("--summary", action="store_true", help="print Markdown mission summary report and exit")
    p.add_argument("--report-out", type=Path, default=None, help="write Markdown report to file")
    p.add_argument("--bus", default=None, help="bus address host:port (default 127.0.0.1:7667)")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier (default 1.0)")
    p.add_argument("--topic", default="*", help="topic glob filter during replay (default '*')")
    p.add_argument("--loop", action="store_true", help="loop playback continuously until Ctrl+C")
    p.add_argument("--verbose", action="store_true", help="print each replayed event")
    args = p.parse_args()

    if args.demo or args.save_demo is not None:
        meta, events = build_synthetic_demo_events()
        if args.save_demo is not None:
            save_session(args.save_demo, meta, events)
            print(f"Saved synthetic demo session ({len(events)} events) -> {args.save_demo}")
            if not args.demo and not args.summary and args.report_out is None:
                return
    elif args.session is not None:
        meta, events = load_session(args.session)
    else:
        p.error("Provide a session .jsonl path or pass --demo.")

    if args.summary or args.report_out is not None:
        report = format_session_report(meta, events)
        if args.report_out is not None:
            args.report_out.parent.mkdir(parents=True, exist_ok=True)
            args.report_out.write_text(report, encoding="utf-8")
            print(f"Wrote report -> {args.report_out}")
        if args.summary:
            print(report)
            return

    stop = threading.Event()
    on_ev = (lambda ev: print(f"  [t={ev.get('dt', 0.0):6.2f}s] {ev['topic']}", flush=True)) if args.verbose else None

    with connect_bus(args.bus, name="bus_replayer") as bus:
        run_idx = 0
        try:
            while True:
                run_idx += 1
                print(
                    f"Replaying {len(events)} events (pass #{run_idx}, speed={args.speed:.2f}x, filter={args.topic!r})...",
                    flush=True,
                )
                sent = replay_session(
                    events,
                    bus,
                    speed=args.speed,
                    topic_filter=args.topic,
                    on_event=on_ev,
                    stop_event=stop,
                )
                print(f"Pass #{run_idx} complete ({sent} events published).", flush=True)
                if not args.loop or stop.is_set():
                    break
        except KeyboardInterrupt:
            stop.set()
            print("\nReplay stopped.")


if __name__ == "__main__":
    main()
