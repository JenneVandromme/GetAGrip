#!/usr/bin/env python3
"""Flight-recorder CLI for the GetAGrip IPC bus (`127.0.0.1:7667`).

Records every Pub/Sub topic and RPC trace to a crash-safe JSONL file in `logs/sessions/` and
prints a Markdown mission report on Ctrl+C.

Examples:
    uv run python scripts/bus_record.py
    uv run python scripts/bus_record.py --out logs/sessions/judge_run_1.jsonl
    uv run python scripts/bus_record.py --topic "task/*|vision/*" --duration 30
"""

from __future__ import annotations

try:
    import _common  # noqa: F401
except ImportError:
    from scripts import _common  # noqa: F401

import argparse
from pathlib import Path
import time

from ipc.recorder import BusRecorder, format_session_report, load_session


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bus", default=None, help="bus address host:port (default 127.0.0.1:7667)")
    p.add_argument("--out", type=Path, default=None, help="output .jsonl path (default logs/sessions/bus_<ts>.jsonl)")
    p.add_argument("--topic", default="*", help="topic glob pattern to record (default '*')")
    p.add_argument("--duration", type=float, default=0.0, help="optional auto-stop duration in seconds (0 = until Ctrl+C)")
    p.add_argument("--no-summary", action="store_true", help="skip printing the mission summary on exit")
    args = p.parse_args()

    with BusRecorder(args.out, bus_addr=args.bus, pattern=args.topic) as rec:
        print(f"Recording IPC bus ({args.topic!r}) -> {rec.out_path}", flush=True)
        print("Press Ctrl+C to stop and print the session report.", flush=True)
        t_start = time.monotonic()
        last_print = 0.0
        try:
            while True:
                now = time.monotonic()
                if args.duration > 0 and (now - t_start) >= args.duration:
                    break
                if now - last_print >= 5.0:
                    st = rec.stats()
                    print(
                        f"  [rec {st['elapsed_s']:5.1f}s] {st['events']} events ({st['size_bytes'] / 1024:.1f} KiB)",
                        flush=True,
                    )
                    last_print = now
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        out_path = rec.out_path
        final_stats = rec.stats()

    print(f"\nSaved {final_stats['events']} event(s) -> {out_path}")
    if not args.no_summary and final_stats["events"] > 0:
        meta, events = load_session(out_path)
        print()
        print(format_session_report(meta, events))


if __name__ == "__main__":
    main()
