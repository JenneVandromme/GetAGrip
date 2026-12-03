#!/usr/bin/env python3
"""Live IPC bus monitor (`lcm-spy` / `ros2 topic echo` equivalent for GetAGrip).

Examples:
    uv run python scripts/bus_monitor.py                    # watch all topics + RPC calls
    uv run python scripts/bus_monitor.py --topic "vision/*" # watch only vision topics
    uv run python scripts/bus_monitor.py --status           # print active nodes, services, and latched topics
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import _common  # noqa: F401
from ipc.bus import connect_bus


def _compact(data: Any, max_len: int = 120) -> str:
    s = json.dumps(data, separators=(",", ": "))
    return s if len(s) <= max_len else (s[: max_len - 3] + "...")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bus", default=None, help="bus address host:port (default 127.0.0.1:7667)")
    p.add_argument("--topic", default="*", help="topic pattern to subscribe to (default '*')")
    p.add_argument("--status", action="store_true", help="print bus status + latched values and exit")
    p.add_argument("--full", action="store_true", help="print full JSON payloads without truncation")
    args = p.parse_args()

    with connect_bus(args.bus, name="bus_monitor") as bus:
        info = bus.info()
        print(f"=== GetAGrip IPC Bus ({bus.host}:{bus.port}) ===")
        print(f"  Connected nodes : {', '.join(info['clients']) or '(none)'}")
        print(f"  Active services : {', '.join(f'{k} -> {v}' for k, v in info['services'].items()) or '(none)'}")
        print(f"  Latched topics  : {', '.join(info['topics'].keys()) or '(none)'}")

        if args.status:
            if info["topics"]:
                print("\n--- Latest Latched Values ---")
                for t in sorted(info["topics"]):
                    val = bus.get_latest(t)
                    text = json.dumps(val, separators=(",", ": ")) if args.full else _compact(val, 140)
                    print(f"  {t:24s} = {text}")
            return

        print(f"\nStreaming topic pattern {args.topic!r} (Ctrl+C to stop)...")

        def _on_msg(topic: str, data: Any, env: dict[str, Any]) -> None:
            ts = time.strftime("%H:%M:%S", time.localtime(float(env.get("ts") or time.time())))
            src = str(env.get("src") or "?")
            text = json.dumps(data, separators=(",", ": ")) if args.full else _compact(data, 120)
            print(f"[{ts}] {topic:24s} ({src}): {text}", flush=True)

        bus.subscribe(args.topic, _on_msg)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
