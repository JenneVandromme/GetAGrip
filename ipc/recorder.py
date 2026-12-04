"""IPC Bus Blackbox Flight Recorder, Mission Telemetry Analyzer, and Live Replayer.

Captures every Pub/Sub message (and `$rpc/*` spy trace) flowing across the GetAGrip IPC bus
(`ipc/bus.py`, `127.0.0.1:7667`) to newline-delimited JSON (`.jsonl`) logs with microsecond
relative timestamps, then lets you:

  1. Inspect any run offline (`summarize_session` / `format_session_report`) — exact phase
     timings (`wait_start`, `scan_table`, `set_table`, `cap_cup`, `interactive`, `cleanup`),
     gesture triggers, gripper cycles, and object tracking counts.
  2. Replay any recorded run back onto the live IPC bus at arbitrary speed (`replay_session`)
     to drive the 3D Web Cockpit (`ui/server.py`), Bus Monitor, or downstream subscribers
     offline during debugging or pitch demos.
  3. Generate a realistic synthetic 5-Act Barista telemetry session (`build_synthetic_demo_events`)
     for instant hardware-free cockpit testing and judge rehearsals.

Stdlib only — zero extra runtime dependencies, 100% offline.
"""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

from ipc.bus import Bus, connect_bus


def _default_log_path(log_dir: Path | str = "logs/sessions") -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    return Path(log_dir) / f"bus_{ts}.jsonl"


class BusRecorder:
    """Subscribe to the IPC bus and write every event to a crash-safe JSONL blackbox log."""

    def __init__(
        self,
        out_path: str | Path | None = None,
        *,
        bus: Bus | None = None,
        bus_addr: str | None = None,
        pattern: str = "*",
        snapshot_latched: bool = True,
        flush_every: int = 1,
    ) -> None:
        self.out_path = Path(out_path) if out_path is not None else _default_log_path()
        self._external_bus = bus
        self._bus_addr = bus_addr
        self.pattern = pattern
        self.snapshot_latched = snapshot_latched
        self.flush_every = max(1, int(flush_every))

        self._bus: Bus | None = None
        self._fp = None
        self._lock = threading.Lock()
        self._t0: float | None = None
        self._count = 0
        self._topic_counts: dict[str, int] = {}
        self._closed = False

    def start(self) -> "BusRecorder":
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._bus = self._external_bus or connect_bus(self._bus_addr, name="bus_recorder")
        self._t0 = time.monotonic()
        self._fp = self.out_path.open("a", encoding="utf-8")

        meta = {
            "_meta": "getagrip_bus_log",
            "version": 1,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "host": self._bus.host,
            "port": self._bus.port,
            "pattern": self.pattern,
        }
        self._write_raw(meta, count_event=False)

        if self.snapshot_latched:
            try:
                info = self._bus.info()
                for topic in sorted(info.get("topics", {})):
                    if self.pattern == "*" or fnmatch.fnmatchcase(topic, self.pattern):
                        val = self._bus.get_latest(topic)
                        if val is not None:
                            self._record_event(topic, val, {"ts": time.time(), "src": "latched", "latched": True})
            except Exception:
                pass

        self._bus.subscribe(self.pattern, self._record_event)
        return self

    def _write_raw(self, obj: dict[str, Any], *, count_event: bool = True, topic: str | None = None) -> None:
        line = json.dumps(obj, separators=(",", ":"), default=str) + "\n"
        with self._lock:
            if self._fp is None or self._closed:
                return
            self._fp.write(line)
            if count_event:
                self._count += 1
                if topic:
                    self._topic_counts[topic] = self._topic_counts.get(topic, 0) + 1
            if self._count % self.flush_every == 0 or not count_event:
                self._fp.flush()

    def _record_event(self, topic: str, data: Any, env: dict[str, Any]) -> None:
        now_mono = time.monotonic()
        t0 = self._t0 if self._t0 is not None else now_mono
        rec = {
            "ts": float(env.get("ts") or time.time()),
            "dt": round(now_mono - t0, 4),
            "topic": topic,
            "src": str(env.get("src") or "?"),
            "data": data,
        }
        if env.get("latched"):
            rec["latched"] = True
        self._write_raw(rec, count_event=True, topic=topic)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            elapsed = 0.0 if self._t0 is None else max(0.0, time.monotonic() - self._t0)
            size_bytes = self.out_path.stat().st_size if self.out_path.exists() else 0
            return {
                "path": str(self.out_path),
                "events": self._count,
                "elapsed_s": round(elapsed, 2),
                "size_bytes": size_bytes,
                "topics": dict(sorted(self._topic_counts.items())),
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._fp is not None:
                try:
                    self._fp.flush()
                    self._fp.close()
                except Exception:
                    pass
                self._fp = None
        if self._external_bus is None and self._bus is not None:
            try:
                self._bus.close()
            except Exception:
                pass
            self._bus = None

    def __enter__(self) -> "BusRecorder":
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.close()


def load_session(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load a `.jsonl` session log into `(meta, events)`, tolerating a truncated final line."""
    meta: dict[str, Any] = {}
    events: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fp:
        for raw in fp:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            if obj.get("_meta") == "getagrip_bus_log":
                meta = obj
            elif "topic" in obj:
                events.append(obj)
    return meta, events


def summarize_session(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute phase timings, gesture triggers, gripper metrics, and topic stats from recorded events."""
    if not events:
        return {
            "total_events": 0,
            "duration_s": 0.0,
            "topics": {},
            "rpc_calls": {},
            "phases": [],
            "gestures": [],
            "objects_seen": [],
            "gripper": {"samples": 0, "transitions": 0, "grasped_events": 0, "min_pos": None, "max_pos": None},
        }

    dts = [float(e.get("dt", 0.0)) for e in events]
    duration_s = max(0.0, max(dts) - min(dts))

    topic_counts: dict[str, int] = {}
    rpc_calls: dict[str, int] = {}
    phases: list[dict[str, Any]] = []
    gestures: list[dict[str, Any]] = []
    objects_seen: set[str] = set()

    gripper_samples = 0
    gripper_transitions = 0
    grasped_events = 0
    last_closed: bool | None = None
    last_grasped: bool | None = None
    min_pos: float | None = None
    max_pos: float | None = None

    for ev in events:
        topic = str(ev.get("topic") or "")
        dt = float(ev.get("dt", 0.0))
        data = ev.get("data")
        topic_counts[topic] = topic_counts.get(topic, 0) + 1

        if topic.startswith("$rpc/call/"):
            svc = topic[len("$rpc/call/"):]
            rpc_calls[svc] = rpc_calls.get(svc, 0) + 1

        elif topic == "task/state" and isinstance(data, dict):
            phase = str(data.get("phase") or data.get("state") or "unknown")
            detail = str(data.get("detail") or data.get("item") or "")
            if not phases or phases[-1]["phase"] != phase:
                if phases:
                    phases[-1]["end_dt"] = dt
                    phases[-1]["duration_s"] = round(max(0.0, dt - phases[-1]["start_dt"]), 3)
                phases.append({"phase": phase, "start_dt": dt, "end_dt": dt, "duration_s": 0.0, "detail": detail})
            else:
                phases[-1]["end_dt"] = dt
                phases[-1]["duration_s"] = round(max(0.0, dt - phases[-1]["start_dt"]), 3)
                if detail:
                    phases[-1]["detail"] = detail

        elif topic == "vision/gestures" and isinstance(data, dict):
            pose = str(data.get("pose") or "")
            if pose:
                gestures.append({"dt": round(dt, 3), "pose": pose, "xy": data.get("xy")})

        elif topic == "vision/objects" and isinstance(data, dict):
            for obj in data.get("objects", []) or []:
                if isinstance(obj, dict) and obj.get("label"):
                    objects_seen.add(str(obj["label"]))

        elif topic == "gripper/state" and isinstance(data, dict):
            gripper_samples += 1
            left = data.get("left")
            right = data.get("right")
            vals = [float(v) for v in (left, right) if isinstance(v, (int, float))]
            if vals:
                avg = sum(vals) / len(vals)
                min_pos = avg if min_pos is None else min(min_pos, avg)
                max_pos = avg if max_pos is None else max(max_pos, avg)
                closed = avg >= 50.0
                if last_closed is not None and closed != last_closed:
                    gripper_transitions += 1
                last_closed = closed
            grasped = data.get("grasped")
            if isinstance(grasped, bool):
                if grasped and not last_grasped:
                    grasped_events += 1
                last_grasped = grasped

    if phases:
        end_all = max(dts)
        phases[-1]["end_dt"] = end_all
        phases[-1]["duration_s"] = round(max(0.0, end_all - phases[-1]["start_dt"]), 3)

    return {
        "total_events": len(events),
        "duration_s": round(duration_s, 3),
        "topics": dict(sorted(topic_counts.items())),
        "rpc_calls": dict(sorted(rpc_calls.items())),
        "phases": phases,
        "gestures": gestures,
        "objects_seen": sorted(objects_seen),
        "gripper": {
            "samples": gripper_samples,
            "transitions": gripper_transitions,
            "grasped_events": grasped_events,
            "min_pos": None if min_pos is None else round(min_pos, 1),
            "max_pos": None if max_pos is None else round(max_pos, 1),
        },
    }


def format_session_report(meta: dict[str, Any], events: list[dict[str, Any]]) -> str:
    """Format a Markdown + ASCII mission summary report for a recorded IPC bus session."""
    s = summarize_session(events)
    lines = [
        "# GetAGrip IPC Flight-Recorder Report",
        "",
        f"- **Created**: `{meta.get('created', 'unknown')}`",
        f"- **Duration**: `{s['duration_s']:.2f} s` across `{s['total_events']}` bus events",
        f"- **Objects Seen**: `{', '.join(s['objects_seen']) or '(none)'}`",
        f"- **Gripper**: `{s['gripper']['samples']}` telemetry frames, "
        f"`{s['gripper']['transitions']}` open/close transitions, "
        f"`{s['gripper']['grasped_events']}` grasped detections"
        + (
            f" (range `{s['gripper']['min_pos']}%..{s['gripper']['max_pos']}%`)"
            if s["gripper"]["min_pos"] is not None
            else ""
        ),
        "",
    ]
    if s["phases"]:
        lines += [
            "## Phase Timeline",
            "",
            "| Phase | Start [s] | Duration [s] | Last Detail |",
            "|---|---:|---:|---|",
        ]
        for ph in s["phases"]:
            lines.append(
                f"| `{ph['phase']}` | {ph['start_dt']:.2f} | {ph['duration_s']:.2f} | {ph['detail'] or '-'} |"
            )
        lines.append("")

    if s["gestures"]:
        lines += [
            "## Gesture Triggers",
            "",
            "| Time [s] | Gesture | XY |",
            "|---:|---|---|",
        ]
        for g in s["gestures"]:
            lines.append(f"| {g['dt']:.2f} | `{g['pose']}` | `{g['xy']}` |")
        lines.append("")

    lines += [
        "## Topic Counts",
        "",
        "| Topic | Messages |",
        "|---|---:|",
    ]
    for topic, count in s["topics"].items():
        lines.append(f"| `{topic}` | {count} |")
    return "\n".join(lines) + "\n"


def replay_session(
    events: list[dict[str, Any]],
    bus: Bus,
    *,
    speed: float = 1.0,
    topic_filter: str = "*",
    skip_rpc: bool = True,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    """Replay recorded events back onto `bus` preserving relative timing scaled by `speed`."""
    if speed <= 0:
        raise ValueError(f"speed must be > 0, got {speed}")

    selected = []
    for ev in events:
        topic = str(ev.get("topic") or "")
        if not topic:
            continue
        if skip_rpc and topic.startswith("$rpc/"):
            continue
        if topic_filter != "*" and not fnmatch.fnmatchcase(topic, topic_filter):
            continue
        selected.append(ev)

    if not selected:
        return 0

    dt0 = float(selected[0].get("dt", 0.0))
    t_wall0 = time.monotonic()
    sent = 0

    for ev in selected:
        if stop_event is not None and stop_event.is_set():
            break
        target_offset = max(0.0, (float(ev.get("dt", dt0)) - dt0) / speed)
        while True:
            rem = (t_wall0 + target_offset) - time.monotonic()
            if rem <= 0:
                break
            if stop_event is not None:
                if stop_event.wait(min(rem, 0.05)):
                    return sent
            else:
                time.sleep(min(rem, 0.05))
        bus.publish(str(ev["topic"]), ev.get("data"))
        sent += 1
        if on_event is not None:
            on_event(ev)
    return sent


def build_synthetic_demo_events(duration_scale: float = 1.0) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Generate a realistic 5-Act Barista Showreel telemetry stream for offline UI/cockpit demos."""
    s = max(0.05, float(duration_scale))
    t0 = time.time()
    meta = {
        "_meta": "getagrip_bus_log",
        "version": 1,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": "127.0.0.1",
        "port": 7667,
        "pattern": "*",
        "synthetic": True,
    }
    raw: list[tuple[float, str, str, dict[str, Any]]] = [
        (0.0, "task/state", "demo_showreel", {"phase": "wait_start", "detail": "Waiting for thumbs_up"}),
        (0.1, "task/prompt", "demo_showreel", {"text": "Show THUMBS UP to start the Barista Showreel"}),
        (0.2, "gripper/state", "gripper_node", {"left": 0.0, "right": 0.0, "connected": True, "grasped": False, "tof_mm": 120.0, "pressure_v": 0.05}),
        (1.2, "vision/gestures", "perception_node", {"pose": "thumbs_up", "xy": None}),
        (1.4, "task/state", "demo_showreel", {"phase": "scan_table", "detail": "Scanning table with ZED 2i + YOLOE"}),
        (2.0, "vision/objects", "perception_node", {
            "objects": [
                {"label": "onderleggertje", "xy": [-0.22, -0.36], "height": 0.002, "yaw": 0.0},
                {"label": "paper_plate", "xy": [-0.21, -0.56], "height": 0.018, "yaw": 0.0},
                {"label": "paper_napkin", "xy": [0.26, -0.30], "height": 0.004, "yaw": 0.4},
                {"label": "coffee_cup", "xy": [0.28, -0.52], "height": 0.110, "yaw": 0.0},
                {"label": "lid", "xy": [0.05, -0.32], "height": 0.012, "yaw": 0.0},
            ]
        }),
        (2.4, "task/state", "demo_showreel", {"phase": "set_table", "detail": "Placing onderleggertje"}),
        (3.2, "gripper/state", "gripper_node", {"left": 88.0, "right": 88.0, "connected": True, "grasped": True, "tof_mm": 22.0, "pressure_v": 1.15}),
        (4.4, "gripper/state", "gripper_node", {"left": 0.0, "right": 0.0, "connected": True, "grasped": False, "tof_mm": 115.0, "pressure_v": 0.06}),
        (4.8, "task/state", "demo_showreel", {"phase": "set_table", "detail": "Placing paper_plate on doily"}),
        (5.6, "gripper/state", "gripper_node", {"left": 84.0, "right": 84.0, "connected": True, "grasped": True, "tof_mm": 19.0, "pressure_v": 1.38}),
        (6.8, "gripper/state", "gripper_node", {"left": 0.0, "right": 0.0, "connected": True, "grasped": False, "tof_mm": 118.0, "pressure_v": 0.04}),
        (7.2, "task/state", "demo_showreel", {"phase": "set_table", "detail": "Placing coffee_cup"}),
        (8.0, "gripper/state", "gripper_node", {"left": 48.0, "right": 48.0, "connected": True, "grasped": True, "tof_mm": 14.0, "pressure_v": 1.62}),
        (9.2, "gripper/state", "gripper_node", {"left": 0.0, "right": 0.0, "connected": True, "grasped": False, "tof_mm": 112.0, "pressure_v": 0.05}),
        (9.6, "task/state", "demo_showreel", {"phase": "cap_cup", "detail": "Capping coffee_cup with lid + tap seal"}),
        (10.3, "gripper/state", "gripper_node", {"left": 62.0, "right": 62.0, "connected": True, "grasped": True, "tof_mm": 16.0, "pressure_v": 1.05}),
        (11.4, "gripper/state", "gripper_node", {"left": 0.0, "right": 0.0, "connected": True, "grasped": False, "tof_mm": 98.0, "pressure_v": 0.08}),
        (12.0, "task/state", "demo_showreel", {"phase": "interactive", "detail": "Point at objects or wave to clean up"}),
        (12.2, "task/prompt", "demo_showreel", {"text": "INTERACTIVE: Point to move, or THUMBS DOWN to clean up"}),
        (13.2, "vision/gestures", "perception_node", {"pose": "thumbs_down", "xy": None}),
        (13.6, "task/state", "demo_showreel", {"phase": "cleanup", "detail": "Clearing table to discard zone"}),
        (14.5, "gripper/state", "gripper_node", {"left": 85.0, "right": 85.0, "connected": True, "grasped": True, "tof_mm": 21.0, "pressure_v": 1.25}),
        (15.6, "gripper/state", "gripper_node", {"left": 0.0, "right": 0.0, "connected": True, "grasped": False, "tof_mm": 122.0, "pressure_v": 0.04}),
        (16.2, "task/state", "demo_showreel", {"phase": "done", "detail": "Showreel complete!"}),
        (16.3, "task/prompt", "demo_showreel", {"text": "Barista Showreel complete!"}),
    ]
    events = [
        {"ts": t0 + dt * s, "dt": round(dt * s, 4), "topic": topic, "src": src, "data": data}
        for dt, topic, src, data in raw
    ]
    return meta, events


def save_session(path: str | Path, meta: dict[str, Any], events: list[dict[str, Any]]) -> Path:
    """Write `(meta, events)` to a `.jsonl` file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fp:
        if meta:
            fp.write(json.dumps(meta, separators=(",", ":"), default=str) + "\n")
        for ev in events:
            fp.write(json.dumps(ev, separators=(",", ":"), default=str) + "\n")
    return out
