"""Interactive bench characterization & live sensor monitor for MEGAGRIPPER (real BLE or --sim).

Run without moving fingers (read-only sensor monitor):
    uv run python scripts/gripper_bench.py --monitor --sim
    uv run python scripts/gripper_bench.py --monitor --name MEGAGRIPPER

Run latency + open/close/cup/release_wiggle characterization benchmark (asks 'yes' on real BLE):
    uv run python scripts/gripper_bench.py --bench --sim --cycles 5
    uv run python scripts/gripper_bench.py --bench --name MEGAGRIPPER --cycles 5 --plot
"""

from __future__ import annotations

try:
    import _common  # noqa: F401
except ImportError:
    from scripts import _common  # noqa: F401

import argparse
import csv
import statistics
import time
from pathlib import Path
from typing import Any

from robot.gripper_node import connect_gripper
from robot.halberd_gripper import DEFAULT_NAME

LOGS_DIR = _common.REPO_ROOT / "logs"


def _bar(val: float, lo: float, hi: float, width: int = 20) -> str:
    frac = max(0.0, min(1.0, (val - lo) / max(hi - lo, 1e-6)))
    n = int(round(frac * width))
    return "[" + "#" * n + "-" * (width - n) + "]"


def run_monitor(gripper: Any, duration_s: float = 0.0, hz: float = 10.0) -> list[dict[str, Any]]:
    """Stream live finger positions, ToF distance, pressure voltage, and grasp flag to terminal."""
    print("Monitoring gripper state & sensors (Ctrl+C to stop)...")
    t0 = time.monotonic()
    samples: list[dict[str, Any]] = []
    period = 1.0 / max(hz, 0.5)
    try:
        while True:
            t = time.monotonic() - t0
            if duration_s > 0 and t >= duration_s:
                break
            l_pct = float(gripper.left)
            r_pct = float(gripper.right)
            sensors = dict(getattr(gripper, "sensors", {}) or {})
            tof = sensors.get("tof", -1.0)
            pres = sensors.get("pressure", float("nan"))
            grasped = bool(gripper.is_grasped()) if hasattr(gripper, "is_grasped") else False
            row = {
                "t_s": round(t, 3),
                "left_pct": round(l_pct, 1),
                "right_pct": round(r_pct, 1),
                "tof_mm": round(float(tof), 1) if tof is not None else -1.0,
                "pressure_v": round(float(pres), 4) if pres == pres else None,
                "grasped": grasped,
            }
            samples.append(row)
            tof_txt = f"{tof:5.0f} mm" if (tof is not None and tof >= 0) else "  n/a  "
            pres_txt = f"{pres:5.3f} V {_bar(pres, 0.0, 3.6, 12)}" if (pres == pres) else "  n/a"
            g_txt = "GRASPED" if grasped else "open   "
            print(
                f"\rt={t:5.1f}s | L:{l_pct:5.1f}% R:{r_pct:5.1f}% | ToF:{tof_txt} | P:{pres_txt} | {g_txt}",
                end="",
                flush=True,
            )
            time.sleep(period)
    except KeyboardInterrupt:
        pass
    print()
    return samples


def run_benchmark(gripper: Any, cycles: int = 5, speed: float = 150.0) -> dict[str, Any]:
    """Measure round-trip latency and cycle timing across open, cup, closed, and release_wiggle."""
    gripper.set_speed(speed)
    records: list[dict[str, Any]] = []

    def _release_wiggle():
        if hasattr(gripper, "release_wiggle"):
            gripper.release_wiggle(wait=True)
        else:
            gripper.set_speed(400.0)
            gripper.set_right(10.0, wait=True)
            gripper.set_both(0.0, 0.0, wait=True)
            gripper.set_right(45.0, wait=True)
            gripper.set_right(0.0, wait=True)

    ops = [
        ("open", lambda: gripper.open(wait=True)),
        ("cup_50", lambda: gripper.set_both(50.0, 50.0, wait=True)),
        ("closed_100", lambda: gripper.close(wait=True)),
        ("release_wiggle", _release_wiggle),
    ]

    for c in range(1, cycles + 1):
        for name, fn in ops:
            t0 = time.perf_counter()
            fn()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            sensors = dict(getattr(gripper, "sensors", {}) or {})
            grasped = bool(gripper.is_grasped()) if hasattr(gripper, "is_grasped") else False
            rec = {
                "cycle": c,
                "op": name,
                "duration_ms": round(dt_ms, 2),
                "left_pct": round(float(gripper.left), 1),
                "right_pct": round(float(gripper.right), 1),
                "tof_mm": sensors.get("tof"),
                "pressure_v": sensors.get("pressure"),
                "grasped": grasped,
            }
            records.append(rec)
            print(
                f"  [cycle {c}/{cycles}] {name:15s}: {dt_ms:6.1f} ms "
                f"(L={rec['left_pct']:5.1f}%, R={rec['right_pct']:5.1f}%, grasped={grasped})"
            )

    summary: dict[str, dict[str, float]] = {}
    for name, _ in ops:
        vals = [r["duration_ms"] for r in records if r["op"] == name]
        summary[name] = {
            "mean_ms": round(statistics.mean(vals), 2),
            "median_ms": round(statistics.median(vals), 2),
            "min_ms": round(min(vals), 2),
            "max_ms": round(max(vals), 2),
        }
    return {"cycles": cycles, "speed_pct_s": speed, "records": records, "summary": summary}


def save_benchmark_csv(result: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["cycle", "op", "duration_ms", "left_pct", "right_pct", "tof_mm", "pressure_v", "grasped"]
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(result["records"])
    return out_path


def save_benchmark_plot(result: dict[str, Any], out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ops = list(result["summary"].keys())
    means = [result["summary"][k]["mean_ms"] for k in ops]
    mins = [result["summary"][k]["mean_ms"] - result["summary"][k]["min_ms"] for k in ops]
    maxs = [result["summary"][k]["max_ms"] - result["summary"][k]["mean_ms"] for k in ops]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=140)
    fig.patch.set_facecolor("#07131d")
    ax.set_facecolor("#0c1e2e")
    colors = ["#00e5ff", "#ffb020", "#ff6b6b", "#39ffa0"]
    bars = ax.bar(ops, means, yerr=[mins, maxs], capsize=5, color=colors[: len(ops)], alpha=0.9,
                  error_kw={"ecolor": "#cdefff", "lw": 1.4})
    ax.set_title(f"MEGAGRIPPER Cycle Timing ({result['cycles']} cycles @ {result['speed_pct_s']:g} %/s)",
                 color="#e8f7ff", fontsize=12, fontweight="bold")
    ax.set_ylabel("Completion Time [ms]", color="#cdefff")
    ax.tick_params(colors="#cdefff")
    for spine in ax.spines.values():
        spine.set_color("#1e4663")
    ax.grid(axis="y", color="#1e4663", alpha=0.45, linestyle="--")
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m + max(means) * 0.03, f"{m:.1f} ms",
                ha="center", va="bottom", color="#ffffff", fontsize=9, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default=DEFAULT_NAME, help=f"BLE gripper name (default {DEFAULT_NAME})")
    p.add_argument("--sim", action="store_true", help="use simulated gripper (no BLE hardware)")
    p.add_argument("--monitor", action="store_true", help="read-only live sensor & finger monitor")
    p.add_argument("--duration", type=float, default=0.0, help="monitor duration [s] (0 = until Ctrl+C)")
    p.add_argument("--bench", action="store_true", help="run open/cup/close/release_wiggle timing benchmark")
    p.add_argument("--cycles", type=int, default=5, help="number of benchmark cycles (default 5)")
    p.add_argument("--speed", type=float, default=150.0, help="finger speed [%%/s] (default 150)")
    p.add_argument("--plot", action="store_true", help="save PNG timing chart into logs/")
    p.add_argument("--yes", action="store_true", help="skip motion confirmation prompt on real hardware")
    args = p.parse_args()

    if not args.monitor and not args.bench:
        args.monitor = True

    if args.bench and not args.sim and not args.yes:
        ans = input(f"About to move physical gripper {args.name} for {args.cycles} cycles. Type 'yes' to continue: ")
        if ans.strip().lower() != "yes":
            print("Aborted, no motion sent.")
            return

    with connect_gripper(args.name, sim=args.sim) as g:
        if args.monitor:
            run_monitor(g, duration_s=args.duration)
        if args.bench:
            res = run_benchmark(g, cycles=args.cycles, speed=args.speed)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            csv_path = save_benchmark_csv(res, LOGS_DIR / f"gripper_bench_{stamp}.csv")
            print("\nSummary:")
            for op, stats in res["summary"].items():
                print(f"  {op:15s}: mean={stats['mean_ms']:6.1f} ms  median={stats['median_ms']:6.1f} ms  "
                      f"[{stats['min_ms']:.1f} .. {stats['max_ms']:.1f}]")
            print(f"Saved CSV: {csv_path}")
            if args.plot:
                png_path = save_benchmark_plot(res, LOGS_DIR / f"gripper_bench_{stamp}.png")
                print(f"Saved PNG: {png_path}")


if __name__ == "__main__":
    main()
