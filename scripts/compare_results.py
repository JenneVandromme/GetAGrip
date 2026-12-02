"""Which fingertip works best on which object? Table + heatmap from trial logs.

    uv run python scripts/compare_results.py logs/sim_trials.csv
    uv run python scripts/compare_results.py logs/real_trials.csv --metric success --backend real
    uv run python scripts/compare_results.py logs/*.csv --metric slip_mm --out results/slip.png

Prints a markdown table (paste into slides) and writes a PNG heatmap.
"""

import _common  # noqa: F401

import argparse

from experiments.compare import METRICS, heatmap, markdown_table, pivot
from experiments.logger import load_trials

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--metric", default="success", choices=list(METRICS))
    ap.add_argument("--backend", choices=["sim", "real"], help="only rows from this backend")
    ap.add_argument("--session", help="only rows from this session id")
    ap.add_argument("--out", default=None, help="PNG path (default results/<metric>.png)")
    args = ap.parse_args()

    df = load_trials(*args.logs)
    if args.backend:
        df = df[df["backend"] == args.backend]
    if args.session:
        df = df[df["session"].astype(str) == args.session]
    if df.empty:
        raise SystemExit("No rows after filtering.")
    vals, counts = pivot(df, args.metric)
    print(markdown_table(vals, counts, args.metric))
    png = heatmap(vals, counts, args.out or f"results/{args.metric}.png", args.metric)
    print(f"\nHeatmap: {png}")
