"""Tiny CSV experiment logger: one row per trial, for sim AND real.

    from experiments.logger import ExperimentLogger
    log = ExperimentLogger("logs/real_trials.csv")
    log.log(backend="real", fingertip="vgroove_v2", object="bottle", success=True,
            params={"force": 30}, notes="slipped a bit at the end")

Columns are added automatically when you log a new key. ``params`` (dict) is
stored as JSON in the ``params`` column and expanded by ``load_trials``.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

CORE_COLUMNS = [
    "timestamp", "session", "backend", "fingertip", "object", "trial", "success",
    "lift_height_mm", "slip_mm", "duration_s", "grasp_force_n", "error", "params", "notes",
]


class ExperimentLogger:
    def __init__(self, path: str | Path = "logs/trials.csv", session: str | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.session = session or time.strftime("%Y%m%d-%H%M%S")

    def _header(self) -> list[str]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return []
        with self.path.open(newline="") as f:
            return next(csv.reader(f), [])

    def log(self, **row) -> dict:
        row.setdefault("timestamp", time.strftime("%Y-%m-%d %H:%M:%S"))
        row.setdefault("session", self.session)
        if isinstance(row.get("params"), dict):
            row["params"] = json.dumps(row["params"], sort_keys=True)
        header = self._header()
        new_cols = [k for k in row if k not in header]
        if header and new_cols:
            self._rewrite_with(header + new_cols)
            header = header + new_cols
        elif not header:
            header = [c for c in CORE_COLUMNS] + [k for k in row if k not in CORE_COLUMNS]
            with self.path.open("w", newline="") as f:
                csv.writer(f).writerow(header)
        with self.path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=header).writerow({k: row.get(k, "") for k in header})
        return row

    def _rewrite_with(self, header: list[str]) -> None:
        with self.path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        with self.path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in header})


def load_trials(*paths: str | Path):
    """Load one or more trial CSVs into a pandas DataFrame (params expanded as ``p_<name>``)."""
    import pandas as pd

    frames = [pd.read_csv(p) for p in paths if Path(p).exists()]
    if not frames:
        raise FileNotFoundError(f"No log files found: {paths}")
    df = pd.concat(frames, ignore_index=True)
    if "params" in df:
        expanded = df["params"].fillna("{}").map(lambda s: json.loads(s) if isinstance(s, str) and s else {})
        pdf = pd.json_normalize(expanded.tolist()).add_prefix("p_")
        df = pd.concat([df.reset_index(drop=True), pdf], axis=1)
    if "success" in df:
        df["success"] = df["success"].map(lambda v: str(v).strip().lower() in ("true", "1", "yes", "y"))
    return df
