"""Turn trial logs into a fingertip x object comparison (table + heatmap PNG for the pitch)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Sequential single-hue ramp (light -> dark blue) for magnitude; light chart surface.
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SURFACE = "#fcfcfb"
INK, INK_MUTED = "#1f1f1e", "#6b6a66"

METRICS = {
    "success": ("Success rate", "{:.0%}", True),
    "slip_mm": ("Mean slip [mm]", "{:.1f}", False),
    "lift_height_mm": ("Mean lift [mm]", "{:.0f}", True),
    "duration_s": ("Mean time [s]", "{:.1f}", False),
}


def pivot(df: pd.DataFrame, metric: str = "success") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(values, counts) indexed by fingertip, columns = object."""
    d = df.copy()
    d[metric] = pd.to_numeric(d[metric], errors="coerce") if metric != "success" else d[metric].astype(float)
    vals = d.pivot_table(index="fingertip", columns="object", values=metric, aggfunc="mean")
    counts = d.pivot_table(index="fingertip", columns="object", values=metric, aggfunc="count")
    if metric == "success":  # best fingertip first
        order = vals.mean(axis=1).sort_values(ascending=False).index
        vals, counts = vals.loc[order], counts.loc[order]
    return vals, counts


def markdown_table(vals: pd.DataFrame, counts: pd.DataFrame, metric: str = "success") -> str:
    fmt = METRICS.get(metric, (metric, "{:.2f}", True))[1]
    cols = list(vals.columns)
    lines = ["| fingertip | " + " | ".join(cols) + " | mean |", "|---" * (len(cols) + 2) + "|"]
    for ft, row in vals.iterrows():
        cells = [f"{fmt.format(v)} (n={int(counts.loc[ft, c])})" if pd.notna(v) else "-" for c, v in row.items()]
        lines.append(f"| {ft} | " + " | ".join(cells) + f" | {fmt.format(row.mean())} |")
    return "\n".join(lines)


def heatmap(vals: pd.DataFrame, counts: pd.DataFrame, out_png: str | Path, metric: str = "success",
            title: str | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    label, fmt, higher_better = METRICS.get(metric, (metric, "{:.2f}", True))
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    data = vals.to_numpy(dtype=float)
    vmin, vmax = (0.0, 1.0) if metric == "success" else (np.nanmin(data), np.nanmax(data) or 1.0)

    h, w = data.shape
    fig, ax = plt.subplots(figsize=(1.6 + 1.25 * w, 1.2 + 0.6 * h), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    # 2 px surface gap between cells
    ax.set_xticks(np.arange(-0.5, w), minor=True)
    ax.set_yticks(np.arange(-0.5, h), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(w), vals.columns, color=INK)
    ax.set_yticks(range(h), vals.index, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(h):
        for j in range(w):
            v = data[i, j]
            if np.isnan(v):
                continue
            frac = (v - vmin) / ((vmax - vmin) or 1)
            ax.text(j, i, f"{fmt.format(v)}\nn={int(counts.iat[i, j])}", ha="center", va="center", fontsize=8,
                    color="white" if frac > 0.55 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK_MUTED, labelsize=7)
    note = "" if higher_better else " (lower is better)"
    ax.set_title(title or f"{label} per fingertip and object{note}", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out_png
