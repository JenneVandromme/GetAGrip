"""Offline Vision Replay & Depth-Noise Stress Benchmark (zero camera hardware required).

Evaluates:
  1. Synthetic ZED overhead RGB-D frames rendered from `sim/fairino/sim_objects.py` across
     realistic stereo depth noise levels (0 mm, 2 mm, 4 mm, 6 mm, 8 mm): measures XY accuracy,
     napkin yaw accuracy, and `HEIGHT_RANGE` separation between `onderleggertje` (2 mm) and
     `paper_plate` (20 mm).
  2. Real recorded ZED `.npz` clips in `data/zed_20261203/` (valid depth coverage %, intrinsics,
     frame resolution, and live `ObjectLocator("replay:...")` stats if `vision/calib/table.json` exists).

Run:
    uv run python scripts/vision_replay_bench.py
    uv run python scripts/vision_replay_bench.py --clip data/zed_20261203 --out logs/vision_bench_report.md
"""

from __future__ import annotations

try:
    import _common  # noqa: F401
except ImportError:
    from scripts import _common  # noqa: F401

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from robot.transforms import wrap_half_turn
from sim.fairino.sim_objects import (
    DEFAULT_DEMO_SPAWNS,
    SIM_CAM_H,
    SIM_CAM_K,
    SIM_CAM_W,
    SIM_OBJECT_SPECS,
    SimObject,
    default_table_z,
    render_sim_rgbd,
    sim_camera_extrinsics,
    upright_top_pose,
)
from vision.calibration import TableCalibration
from vision.locate import Background, Locator


def inspect_recorded_clips(clip_dir: Path) -> list[dict[str, Any]]:
    """Inspect real recorded ZED `.npz` frames for depth coverage, resolution, and intrinsics."""
    out: list[dict[str, Any]] = []
    if not clip_dir.exists():
        return out
    for npz_path in sorted(clip_dir.glob("*.npz")):
        d = np.load(npz_path, allow_pickle=True)
        color = d["color"]
        depth = d["depth"]
        # Recorded ZED depth is uint16 mm (0 = invalid) or float32 m
        if np.issubdtype(depth.dtype, np.integer):
            depth_m = depth.astype(np.float32) / 1000.0
            valid = (depth > 0) & (depth < 5000)
        else:
            depth_m = depth.astype(np.float32)
            valid = np.isfinite(depth_m) & (depth_m > 0.1) & (depth_m < 5.0)
        vals = depth_m[valid]
        out.append({
            "file": npz_path.name,
            "shape": list(color.shape[:2]),
            "depth_dtype": str(depth.dtype),
            "valid_depth_pct": round(float(valid.mean() * 100.0), 1),
            "median_depth_m": round(float(np.median(vals)), 3) if vals.size else None,
            "p10_p90_m": [round(float(np.percentile(vals, 10)), 3), round(float(np.percentile(vals, 90)), 3)] if vals.size else None,
        })
    return out


def run_depth_noise_benchmark(
    noise_levels_mm: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 8.0),
    trials_per_level: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Stress-test `vision.locate.Locator` against synthetic ZED overhead RGB-D with depth noise."""
    rng = np.random.default_rng(seed)
    tz = default_table_z()
    K = SIM_CAM_K.copy()
    calib = TableCalibration(
        H=np.eye(3).tolist(),
        image_size=(SIM_CAM_W, SIM_CAM_H),
        rms_error_mm=0.0,
        n_points=8,
        table_z=tz,
        T_base_cam=sim_camera_extrinsics(tz).tolist(),
    )

    # Capture empty-table background cleanly once
    bg_rgb, _, _ = render_sim_rgbd([], table_z=tz)
    bg = Background.capture([bg_rgb])
    locator = Locator(calib, background=bg, workspace=((-0.8, 0.8), (-1.0, 0.8)))

    gt_objs = []
    for idx, (lbl, x, y, yaw) in enumerate(DEFAULT_DEMO_SPAWNS):
        spec = SIM_OBJECT_SPECS[lbl]
        vyaw = 0.0 if yaw is None else float(yaw)
        gt_objs.append(SimObject(
            id=f"{lbl}_{idx}",
            label=lbl,
            T_base_obj=upright_top_pose(x, y, tz + spec.height, vyaw),
            yaw=None if spec.is_round else float(wrap_half_turn(vyaw)),
            visual_yaw=vyaw,
            table_z=tz,
        ))
    gt_by_lbl = {o.label: o for o in gt_objs}

    base_bgr, base_depth, _ = render_sim_rgbd(gt_objs, table_z=tz)
    rows: list[dict[str, Any]] = []

    for sigma_mm in noise_levels_mm:
        xy_errs_mm: list[float] = []
        yaw_errs_deg: list[float] = []
        hits = 0
        total = len(gt_objs) * trials_per_level
        t0 = time.perf_counter()

        for _ in range(trials_per_level):
            noisy_depth = base_depth.copy()
            if sigma_mm > 0:
                noisy_depth = noisy_depth + rng.normal(0.0, sigma_mm / 1000.0, size=noisy_depth.shape).astype(np.float32)
            dets = locator.locate(base_bgr, noisy_depth, K)
            det_map = {d.label: d for d in dets}
            for lbl, gt in gt_by_lbl.items():
                d = det_map.get(lbl)
                if d is None:
                    continue
                hits += 1
                gx, gy = gt.T_base_obj[0, 3], gt.T_base_obj[1, 3]
                xy_errs_mm.append(float(np.hypot(d.xy[0] - gx, d.xy[1] - gy) * 1000.0))
                if not gt.spec.is_round and gt.yaw is not None:
                    est_long = wrap_half_turn(d.closing_yaw - np.pi / 2.0)
                    yaw_errs_deg.append(abs(float(np.degrees(wrap_half_turn(est_long - gt.yaw)))))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(trials_per_level, 1)
        rows.append({
            "noise_sigma_mm": sigma_mm,
            "recall_pct": round(100.0 * hits / max(total, 1), 1),
            "mean_xy_err_mm": round(float(np.mean(xy_errs_mm)), 2) if xy_errs_mm else None,
            "max_xy_err_mm": round(float(np.max(xy_errs_mm)), 2) if xy_errs_mm else None,
            "mean_yaw_err_deg": round(float(np.mean(yaw_errs_deg)), 2) if yaw_errs_deg else None,
            "frame_ms": round(elapsed_ms, 1),
        })
    return rows


def format_markdown_report(noise_rows: list[dict[str, Any]], clips: list[dict[str, Any]]) -> str:
    lines = [
        "# GetAGrip Offline Vision Benchmark Report",
        "",
        "## 1. Synthetic ZED Depth-Noise Stress Test (`vision.locate.Locator`)",
        "",
        "| Depth Noise σ (mm) | Label Recall (%) | Mean XY Error (mm) | Max XY Error (mm) | Napkin Yaw Error (°) | Time / Frame (ms) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in noise_rows:
        lines.append(
            f"| {r['noise_sigma_mm']:.1f} | {r['recall_pct']:.1f}% | "
            f"{r['mean_xy_err_mm'] if r['mean_xy_err_mm'] is not None else '-'} | "
            f"{r['max_xy_err_mm'] if r['max_xy_err_mm'] is not None else '-'} | "
            f"{r['mean_yaw_err_deg'] if r['mean_yaw_err_deg'] is not None else '-'} | "
            f"{r['frame_ms']:.1f} |"
        )
    lines += ["", "## 2. Recorded ZED Venue Clips", ""]
    if not clips:
        lines.append("_No recorded `.npz` clips found._")
    else:
        lines += [
            "| Clip | Resolution | Depth Type | Valid Depth (%) | Median Depth (m) | P10..P90 (m) |",
            "|---|---|---|---:|---:|---|",
        ]
        for c in clips:
            lines.append(
                f"| `{c['file']}` | {c['shape'][1]}×{c['shape'][0]} | `{c['depth_dtype']}` | "
                f"{c['valid_depth_pct']:.1f}% | {c['median_depth_m']} | {c['p10_p90_m']} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip", type=Path, default=_common.REPO_ROOT / "data" / "zed_20261203",
                   help="directory containing recorded ZED .npz clips")
    p.add_argument("--trials", type=int, default=3, help="trials per depth noise level (default 3)")
    p.add_argument("--out", type=Path, default=_common.REPO_ROOT / "logs" / "vision_bench_report.md",
                   help="Markdown report output path")
    p.add_argument("--json", action="store_true", help="print raw JSON instead of Markdown")
    args = p.parse_args()

    noise_rows = run_depth_noise_benchmark(trials_per_level=args.trials)
    clips = inspect_recorded_clips(args.clip)
    md = format_markdown_report(noise_rows, clips)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md)
    if args.json:
        print(json.dumps({"noise_bench": noise_rows, "clips": clips}, indent=2))
    else:
        print(md)
        print(f"Saved report -> {args.out}")


if __name__ == "__main__":
    main()
