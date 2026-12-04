"""Fairino FR3 Venue Table Reachability Mapper (Flat Scrape, Horizontal Cup, and Lid-on-Cup).

Sweeps a 2D grid across the calibrated Fairino table (`table_z` from `poses/touch2.json`) using
the real MuJoCo URDF + soft limits (`sim/fairino/calibration.json`) to show EXACTLY where each
grasp primitive succeeds without hitting IK/joint limits.

Run:
    uv run python scripts/workspace_reachability.py
    uv run python scripts/workspace_reachability.py --step 0.06 --plot logs/pitch_plots/fairino_reachability.png
"""

from __future__ import annotations

try:
    import _common  # noqa: F401
except ImportError:
    from scripts import _common  # noqa: F401

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from sim.fairino.sim_objects import DEFAULT_DEMO_SPAWNS, default_table_z
from tasks.hard_code_per_object import (
    ScrapeGraspConfig,
    check_plan_reachability,
    plan_cup_grasp,
    plan_lid_on_cup,
    plan_scrape_grasp,
)
from tasks.table_demo import TABLE_SETTING_TARGETS

REPO = _common.REPO_ROOT


def _fast_waypoints_ok(robot, poses: list[np.ndarray], limits, q_seed: np.ndarray) -> bool:
    """Fast IK + soft-limit check across key poses, aborting on the first failure."""
    from fairino_teach import limit_problems

    q = q_seed
    for T in poses:
        q = robot.inverse_kinematics(T, q)
        if q is None:
            return False
        if limits and limit_problems(np.degrees(q), limits):
            return False
    return True


def _probe_point(robot, x: float, y: float, table_z: float, cfg: ScrapeGraspConfig, limits, q_seed: np.ndarray) -> dict[str, bool]:
    """Check whether (x, y) is IK + soft-limit reachable for flat scrape, horizontal cup, and lid-on-cup."""
    c_xy = np.array([x, y], dtype=float)
    r = float(np.linalg.norm(c_xy))
    if r < 0.14 or r > 0.72:
        return {"scrape": False, "cup": False, "lid_on_cup": False}

    # 1. Flat scrape (try up to 4 outward directions around the rim)
    scrape_ok = False
    for dx, dy in ((0.0, 0.3), (-0.3, 0.0), (0.3, 0.0), (0.0, -0.3)):
        plan = plan_scrape_grasp("paper_plate", c_xy, table_z, arm_xy=c_xy + np.array([dx, dy]), cfg=cfg)
        if _fast_waypoints_ok(
            robot,
            [plan.T_hover, plan.T_touch, plan.comp.pose_at(0.5 * plan.comp.duration), plan.comp.pose_at(plan.comp.duration), plan.T_lift],
            limits,
            q_seed,
        ):
            scrape_ok = True
            break

    # 2. Horizontal cup grasp (try ergonomic -Y, tangential, and radial directions)
    cup_ok = False
    r_dir = c_xy / r
    perp = np.array([-r_dir[1], r_dir[0]])
    q_cur = robot.get_joint_configuration()
    for adir in (np.array([0.0, -1.0]), perp, -perp, r_dir, np.array([1.0, 0.0]), np.array([-1.0, 0.0])):
        plan_c = plan_cup_grasp(c_xy, table_z, approach_dir=adir, cfg=cfg)
        if _fast_waypoints_ok(robot, [plan_c.T_pregrasp, plan_c.T_grasp, plan_c.T_lift], limits, q_cur):
            cup_ok = True
            break

    # 3. Top-down Lid-on-Cup (can place lid onto a cup sitting at (x, y)?)
    lid_ok = False
    if r <= 0.62:
        lid_plan = plan_lid_on_cup((0.05, -0.32), c_xy, table_z, cfg=cfg)
        lid_ok = _fast_waypoints_ok(robot, [lid_plan.T_above_cup, lid_plan.T_release], limits, q_seed)

    return {"scrape": scrape_ok, "cup": cup_ok, "lid_on_cup": lid_ok}


def compute_reachability_grid(
    *,
    x_range: tuple[float, float] = (-0.50, 0.50),
    y_range: tuple[float, float] = (-0.68, -0.18),
    step_m: float = 0.08,
    table_z: float | None = None,
) -> dict[str, Any]:
    """Compute boolean reachability grids across the table for scrape, cup, and lid_on_cup."""
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fairino_check import connect
    from fairino_teach import soft_limits
    from tasks.hard_code_per_object import _ik_seed

    tz = default_table_z() if table_z is None else float(table_z)
    xs = np.arange(x_range[0], x_range[1] + 1e-6, step_m)
    ys = np.arange(y_range[0], y_range[1] + 1e-6, step_m)
    cfg = ScrapeGraspConfig()

    # Quiet expected IK failure warnings while sweeping unreachable grid margins
    loguru_logger = None
    try:
        from loguru import logger as loguru_logger

        loguru_logger.disable("airo_robots")
    except Exception:
        loguru_logger = None

    grids = {k: np.zeros((len(ys), len(xs)), dtype=bool) for k in ("scrape", "cup", "lid_on_cup")}
    try:
        with connect("sim", sim=True, viewer=False) as robot:
            limits = soft_limits(robot.robot)
            q_seed = _ik_seed(robot)
            for iy, y in enumerate(ys):
                for ix, x in enumerate(xs):
                    res = _probe_point(robot, float(x), float(y), tz, cfg, limits, q_seed)
                    for k in grids:
                        grids[k][iy, ix] = res[k]
    finally:
        if loguru_logger is not None:
            loguru_logger.enable("airo_robots")

    return {
        "table_z": tz,
        "xs": [round(float(v), 4) for v in xs],
        "ys": [round(float(v), 4) for v in ys],
        "scrape": grids["scrape"].tolist(),
        "cup": grids["cup"].tolist(),
        "lid_on_cup": grids["lid_on_cup"].tolist(),
        "coverage_pct": {
            k: round(float(grids[k].mean() * 100.0), 1) for k in grids
        },
    }


def format_ascii_map(data: dict[str, Any]) -> str:
    """Render a compact ASCII map of the table (top = closer to robot base, bottom = far edge)."""
    xs, ys = data["xs"], data["ys"]
    sc = np.asarray(data["scrape"], dtype=bool)
    cu = np.asarray(data["cup"], dtype=bool)
    ld = np.asarray(data["lid_on_cup"], dtype=bool)

    lines = [
        f"Fairino FR3 Table Reachability Map (table_z={data['table_z']:.4f} m)",
        "Legend: # = ALL 3 (scrape+cup+lid) | S = scrape+cup | s = scrape only | c = cup only | l = lid only | . = unreachable",
        "       x -> " + " ".join(f"{x:+.2f}" for x in xs[::2]),
    ]
    for iy in range(len(ys) - 1, -1, -1):
        row = []
        for ix in range(len(xs)):
            a, b, c = bool(sc[iy, ix]), bool(cu[iy, ix]), bool(ld[iy, ix])
            if a and b and c:
                ch = "#"
            elif a and b:
                ch = "S"
            elif a and c:
                ch = "+"
            elif a:
                ch = "s"
            elif b:
                ch = "c"
            elif c:
                ch = "l"
            else:
                ch = "."
            row.append(ch)
        lines.append(f"y={ys[iy]:+.2f} | " + "  ".join(row))
    lines.append(
        "Coverage: "
        + ", ".join(f"{k}={v:.1f}%" for k, v in data["coverage_pct"].items())
    )
    return "\n".join(lines)


def plot_reachability(data: dict[str, Any], out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.colors import ListedColormap
    import matplotlib.pyplot as plt

    xs = np.asarray(data["xs"], dtype=float) * 100.0  # cm
    ys = np.asarray(data["ys"], dtype=float) * 100.0  # cm
    dx = float(xs[1] - xs[0]) * 0.5 if len(xs) > 1 else 2.5
    dy = float(ys[1] - ys[0]) * 0.5 if len(ys) > 1 else 2.5
    panels = [
        ("scrape", "Flat Scrape Grasp (Doily / Plate / Napkin)", "#00e5ff", "#09576d"),
        ("cup", "Horizontal Side Grasp (Coffee Cup)", "#ffb020", "#845507"),
        ("lid_on_cup", "Top-Down Lid-on-Cup + Tap Seal", "#39ffa0", "#0e6b43"),
    ]
    label_offsets = {
        "paper_plate": (2.0, 2.0),
        "onderleggertje": (2.0, -4.4),
        "paper_napkin": (-16.0, 2.6),
        "coffee_cup": (2.0, 1.8),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.1), dpi=160, sharey=True)
    fig.patch.set_facecolor("#040d14")

    for idx, (ax, (key, title, col, fill_col)) in enumerate(zip(axes, panels)):
        ax.set_facecolor("#071522")
        grid = np.asarray(data[key], dtype=float)
        cmap = ListedColormap(["#0c1e2e", fill_col])
        ax.imshow(
            grid,
            origin="lower",
            extent=[xs[0] - dx, xs[-1] + dx, ys[0] - dy, ys[-1] + dy],
            aspect="equal",
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        # Subtle bright contour around reachable zone
        if grid.any() and not grid.all():
            ax.contour(xs, ys, grid, levels=[0.5], colors=[col], linewidths=1.3, alpha=0.9)

        # Overlay robot base, spawns, and TABLE_SETTING_TARGETS
        ax.plot(0, 0, marker="s", color="#ff3b4e", markersize=7.5, zorder=6, label="FR3 Base" if idx == 0 else None)
        ax.annotate("FR3 Base", (2.2, -1.2), color="#ff7a86", fontsize=7.5, fontweight="bold")
        for s_i, (lbl, sx, sy, _) in enumerate(DEFAULT_DEMO_SPAWNS):
            ax.scatter(
                sx * 100,
                sy * 100,
                s=34,
                marker="^",
                color="#cdefff",
                alpha=0.85,
                zorder=4,
                label="Default Spawn" if (idx == 0 and s_i == 0) else None,
            )
        for t_i, (lbl, pose) in enumerate(TABLE_SETTING_TARGETS.items()):
            ax.scatter(
                pose.x * 100,
                pose.y * 100,
                s=58,
                edgecolor="#ffffff",
                linewidth=1.1,
                facecolor=col,
                zorder=5,
                label="Set-Table Target" if (idx == 0 and t_i == 0) else None,
            )
            ox, oy = label_offsets.get(lbl, (1.8, 1.5))
            ax.annotate(
                lbl.replace("_", " "),
                (pose.x * 100 + ox, pose.y * 100 + oy),
                color="#ffffff",
                fontsize=7.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#040d14", edgecolor="none", alpha=0.65),
                zorder=7,
            )

        cov = data["coverage_pct"][key]
        ax.set_title(f"{title}\n({cov:.1f}% table reachable)", color="#e8f7ff", fontsize=10, fontweight="bold")
        ax.set_xlabel("Base X [cm]", color="#9cc4d4")
        ax.set_xlim(xs[0] - dx - 2, xs[-1] + dx + 2)
        ax.set_ylim(ys[0] - dy - 2, 6.0)
        ax.tick_params(colors="#9cc4d4")
        ax.grid(color="#1d4460", linestyle=":", alpha=0.45)
        for sp in ax.spines.values():
            sp.set_color("#1f4966")

    axes[0].set_ylabel("Base Y [cm]", color="#9cc4d4")
    axes[0].legend(loc="lower left", facecolor="#061420", edgecolor="#1f4966", labelcolor="#e8f7ff", fontsize=7.5)
    fig.suptitle(
        f"Fairino FR3 + Halberd 210 mm Tool Reachability (table_z = {data['table_z'] * 1000:.1f} mm)",
        color="#00e5ff",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--step", type=float, default=0.08, help="grid spacing [m] (default 0.08)")
    p.add_argument("--plot", type=Path, default=None, help="optional PNG heatmap output path")
    p.add_argument("--json", type=Path, default=None, help="optional JSON output path")
    args = p.parse_args()

    data = compute_reachability_grid(step_m=args.step)
    print(format_ascii_map(data))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(data, indent=2))
        print(f"Saved JSON -> {args.json}")
    if args.plot:
        plot_reachability(data, args.plot)
        print(f"Saved PNG  -> {args.plot}")


if __name__ == "__main__":
    main()
