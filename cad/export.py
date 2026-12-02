"""Export fingertip designs (and parameter sweeps) to cad/out/*.stl (+ a .json with the parameters)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import cadquery as cq

from cad.fingertips import DESIGNS, build
from cad.mount_config import MOUNT, VERIFIED

OUT_DIR = Path(__file__).resolve().parent / "out"


def _fmt(v) -> str:
    return f"{v:g}".replace(".", "p") if isinstance(v, (int, float)) else str(v)


def export_design(name: str, out_dir: Path = OUT_DIR, suffix: str = "", step: bool = False, **params) -> Path:
    """Build one design and write <name><suffix>.stl (+ .json, optional .step). Returns the STL path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shape = build(name, **params)
    stem = f"{name}{suffix}"
    stl = out_dir / f"{stem}.stl"
    cq.exporters.export(shape, str(stl), tolerance=0.02, angularTolerance=0.1)
    if step:
        cq.exporters.export(shape, str(out_dir / f"{stem}.step"))
    fn, defaults, material = DESIGNS[name]
    meta = {
        "design": name, "params": {**defaults, **params}, "material_hint": material,
        "mount": MOUNT, "mount_verified": VERIFIED, "units": "mm",
        "frame": "origin=gripping-face centre, -Y=face normal, +Z=towards finger tip",
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    return stl


def parse_sweep(spec: str) -> tuple[str, str, list]:
    """'vgroove.groove_angle=60,90,120' -> ('vgroove', 'groove_angle', [60.0, 90.0, 120.0])."""
    lhs, rhs = spec.split("=", 1)
    design, param = lhs.split(".", 1)
    vals = []
    for v in rhs.split(","):
        try:
            vals.append(float(v))
        except ValueError:
            vals.append(v)
    return design, param, vals


def export_sweep(sweeps: list[str], out_dir: Path = OUT_DIR, step: bool = False) -> list[Path]:
    """Cartesian product of all sweeps for the same design, e.g. two params -> grid."""
    by_design: dict[str, list[tuple[str, list]]] = {}
    for s in sweeps:
        d, p, vals = parse_sweep(s)
        by_design.setdefault(d, []).append((p, vals))
    paths = []
    for design, plist in by_design.items():
        names = [p for p, _ in plist]
        for combo in itertools.product(*[v for _, v in plist]):
            params = dict(zip(names, combo))
            suffix = "".join(f"_{k}-{_fmt(v)}" for k, v in params.items())
            try:
                paths.append(export_design(design, out_dir, suffix, step, **params))
            except ValueError as e:  # infeasible parameter combination
                print(f"  skipped {design}{suffix}: {e}")
    return paths
