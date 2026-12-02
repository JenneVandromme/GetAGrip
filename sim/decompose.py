"""Optional convex decomposition of fingertip meshes (needs ``uv sync --extra sim-extra``).

MuJoCo collides meshes as their CONVEX HULL. A V-groove, ribs or a fin-ray
cut-out would be filled in. CoACD splits the mesh into convex parts, so
the grooves survive in simulation. Results are cached next to the STL.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def convex_decompose(stl: str | Path, threshold: float = 0.05, max_parts: int = 32) -> list[Path]:
    """Return a list of convex part STLs for ``stl`` (cached in ``<stl dir>/.decomp/``)."""
    try:
        import coacd
    except ImportError as e:
        raise ImportError("Convex decomposition needs coacd: uv sync --extra sim-extra") from e
    import trimesh

    stl = Path(stl)
    digest = hashlib.sha1(stl.read_bytes() + f"{threshold}-{max_parts}".encode()).hexdigest()[:10]
    out_dir = stl.parent / ".decomp" / f"{stl.stem}_{digest}"
    cached = sorted(out_dir.glob("part_*.stl"))
    if cached:
        return cached

    mesh = trimesh.load(stl, force="mesh")
    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=threshold, max_convex_hull=max_parts)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, (vs, fs) in enumerate(parts):
        p = out_dir / f"part_{i:02d}.stl"
        trimesh.Trimesh(vs, fs).export(p)
        paths.append(p)
    return paths
