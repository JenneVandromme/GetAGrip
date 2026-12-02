"""Test objects for the simulated table.

Every object is a free-floating MuJoCo body. Edit the PRESETS below, or
create an ``ObjectSpec`` yourself (all sizes in metres, mass in kg).

``grasp_width`` is the object's extent along the finger-closing axis when
grasped top-down at yaw 0. ``height`` is its extent in z when resting on the
table. Pick-and-place planning uses both.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import mujoco


@dataclass
class ObjectSpec:
    name: str
    shape: str  # "box" | "cylinder" | "sphere" | "irregular"
    size: tuple[float, ...]  # MuJoCo half-sizes: box (x,y,z), cylinder (r, half_h), sphere (r,)
    mass: float = 0.1
    # MuJoCo friction: (sliding, torsional, rolling). Real PLA on PLA is ~0.3-0.5, TPU ~0.8+.
    friction: tuple[float, float, float] = (0.8, 0.01, 0.0001)
    rgba: tuple[float, float, float, float] = (0.9, 0.2, 0.2, 1.0)
    # The finger closing axis is world-y-like at yaw=0; see tasks/pick_place.py.
    grasp_yaw_offset: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def height(self) -> float:
        if self.shape == "box":
            return 2 * self.size[2]
        if self.shape == "cylinder":
            return 2 * self.size[1]
        if self.shape == "sphere":
            return 2 * self.size[0]
        if self.shape == "irregular":
            return 2 * self.size[2]
        raise ValueError(self.shape)

    @property
    def grasp_width(self) -> float:
        """Extent across the fingers for a top-down grasp along the object's local y axis."""
        if self.shape in ("box", "irregular"):
            return 2 * self.size[1]
        return 2 * self.size[0]  # cylinder / sphere: diameter

    def scaled(self, factor: float) -> "ObjectSpec":
        return replace(self, size=tuple(s * factor for s in self.size))


# Colours are chosen to be easy to segment by HSV (see vision/detect.py).
PRESETS: dict[str, ObjectSpec] = {
    "cube": ObjectSpec("cube", "box", (0.025, 0.025, 0.025), mass=0.10, rgba=(0.85, 0.15, 0.15, 1)),
    "cylinder": ObjectSpec("cylinder", "cylinder", (0.02, 0.04), mass=0.12, rgba=(0.15, 0.35, 0.9, 1)),
    "sphere": ObjectSpec("sphere", "sphere", (0.025,), mass=0.08, rgba=(0.1, 0.75, 0.2, 1)),
    # Thin flat object (e.g. a card holder / lid). 8 mm thick: the fingertips must
    # reach almost down to the table, which is exactly where custom tips matter.
    "flat": ObjectSpec("flat", "box", (0.04, 0.025, 0.004), mass=0.03, rgba=(0.95, 0.75, 0.1, 1)),
    # Small irregular object: a capsule body with an offset lump (off-centre COM).
    "irregular": ObjectSpec("irregular", "irregular", (0.03, 0.015, 0.015), mass=0.06, rgba=(0.7, 0.2, 0.8, 1)),
}


def get_object(name: str, **overrides) -> ObjectSpec:
    """Return a copy of a preset, e.g. ``get_object("cube", mass=0.3, friction=(0.4, 0.01, 1e-4))``."""
    if name not in PRESETS:
        raise KeyError(f"Unknown object '{name}'. Choose from: {', '.join(PRESETS)}")
    return replace(PRESETS[name], **overrides)


def add_object(spec: mujoco.MjSpec, obj: ObjectSpec, pos: tuple[float, float, float], yaw: float = 0.0) -> str:
    """Add ``obj`` as a free body to ``spec``. Returns the body name."""
    import numpy as np

    body = spec.worldbody.add_body()
    body.name = f"obj_{obj.name}"
    body.pos = list(pos)
    body.quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    fj = body.add_freejoint()
    fj.name = f"obj_{obj.name}_free"

    def geom(gtype, size, gpos=(0, 0, 0), gquat=(1, 0, 0, 0)):
        g = body.add_geom()
        g.name = f"{body.name}_g{len(body.geoms) - 1}"
        g.type = gtype
        g.size = list(size) + [0.0] * (3 - len(size))
        g.pos = list(gpos)
        g.quat = list(gquat)
        g.friction = list(obj.friction)
        g.rgba = list(obj.rgba)
        g.condim = 4  # torsional friction helps hold objects against twisting
        return g

    G = mujoco.mjtGeom
    if obj.shape == "box":
        geom(G.mjGEOM_BOX, obj.size)
    elif obj.shape == "cylinder":
        geom(G.mjGEOM_CYLINDER, obj.size)
    elif obj.shape == "sphere":
        geom(G.mjGEOM_SPHERE, obj.size)
    elif obj.shape == "irregular":
        hx, hy, hz = obj.size
        r = min(hy, hz)
        # Main capsule along x, plus a box lump on one end (shifts the COM).
        geom(G.mjGEOM_CAPSULE, (r, hx - r), gquat=(0.7071068, 0, 0.7071068, 0))
        geom(G.mjGEOM_BOX, (0.6 * r, 0.9 * hy, 0.7 * hz), gpos=(0.6 * hx, 0, -0.3 * hz + 0.0))
    else:
        raise ValueError(f"Unknown shape {obj.shape}")

    # Split the total mass evenly over the geoms (the inertia follows from the shapes).
    for g in body.geoms:
        g.mass = obj.mass / len(body.geoms)
    return body.name
