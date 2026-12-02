"""Parametric fingertip library (CadQuery). Each design is a function: params -> cq.Workplane.

Frame (same as sim): mm; origin = centre of the gripping face; -Y = face normal
(towards the object); +Y = towards the finger; +Z = towards the finger tip.

Add a new design: write ``def my_tip(**p) -> cq.Workplane``, add it to DESIGNS
with its default parameters, then ``uv run python scripts/export_cad.py --only my_tip``.
"""

from __future__ import annotations

import math

import cadquery as cq

from cad.mount_config import MOUNT


# --------------------------------------------------------------------------- mount
def mount_plate(back_y: float, m: dict | None = None) -> cq.Workplane:
    """Mounting plate starting at y=back_y (the back of the pad), with screw holes along Y."""
    m = {**MOUNT, **(m or {})}
    t, w, h, zc = m["plate_thickness"], m["plate_width"], m["plate_height"], m["plate_z_center"]
    plate = cq.Workplane("XY").box(w, t, h, centered=(True, False, True)).translate((0, back_y, zc))
    n = int(m["screw_count"])
    zs = [zc + (i - (n - 1) / 2) * m["screw_spacing"] for i in range(n)]
    hole_r = (m["screw_d"] + m["screw_clearance"]) / 2
    for z in zs:
        hole = cq.Workplane("XZ").circle(hole_r).extrude(-(t + 40)).translate((0, back_y - 20, z))
        plate = plate.cut(hole)
    if m["locating_pin_d"] > 0 and m["locating_pin_len"] > 0:
        pin = (cq.Workplane("XZ").circle(m["locating_pin_d"] / 2).extrude(-m["locating_pin_len"])
               .translate((0, back_y + t, m["locating_pin_z"])))
        plate = plate.union(pin)
    return plate


def _screw_access(solid: cq.Workplane, back_y: float, m: dict | None = None) -> cq.Workplane:
    """Drill the screw holes (and optional counterbores) through the pad too, so screws can be inserted."""
    m = {**MOUNT, **(m or {})}
    n = int(m["screw_count"])
    zc = m["plate_z_center"]
    for i in range(n):
        z = zc + (i - (n - 1) / 2) * m["screw_spacing"]
        r = (m["screw_head_d"] if m["screw_head_depth"] > 0 else m["screw_d"] + m["screw_clearance"]) / 2
        bore = cq.Workplane("XZ").circle(r).extrude(-(back_y + 1)).translate((0, -1, z))
        solid = solid.cut(bore)
    return solid


# --------------------------------------------------------------------------- designs
def flat_pad(width=18.0, length=24.0, thickness=5.0, texture="ribs", rib_pitch=2.0, rib_depth=0.8,
             rib_width=1.0, knurl_pitch=2.5, knurl_depth=0.6, screw_access=True) -> cq.Workplane:
    """Flat pad with grip texture: 'ribs' (horizontal ribs), 'knurl' (diamond grooves) or 'none'."""
    pad = cq.Workplane("XY").box(width, thickness, length, centered=(True, False, True))
    if texture == "ribs":
        base = cq.Workplane("XY").box(width, thickness - rib_depth, length, centered=(True, False, True))
        pad = base.translate((0, rib_depth, 0))
        n = int(length // rib_pitch)
        for i in range(n):
            z = -length / 2 + rib_pitch / 2 + i * rib_pitch
            rib = cq.Workplane("XY").box(width, rib_depth + 0.01, rib_width, centered=(True, False, True)).translate((0, 0, z))
            pad = pad.union(rib)
    elif texture == "knurl":
        diag = math.hypot(width, length) + 4
        grooves = None
        for ang in (45, -45):
            k = int(diag // knurl_pitch) + 2
            for i in range(-k, k + 1):
                g = (cq.Workplane("XY").box(knurl_pitch * 0.4, 2 * knurl_depth, diag)
                     .rotate((0, 0, 0), (0, 1, 0), ang).translate((i * knurl_pitch / math.cos(math.radians(45)), 0, 0)))
                grooves = g if grooves is None else grooves.union(g)
        # Keep the grooves 1 mm inside the face edges: cleaner mesh, stronger edges.
        keep = cq.Workplane("XY").box(width - 2, 4 * knurl_depth, length - 2)
        pad = pad.cut(grooves.intersect(keep))
    if screw_access:
        pad = _screw_access(pad, thickness)
    return pad.union(mount_plate(thickness))


def vgroove(width=20.0, length=24.0, thickness=8.0, groove_angle=90.0, groove_width=10.0, min_wall=2.0,
            screw_access=True) -> cq.Workplane:
    """Pad with a V-groove along Z: centres round objects (cylinders upright, spheres)."""
    depth = (groove_width / 2) / math.tan(math.radians(groove_angle) / 2)
    if depth > thickness - min_wall:
        raise ValueError(f"V-groove depth {depth:.1f} mm too deep for thickness {thickness} mm (min wall {min_wall}).")
    pts = [(-width / 2, 0), (-groove_width / 2, 0), (0, depth), (groove_width / 2, 0), (width / 2, 0),
           (width / 2, thickness), (-width / 2, thickness)]
    pad = cq.Workplane("XY").workplane(offset=-length / 2).polyline(pts).close().extrude(length)
    if screw_access:
        pad = _screw_access(pad, thickness)
    return pad.union(mount_plate(thickness))


def finray(width=18.0, length=45.0, base_depth=16.0, tip_thickness=2.0, wall=1.2, n_ribs=5, rib_thickness=1.2,
           rib_angle=10.0) -> cq.Workplane:
    """Fin-ray style compliant finger (print in TPU, or thin PLA). The front wall (y=0) wraps around objects.

    Side profile (Y-Z plane), extruded along X:
        base at z=-length/2 (mount side), apex at z=+length/2 (tip).
    """
    z0, z1 = -length / 2, length / 2
    outline = [(0, z0), (base_depth, z0), (tip_thickness, z1), (0, z1)]
    outer = cq.Workplane("YZ").workplane(offset=-width / 2).polyline(outline).close().extrude(width)
    inner = (cq.Workplane("YZ").workplane(offset=-width / 2 - 1).polyline(outline).close()
             .offset2D(-wall, kind="intersection").extrude(width + 2))
    shell = outer.cut(inner)
    ribs = None
    for i in range(n_ribs):
        z = z0 + (i + 1) * length / (n_ribs + 1)
        r = (cq.Workplane("XY").box(width, base_depth * 2, rib_thickness)
             .rotate((0, 0, 0), (1, 0, 0), -rib_angle).translate((0, base_depth / 2, z)))
        ribs = r if ribs is None else ribs.union(r)
    body = shell.union(ribs.intersect(outer))
    # Mount plate behind the base (fin-ray base is at the hand side).
    m = {"plate_z_center": z0 + MOUNT["plate_height"] / 2}
    base_block = cq.Workplane("XY").box(width, base_depth, 3.0, centered=(True, False, False)).translate((0, 0, z0))
    return body.union(base_block).union(mount_plate(base_depth, m))


def soft_tip(width=18.0, length=24.0, thickness=8.0, crown_radius=40.0, n_slots=3, slot_d=2.5,
             screw_access=True) -> cq.Workplane:
    """Crowned soft pad intended for TPU (95A): conforms to the object, slots add compliance."""
    pad = cq.Workplane("XY").box(width, thickness, length, centered=(True, False, True))
    crown = cq.Workplane("YZ").workplane(offset=-width).center(crown_radius, 0).circle(crown_radius).extrude(2 * width)
    pad = pad.intersect(crown)
    for i in range(n_slots):
        z = -length / 2 + (i + 1) * length / (n_slots + 1)
        slot = cq.Workplane("YZ").workplane(offset=-width).center(thickness * 0.45, z).circle(slot_d / 2).extrude(2 * width)
        pad = pad.cut(slot)
    if screw_access:
        pad = _screw_access(pad, thickness)
    return pad.union(mount_plate(thickness))


def mount_test(thickness=1.0) -> cq.Workplane:
    """Only the mount plate (+1 mm skin): print this first to check the fit (~10 min)."""
    skin = cq.Workplane("XY").box(MOUNT["plate_width"], thickness, MOUNT["plate_height"], centered=(True, False, True))
    skin = _screw_access(skin.translate((0, 0, MOUNT["plate_z_center"])), thickness)
    return skin.union(mount_plate(thickness))


# name -> (function, default parameter overrides, material hint)
DESIGNS = {
    "flat_ribbed": (flat_pad, {"texture": "ribs"}, "PLA"),
    "flat_knurled": (flat_pad, {"texture": "knurl"}, "PLA"),
    "vgroove": (vgroove, {}, "PLA"),
    "finray": (finray, {}, "TPU"),
    "soft_tip": (soft_tip, {}, "TPU"),
    "mount_test": (mount_test, {}, "PLA"),
}


def build(name: str, **params) -> cq.Workplane:
    fn, defaults, _ = DESIGNS[name]
    return fn(**{**defaults, **params})
