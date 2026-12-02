# Printing fingertips fast (Cura)

> ⚠️ **First print `mount_test.stl`** (plate only, a few minutes) and check the fit on the real
> finger. The mount dimensions in `cad/mount_config.py` are **placeholders** until someone
> verifies them against the official Franka Hand CAD or calipers.

## Workflow
```bash
uv run python scripts/export_cad.py                       # all designs -> cad/out/*.stl
uv run python scripts/export_cad.py --only vgroove --set vgroove.groove_angle=120
uv run python scripts/export_cad.py --sweep finray.wall=0.8,1.2,1.6   # several variants
```
Open the STLs in Cura → arrange **both fingertips of a pair on one plate** → slice → print.
Every STL has a `.json` next to it with the exact parameters. Keep it with your test notes.

## Orientation (all designs)
**Lay the part on its side: a ±X face flat on the bed** (in Cura: *Lay flat* or rotate 90° about Y).
All designs are a 2D profile extruded along X, so on its side:
* no supports needed (V-groove faces are 45°: fine without support),
* ribs, grooves and fin-ray walls come out sharp and accurate,
* the gripping face is a clean vertical wall rather than a top surface with layer steps.

The screw holes then print horizontally and may droop a little. Run a 3.3 mm drill (M3)
through them by hand, or enable *Hole Horizontal Expansion* 0.1–0.2 mm.

## Cura settings: "hackathon fast" (0.4 mm nozzle)
| Setting | PLA (pads, V-groove) | TPU 95A (soft tip, fin-ray) |
|---|---|---|
| Layer height | **0.28 mm** (0.2 for fine knurl) | 0.2–0.28 mm |
| Wall line count | 3 (1.2 mm) | 3; fin-ray: walls = design wall |
| Top/bottom layers | 3 | 3 |
| Infill | **15–20 %** gyroid/grid | 15–25 % gyroid (softer = less) |
| Print speed | 60–80 mm/s (printer max) | **20–30 mm/s** |
| Nozzle / bed temp | 200–210 °C / 60 °C | 220–235 °C / 40–60 °C |
| Retraction | default | short/slow or **off** (Bowden printers string/jam otherwise) |
| Supports | **off** | off |
| Adhesion | skirt (brim for fin-ray) | skirt (TPU sticks well) |
| Cooling | 100 % | 50–100 % |

Speed tricks: use Cura's *Draft* / *Super Quick* profile as the starting point; print the
pair together; for a quick fit check, print `mount_test` alone.

## Tolerances (printed parts on a typical FDM printer)
| Feature | Design rule |
|---|---|
| Clearance hole for a screw | nominal + 0.3–0.4 mm (M3 → 3.3–3.4 mm). Set by `screw_clearance` |
| Self-tapping into plastic | M3 into a 2.5–2.7 mm hole |
| Heat-set insert M3 | ~4.0–4.2 mm hole (check the insert's datasheet) |
| Press fit (pin into hole) | hole = pin − 0.05…0.1 mm; test-print first |
| Slip / sliding fit | +0.2–0.3 mm gap |
| Minimum wall | 2 × line width (0.8 mm), better 1.2 mm |
| Features on top surfaces | > 0.5 mm, or print on the side as above |

## Material notes
* **PLA**: stiff, quick, accurate, but **slippery** (μ ≈ 0.2–0.4 on many objects, a rough guess).
  Ribs/knurl help on soft or deformable objects, less so on hard smooth ones. A strip of
  grip tape, silicone, a thin TPU pad or hot glue on the face often helps more than geometry.
* **TPU 95A**: grippy and compliant (fin-ray works best in TPU). Prints slowly, strings, needs a
  direct-drive extruder for good results. Fin-ray in PLA only works with thin walls (≤ 0.8 mm).
* **PETG**: tougher than PLA if parts crack at the screws.

## Sim vs reality
The sim uses the STL's **convex hull** for contact unless you pass `--decompose`
(CoACD, `uv sync --extra sim-extra`). Friction values are guesses: try
`--tip-friction 0.3` (PLA) vs `0.9` (TPU). Compliance (TPU, fin-ray bending) is **not
simulated**: the sim treats every tip as rigid. Use sim to compare geometry and catch
reach/collision problems, and the real robot to choose the final design.
