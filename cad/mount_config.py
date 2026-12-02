"""!!! FRANKA HAND FINGER MOUNTING INTERFACE: ALL VALUES ARE PLACEHOLDERS !!!

############################################################################
# TODO(VERIFY BEFORE PRINTING): none of these numbers come from Franka.   #
# They are plausible placeholders so the CAD pipeline runs end-to-end.    #
# Verify every value against the official Franka Hand CAD (STEP files),   #
# published by Franka Robotics as a download (franka.de → Downloads /     #
# Documents for the Franka Hand), or measure the real finger with         #
# calipers (see the guide below), then set VERIFIED = True.               #
############################################################################

How our fingertip attaches (generic, adjust to the real interface):
a mounting PLATE on the back of the fingertip (the side away from the object),
screwed onto the finger with ``screw_count`` screws through holes along the
fingertip's Y axis.

Fingertip coordinate frame (shared with the simulation, see sim/scene.py):
  units mm; origin = centre of the gripping face; -Y = gripping-face normal
  (towards the object); +Y = towards the finger / mount; +Z = along the finger
  towards its tip; X = across the finger width.

Measuring guide (calipers, 10 minutes, do it on day 1):
  1. Remove one stock fingertip/finger (power off the hand or use Desk, note screw type).
  2. Measure the mating face: width (X) and height (Z) -> plate_width / plate_height.
  3. Hole diameter: measure the threaded hole or the screw (M2.5? M3?) -> screw_d.
     Clearance hole for printing: screw_d + 0.3..0.4 mm (see docs/PRINTING.md).
  4. Hole spacing: measure outer edge to outer edge of the two holes, subtract
     one hole diameter -> screw_spacing. Measure hole centre to mating-face edge -> screw_z_offset.
  5. Screw length available: thread depth in the finger + head height -> plate_thickness
     (plate must be thinner than screw length minus 3 x pitch of engagement).
  6. Any locating features (pins, slots, a lip)? Note size + position, add them in
     cad/fingertips.py:mount_plate().
  7. Gripping face position: distance from the mating face to where the stock pad
     surface is (sets how much stroke you lose: Franka Hand stroke is 0-80 mm total).
  8. Print ONE test plate (plate only, fast) and check the fit before printing full tips.
"""

from __future__ import annotations

VERIFIED = False  # set True only after checking against the official CAD / calipers

MOUNT = {
    # --- mating plate (placeholder) ---
    "plate_width": 18.0,  # mm, X. TODO(verify)
    "plate_height": 20.0,  # mm, Z. TODO(verify)
    "plate_thickness": 4.0,  # mm, Y. TODO(verify against screw length)
    "plate_z_center": -6.0,  # mm, Z of plate centre relative to the gripping-face centre. TODO(verify)
    # --- screws (placeholder) ---
    "screw_count": 2,  # TODO(verify)
    "screw_d": 3.0,  # mm, nominal screw diameter (M3?). TODO(verify)
    "screw_clearance": 0.35,  # mm added to screw_d for a printed clearance hole
    "screw_spacing": 10.0,  # mm, centre-to-centre along Z. TODO(verify)
    "screw_head_d": 5.5,  # mm, counterbore diameter (M3 socket head ~5.5). TODO(verify)
    "screw_head_depth": 0.0,  # mm, counterbore depth on the object side (0 = none)
    # --- optional locating lip/pin (0 = disabled) ---
    "locating_pin_d": 0.0,  # mm. TODO(verify if the finger has a locating hole)
    "locating_pin_len": 0.0,
    "locating_pin_z": 0.0,
}


def warn_if_unverified() -> None:
    if not VERIFIED:
        print(
            "\n" + "!" * 78 + "\n"
            "  WARNING: cad/mount_config.py uses PLACEHOLDER Franka Hand mount dimensions.\n"
            "  Verify against the official Franka Hand CAD or calipers before printing!\n"
            + "!" * 78 + "\n"
        )
