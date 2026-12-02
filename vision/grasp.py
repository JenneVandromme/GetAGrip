"""Detection (in table coordinates) -> grasp target for the pick-and-place task."""

from __future__ import annotations

from tasks.pick_place import PickTarget
from vision.detect import Detection


def grasp_from_detection(det: Detection, object_height: float, table_z: float = 0.0) -> PickTarget:
    """Top-down grasp across the object's short side.

    Height cannot be seen by a single 2D camera: pass it (measure it, or use RealSense
    depth). Width = short side of the fitted rectangle (= diameter for round objects).
    """
    if det.xy is None:
        raise ValueError("Call vision.detect.to_table(det, calib) first")
    return PickTarget(
        x=det.xy[0], y=det.xy[1], z_center=table_z + object_height / 2,
        height=object_height, width=det.width, yaw=det.closing_yaw, name=det.label,
    )
