"""Turn simulated objects into PickTargets (ground truth, or from vision)."""

from __future__ import annotations

import numpy as np

from robot.transforms import quat_to_rot
from sim.env import SimEnv
from sim.objects import ObjectSpec
from tasks.pick_place import PickTarget


def target_from_sim(env: SimEnv, obj: ObjectSpec) -> PickTarget:
    pos, quat = env.object_pose(f"obj_{obj.name}")
    # Fingers close along the object's local y axis (see ObjectSpec.grasp_width).
    y_axis = quat_to_rot(quat).as_matrix()[:, 1]
    yaw = float(np.arctan2(y_axis[1], y_axis[0])) + obj.grasp_yaw_offset
    return PickTarget(
        x=float(pos[0]), y=float(pos[1]), z_center=float(pos[2]),
        height=obj.height, width=obj.grasp_width, yaw=yaw, name=obj.name,
    )
