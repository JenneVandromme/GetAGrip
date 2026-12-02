"""CAD: every design builds, exports a valid watertight STL, and loads as a sim fingertip."""

import pytest

from cad.fingertips import DESIGNS


@pytest.mark.parametrize("name", list(DESIGNS))
def test_design_exports_valid_stl(name, tmp_path):
    import trimesh

    from cad.export import export_design

    stl = export_design(name, out_dir=tmp_path)
    mesh = trimesh.load(stl)
    assert mesh.is_watertight, f"{name} STL is not watertight"
    assert mesh.volume > 100  # mm^3
    assert (tmp_path / f"{name}.json").exists()
    # gripping face at y=0, part extends towards +y (the finger)
    assert abs(mesh.bounds[0][1]) < 0.05 and mesh.bounds[1][1] > 1


def test_sweep_skips_infeasible(tmp_path):
    from cad.export import export_sweep

    paths = export_sweep(["vgroove.groove_angle=60,120"], out_dir=tmp_path)
    assert len(paths) == 1  # 60 deg is too deep for the default thickness


def test_fingertip_in_sim_grasps(tmp_path):
    from cad.export import export_design
    from robot.sim_backend import SimBackend
    from sim.objects import PRESETS
    from sim.scene import FingertipConfig, SceneConfig
    from sim.targets import target_from_sim
    from tasks.pick_place import pick_and_place

    stl = export_design("flat_ribbed", out_dir=tmp_path)
    obj = PRESETS["cube"]
    with SimBackend(scene=SceneConfig(objects=[(obj, (0.5, 0.0, None), 0.0)], fingertip=FingertipConfig(stl))) as r:
        r.env.wait(0.2)
        res = pick_and_place(r, target_from_sim(r.env, obj), None)
        assert res.grasp_reported and res.still_grasped_after_move, res
        assert r.env.object_pose("obj_cube")[0][2] > 0.1
