"""Tests for live vision / IPC bus / JSON target acquisition in scripts/test_grasp_flow.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

spec = importlib.util.spec_from_file_location("test_grasp_flow_mod", SCRIPTS / "test_grasp_flow.py")
tgf = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
spec.loader.exec_module(tgf)

from ipc.bus import BusServer, connect_bus  # noqa: E402
from tasks.hard_code_per_object import CupGraspPlan, LidOnCupPlan, ScrapeGraspConfig, ScrapeGraspPlan  # noqa: E402
from ui.programs import PROGRAMS  # noqa: E402
from vision.api import SeenObject  # noqa: E402
from vision.node import SERVICE_SCAN_OBJECTS  # noqa: E402


def _make_args(**overrides):
    defaults = dict(
        flow="scrape",
        object="bord",
        xy=None,
        cup_xy=None,
        table_z=None,
        yaw_deg=None,
        camera=None,
        bus=False,
        bus_addr=None,
        from_json=None,
        calib=None,
        seg="yoloe",
        conf=0.35,
        frames=1,
        workspace=[-0.8, 0.8, -1.0, 0.8],
        roi=None,
        no_roi=False,
        hover_mm=20.0,
        no_lift=False,
        no_arm=False,
        sim=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _fake_seen(label: str, x: float, y: float, z_top: float = -0.05, table_z: float = -0.07, yaw: float | None = None):
    T = np.eye(4, dtype=float)
    T[:3, 3] = [x, y, z_top]
    return SeenObject(label, 0.92, T, (0.18, 0.18, z_top - table_z), yaw, table_z, np.zeros((4, 2)), 1.0)


def test_ui_grasp_test_variants_use_live_camera_not_json():
    prog = next(p for p in PROGRAMS if p["id"] == "grasp_test")
    assert prog["variants"]
    for v in prog["variants"]:
        assert "--from-json" not in v["args"], f"Variant {v['label']!r} still hardcodes --from-json"


def test_acquire_objects_from_running_ipc_perception_node():
    sample = [
        _fake_seen("paper_plate", 0.10, -0.45),
        _fake_seen("coffee_cup", 0.22, -0.48, z_top=0.04),
    ]
    with BusServer("127.0.0.1", 0) as srv:
        with connect_bus(srv.addr_str, name="fake-perception", auto_start=False) as provider:
            provider.register_service(SERVICE_SCAN_OBJECTS, lambda params: [o.to_dict() for o in sample])
            args = _make_args(flow="scrape", object="bord", bus_addr=srv.addr_str, sim=False)
            objs = tgf._acquire_objects(args)
            assert objs is not None
            assert [o.label for o in objs] == ["paper_plate", "coffee_cup"]
            plan = tgf._build_plan(args, "bord", arm_xy=[0.0, -0.2], cfg=ScrapeGraspConfig(), objs=objs)
            assert isinstance(plan, ScrapeGraspPlan)
            assert np.allclose(plan.center_xy, [0.10, -0.45])


def test_acquire_objects_sim_camera_without_objects_json(tmp_path, monkeypatch):
    monkeypatch.setenv("GETAGRIP_SIM_SCENE", str(tmp_path / "sim_scene.json"))
    args = _make_args(flow="cup", object=None, sim=True)
    objs = tgf._acquire_objects(args)
    assert objs is not None
    assert any(o.label == "coffee_cup" for o in objs)
    plan = tgf._build_plan(args, "cup", arm_xy=[0.0, 0.0], cfg=ScrapeGraspConfig(), objs=objs)
    assert isinstance(plan, CupGraspPlan)

    # lid2 with --xy uses manual lid XY + live detected sim coffee_cup
    lid_args = _make_args(flow="lid2", object="lid", xy=[-0.02, -0.32], sim=True)
    lid_plan = tgf._build_plan(lid_args, "lid", arm_xy=[0.0, 0.0], cfg=ScrapeGraspConfig(), objs=objs)
    assert isinstance(lid_plan, LidOnCupPlan)
    assert np.allclose(lid_plan.center_xy, [-0.02, -0.32])

    # lid2 without --xy also works automatically if vision detects a lid
    objs_with_lid = list(objs) + [_fake_seen("lid", 0.05, -0.32, z_top=-0.058)]
    lid_auto_args = _make_args(flow="lid2", object="lid", sim=True)
    lid_auto_plan = tgf._build_plan(lid_auto_args, "lid", arm_xy=[0.0, 0.0], cfg=ScrapeGraspConfig(), objs=objs_with_lid)
    assert isinstance(lid_auto_plan, LidOnCupPlan)
    assert np.allclose(lid_auto_plan.center_xy, [0.05, -0.32])


def test_manual_xy_skips_camera():
    args = _make_args(flow="scrape", object="bord", xy=[0.12, -0.42])
    assert tgf._acquire_objects(args) is None
    plan = tgf._build_plan(args, "bord", arm_xy=[0.0, 0.0], cfg=ScrapeGraspConfig(), objs=None)
    assert isinstance(plan, ScrapeGraspPlan)
    assert np.allclose(plan.center_xy, [0.12, -0.42])


def test_missing_from_json_gives_actionable_error(tmp_path):
    missing = tmp_path / "does_not_exist.json"
    args = _make_args(from_json=str(missing))
    with pytest.raises(SystemExit, match="Omit --from-json"):
        tgf._acquire_objects(args)
