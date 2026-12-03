"""Halberd gripper: PC client importable, firmware project consistent with Dwengo's board def."""

import json
from pathlib import Path

FW = Path(__file__).resolve().parents[1] / "firmware" / "halberd"


def test_client_importable():
    from airo_robots.grippers import GenericHalberdGripper, HalberdBLEGripper  # noqa: F401
    import bleak  # noqa: F401


def test_board_definition_matches_dwengo():
    board = json.loads((FW / "boards" / "halberd.json").read_text())
    b = board["build"]
    assert b["mcu"] == "nrf52840" and b["variant"] == "halberd"
    assert b["arduino"]["ldscript"] == "nrf52840_s140_v6.ld"          # UF2 bootloader + S140 6.1.1
    assert b["softdevice"]["sd_version"] == "6.1.1"
    assert ["0xD3E0", "0x0E5B"] in b["hwids"]
    ini = (FW / "platformio.ini").read_text()
    assert "board = halberd" in ini and "GRIPPER_NAME" in ini


def test_check_script_vid_matches_board():
    import importlib.util, sys
    sys.path.insert(0, str(FW.parents[1] / "scripts"))
    spec = importlib.util.spec_from_file_location("halberd_check", FW.parents[1] / "scripts" / "halberd_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    board = json.loads((FW / "boards" / "halberd.json").read_text())
    assert all(int(vid, 16) == mod.HALBERD_VID for vid, _ in board["build"]["hwids"])


# --- robot/halberd_gripper.py (two-finger helpers) against a fake BLE gripper -------------------
import pytest  # noqa: E402
from airo_robots.grippers.hardware.halberd_ble.client import CommandStatus  # noqa: E402
from airo_robots.grippers.hardware.halberd_ble.protocol import AxisDescriptor  # noqa: E402

from robot.halberd_gripper import HalberdFingers  # noqa: E402


class FakeClient:
    def __init__(self, gripper, fail=False):
        self.g, self.fail, self.is_connected, self.sent = gripper, fail, True, []

    def move_axes(self, targets):
        self.sent.append(dict(targets))
        if not self.fail:
            self.g.pos.update(targets)  # instant "arrival"
        return len(self.sent)

    def is_command_terminal(self, seq):
        return True

    def command_status(self, seq):
        return CommandStatus.FAILED if self.fail else CommandStatus.DONE


class FakeGripper:
    def __init__(self, axes=((0, 0.0, 100.0), (1, 0.0, 100.0)), fail=False):
        self.axes = tuple(AxisDescriptor(i, lo, hi, 400.0) for i, lo, hi in axes)
        self.pos = {0: 0.0, 1: 0.0}
        self.client = FakeClient(self, fail)
        self.speeds = {}

    @property
    def positions(self):
        return (self.pos[0], self.pos[1])

    def set_speed(self, axis, speed):
        self.speeds[axis] = speed


def test_fingers_open_close_and_percent():
    g = FakeGripper()
    f = HalberdFingers(g)
    f.close_left()
    assert (f.left, f.right) == (100.0, 0.0)
    f.close_right()
    f.open_left()
    assert (f.left, f.right) == (0.0, 100.0)
    f.set_right(35)
    f.set_left(80)
    assert (f.left, f.right) == (80.0, 35.0)
    f.set_both(10, 90)
    assert g.client.sent[-1] == {0: 10.0, 1: 90.0}  # one command -> fingers move together
    f.open()
    assert (f.left, f.right) == (0.0, 0.0)
    f.set_speed(50)
    assert g.speeds == {0: 50.0, 1: 50.0}


@pytest.mark.parametrize("bad", [-1, 100.5, 250])
def test_fingers_reject_out_of_range(bad):
    f = HalberdFingers(FakeGripper())
    with pytest.raises(ValueError):
        f.set_left(bad)


def test_fingers_report_failed_move():
    f = HalberdFingers(FakeGripper(fail=True))
    with pytest.raises(RuntimeError):
        f.close_right()


def test_fingers_refuse_wrong_firmware():
    from airo_robots.grippers.hardware.halberd_ble.client import HalberdConnectionError

    with pytest.raises(HalberdConnectionError):
        HalberdFingers(FakeGripper(axes=((0, 0.0, 0.079),)))  # factory width-based firmware
