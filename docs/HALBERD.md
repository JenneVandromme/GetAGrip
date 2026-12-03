# Halberd gripper wrist (Dwengo Grip-IT)

The **Halberd** is Dwengo's gripper wrist board: an **nRF52840** (Bluetooth LE) that drives the
gripper's servos (FS90MG on `SERVO_0..3`) and reads the sensor sleeve (pressure + VL53L4CD
time-of-flight). It mounts on the arm through the Halberd flange + bayonet connector.

```
 our PC ──BLE (Airo Gripper Protocol)──▶ Halberd ──PWM──▶ servos ──▶ fingers
   │  robot/halberd_gripper.py (HalberdFingers)   ▲
   └──USB-C (flash firmware, serial log, calibration)──┘
```

**Current state (2026-12-03)**
- Our board runs the two-finger BLE firmware `src/main.cpp`, advertising as **MEGAGRIPPER**.
- Left finger = servo on **SERVO 1**, right finger = servo on **SERVO 2**.
- Calibrated: left open 0° / closed 150°, right open 0° / closed 150° (500-2500 µs scale; closed raised from
  144/145 on 2026-12-03 after a hardware change),
  in `firmware/halberd/include/fingers_calibration.h`.
- Teammates control it from Python with `HalberdFingers` (§5): open/close each finger, or 0-100 %.
- The factory firmware is backed up in `firmware/halberd/factory/` (§3).

| What | Where |
|---|---|
| Firmware (PlatformIO) | `firmware/halberd/` → `src/main.cpp` |
| Board def / pin map | `firmware/halberd/boards/halberd.json`, Dwengo variant (fetched into `.dwengo/`) |
| Gripper firmware library | `HalberdGripper` (+ `HalberdGripperSensor`), from Dwengo's nRF52 core 1.0.1 |
| BLE protocol spec | `firmware/halberd/.dwengo/libraries/HalberdGripper/PROTOCOL.md` (after first build) |
| PC client | `robot/halberd_gripper.py` → `HalberdFingers` (built on airo-robots `GenericHalberdGripper`) |
| Check / smoke test | `scripts/halberd_check.py` |
| Finger helpers (Python) | `robot/halberd_gripper.py` → `HalberdFingers` |
| Finger calibration | `scripts/halberd_calibrate.py` + `firmware/halberd/include/fingers_calibration.h` |

Sources: [participant briefing](https://beaded-pineapple-898.notion.site/Get-a-Grip-with-Dwengo-Participant-briefing-41bd61b47ae28146a176c4190e6ebcc2),
[Grip-IT lessons](https://www.dwengo.org/gripit/) (NL),
[dwengo_nrf52_core](https://github.com/dwengovzw/dwengo_nrf52_core),
[airo-mono Halberd driver](https://github.com/airo-ugent/airo-mono/blob/main/airo-robots/airo_robots/grippers/hardware/halberd_ble.md).

## 1. Setup (once, WITH internet; any OS)

```bash
uv sync --all-extras                       # or at least: uv sync  (airo-robots[halberd] + PlatformIO are included)
uv run pio run -d firmware/halberd         # first build downloads the ARM toolchain + Dwengo core (~3 min)
```
Both end up in caches (`~/.platformio`, `firmware/halberd/.dwengo`), so later builds work offline.
`make setup` does both on macOS/Linux.

**Linux only:** let your user flash over USB (also stops ModemManager from grabbing the port):
```bash
sudo cp firmware/halberd/99-halberd.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger     # then replug the board
```
**Windows:** no driver needed (USB CDC). **macOS:** nothing to do; allow Bluetooth for your terminal
(System Settings → Privacy & Security → Bluetooth) the first time.

## 2. Is it alive?

Plug in USB-C (or power the board) and:
```bash
uv run python scripts/halberd_check.py                          # USB + BLE scan, lists grippers
uv run python scripts/halberd_check.py --name MEGAGRIPPER          # connect, print specs, blink LED
uv run python scripts/halberd_check.py --name MEGAGRIPPER --move   # close + open each finger (fingers move!)
```
A connected gripper **stops advertising**: if a teammate is connected, you won't see it.
Boards from Dwengo come with the example firmware, advertising as `my-first-gripper`.

## 3. Flash our firmware

Set a **unique** `GRIPPER_NAME` in `firmware/halberd/platformio.ini` (several teams' grippers are in the
same room), then pick either way:

**A. PlatformIO upload over USB (recommended)**: auto-resets into the bootloader:
```bash
uv run pio run -d firmware/halberd -t upload
uv run pio device monitor -d firmware/halberd                  # serial log (115200)
```

**B. Drag-and-drop UF2** (if upload fails, or no rights on the machine):
double-tap the button on the Halberd → a USB drive **HALBERD** appears → copy
`firmware/halberd/.pio/build/halberd/firmware.uf2` onto it. The board reboots into the new program
(an "unexpectedly removed" warning is normal). A single tap just resets the board.

The `.uf2` from DwenguinoBlockly (https://blockly.dwengo.org, select board *Halberd*) installs the
same way, so Blockly and PlatformIO firmware can be swapped freely. Never flash a bootloader or
SoftDevice, only applications (the board ships with UF2 bootloader + S140 6.1.1).

**Back to factory firmware:** our board's original program is backed up in
`firmware/halberd/factory/`: double-tap → copy `factory_app_only.uf2` onto HALBERD
(details in that folder's README). Back up a new board the same way before its first flash: double-tap,
then copy `CURRENT.UF2` *from* the HALBERD drive.

PlatformIO may print *"Please install 99-platformio-udev.rules"*: harmless, our rule covers the Halberd.

## Servos: wiring + test

The 4×3 header on the right edge of the board (labels **SERVO 0 1 2 3**) takes four servos, one per row.
Per row, outer edge → inside: **Gnd** (brown wire), **5V** (red), **PWM** (orange/yellow). Plug in with the
board unpowered, brown wire to the board edge. In code the rows are `SERVO_0`..`SERVO_3`
(the gripper firmware uses `SERVO_1` + `SERVO_2`). If the board resets or the servos jitter, USB
can't supply enough current: power the board through its supply input as the mentors instruct.

Test sketch `servo_test` (replaces the gripper firmware until you re-flash it): each servo sweeps
for 20 s in turn (LED red = servo 1, blue = servo 2).
```bash
uv run pio run -d firmware/halberd -e servo_test -t upload
uv run pio run -d firmware/halberd -t upload                   # back to MEGAGRIPPER
```

## 4. Writing firmware

`src/main.cpp` is our two-finger firmware (see §5), built on Dwengo's `parallel_gripper_servo` example.
The library pattern:

```cpp
gripper.configureAxis(0, WIDTH_MIN, WIDTH_MAX, MAX_SPEED);   // what the PC sees as width range
gripper.definePose("open", openPose);  gripper.onOpen([]{ ... });
gripper.configureSensor(0, "force", "N", 0.0, 250.0);         // optional sensor channels
gripper.begin(GRIPPER_NAME);                                  // starts BLE advertising
// loop(): move servos, then
gripper.reportPosition(0, currentWidth);  gripper.reportSensor(0, value);  gripper.update();
```
More examples after the first build in `firmware/halberd/.dwengo/libraries/HalberdGripper/examples/`
(`..._with_sensors`, `..._with_sensors_pid` for pressure-regulated closing) and
`HalberdGripperSensor/examples/` (`read_pressure_and_distance`, `i2c_debug_scan`).
To try one without losing our firmware, copy it into `examples/<name>/` and add an env like `[env:servo_test]` in `platformio.ini`. Pin names (`SERVO_0..3`, `LED_R/G/B`, `PIN_BUTTON1`,
`PIN_A0..7`, Wire / Wire1) come from the Dwengo `halberd` variant.

## 5. Controlling the fingers from Python (MEGAGRIPPER)

Our firmware (`src/main.cpp`) drives two fingers independently: **left = `SERVO_1`, right = `SERVO_2`**.
Each finger has a position in **% : 0 = fully open, 100 = fully closed**.

```python
from robot.halberd_gripper import HalberdFingers

with HalberdFingers.connect("MEGAGRIPPER") as g:   # scans ~5 s, disconnects at the end
    g.close_left();  g.open_left()                  # each call waits until the finger arrives
    g.close_right(); g.open_right()
    g.set_left(40)                                  # 0..100 %
    g.set_right(75)
    g.set_both(60, 60)                              # both fingers in one move
    g.open(); g.close()                             # both fully open / closed
    g.set_speed(50)                                 # % of full travel per second (default 100)
    print(g.left, g.right)                          # current positions in %
    g.close_left(wait=False)                        # don't wait (returns immediately)
```
Values outside 0..100 raise `ValueError`; a move that doesn't finish raises. `g.stop()` freezes both
fingers; losing the BLE connection does the same.

### Calibrating "fully open" / "fully closed"

What 0 % and 100 % mean is set **per finger in the firmware**, in `firmware/halberd/include/fingers_calibration.h` (`LEFT_OPEN_DEG`, `LEFT_CLOSED_DEG`, `RIGHT_OPEN_DEG`,
`RIGHT_CLOSED_DEG`, plus servo pins and pulse range; default/max speed is in `src/main.cpp`). Current values (left 0/150, right 0/150, on a 500-2500 us scale; 150 set by the team after a hardware change) were measured on
our build on 2026-12-03. Re-check after any mechanical change (e.g. re-seating a gear):

1. USB cable in, then `uv run python scripts/halberd_calibrate.py`
2. Move each servo in small steps: `l 10`, `l +5`, `r 100`, `r -2`, ... Note the angle where the finger is
   fully open and where it is just fully closed (stop before the servo strains / buzzes).
   An open angle larger than the closed angle is fine (mirrored servo).
3. Put the four angles in `include/fingers_calibration.h`, then `make flash`.
4. `uv run python scripts/halberd_check.py --name MEGAGRIPPER --move` closes and opens each finger.

Typing `?` in the calibration tool prints the calibration that is currently flashed. Servos moved by the
tool stay at that raw angle until the next BLE move of that finger or a reset.

Other designs (generic, any number of axes/poses): airo-robots `GenericHalberdGripper`
(`move_axes`, `move_pose`); the factory example's width-based firmware works with `HalberdBLEGripper`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Not in scan | Powered? Connected to someone else's PC (then it doesn't advertise)? Tap reset once. |
| Two grippers with the same name | `AmbiguousGripperError`: use `--address`, and give yours a unique `GRIPPER_NAME`. |
| `pio ... -t upload`: permission denied / port busy (Linux) | Install the udev rule (§1), replug. Close any serial monitor. |
| Upload never finds the bootloader | Double-tap the button, then run the upload again, or use the UF2 way. |
| BLE errors on Linux | `systemctl status bluetooth`, `rfkill unblock bluetooth`. |
| First build fails offline | The first `pio run` needs internet (toolchain + Dwengo core download). |
| Upload says `could not open port /dev/ttyS0` | The Halberd isn't on USB (PlatformIO picked another port). Replug; use a **data** USB-C cable, not charge-only. |
| Finger doesn't fully open/close | Recalibrate (§5) after any mechanical change; check the servo horn/gear sits at the right tooth. |
| `HalberdFingers.connect` says no two 0-100 % axes | The board runs other firmware (factory, servo_test): `make flash`. |
