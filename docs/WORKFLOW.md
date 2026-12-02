# Team, network & robot-laptop workflow

```
                         (no internet unless you give it an uplink)
   ┌──────────── team router (our own, private LAN, DHCP) ────────────┐
   │ Wi-Fi / Ethernet                                                  │
 MacBook        Windows laptops        Ubuntu laptop #2 (backup)    Ubuntu ROBOT laptop
 (sim, CAD,     (sim, CAD, vision)                                  ├─ Wi-Fi or USB-Ethernet → team router
  vision)                                                           └─ built-in Ethernet ── DIRECT CABLE ── FR3 Control box
                                                                       static 172.16.0.1/24              (FCI, 172.16.0.2)
```

**Golden rule: robot control traffic goes over ONE direct Ethernet cable from the
robot laptop to the FR3 Control box.** FCI runs a 1 kHz control loop and needs
sub-millisecond latency. Never route it through the team router, a switch you don't
control, or Wi-Fi.

---

## 1. Robot laptop setup (Ubuntu 22.04 / 24.04, x86_64)

> If the organizers provide their own control PC that is already set up for the
> FR3, **use theirs**. Clone this repo there (`git clone` or a USB stick), run
> `uv sync --extra robot`, then `scripts/robot_check.py`.

### 1.1 Install (do this at home, with internet)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # installs uv
git clone <our repo url> ~/GetAGrip && cd ~/GetAGrip
uv sync --extra robot                                    # includes pylibfranka (Linux x86_64 wheels)
uv run python scripts/fetch_assets.py                    # MuJoCo models into ~/.cache (offline later!)
uv run pytest                                            # everything should pass
```
pylibfranka wheels need glibc ≥ 2.34 (Ubuntu 22.04+). On 20.04, build pylibfranka
from source (see the libfranka repo, `pylibfranka/README`).

**Version compatibility:** libfranka (bundled in pylibfranka) must match the robot's
*system version* (shown in Desk → Settings → System). Official matrix (excerpt):
libfranka ≥ 0.18.0 ↔ system ≥ 5.9.0; ≥ 0.15.0 ↔ ≥ 5.7.2; ≥ 0.14.1 ↔ ≥ 5.7.0;
≥ 0.13.3 ↔ ≥ 5.5.0. Full table:
<https://frankarobotics.github.io/docs/compatibility.html>. If the robot runs an older
system version, pin an older pylibfranka (`uv add "pylibfranka==<ver>"`) or ask the organizers.
An `IncompatibleVersionException` on connect means exactly this.

### 1.2 Static IP on the direct robot interface
Franka's default: Control box FCI/shop-floor port = `172.16.0.2`, your PC =
`172.16.0.1/24`. **TODO(venue): confirm the robot IP with the organizers / Desk.**
Plug the cable into the **Control box** LAN port (not the arm base).

```bash
ip link                                   # find the wired interface, e.g. enp3s0 / eno1
IF=enp3s0
sudo nmcli con add type ethernet ifname $IF con-name franka-direct \
     ipv4.method manual ipv4.addresses 172.16.0.1/24 ipv4.never-default yes ipv6.method disabled
sudo nmcli con up franka-direct
ping -c 5 172.16.0.2                      # want < 1 ms
```
`ipv4.never-default yes` stops the laptop from trying to reach the internet through
the robot cable. (GUI alternative: Settings → Network → Wired → IPv4 → Manual.)

Then open Desk in a browser at `https://172.16.0.2`, unlock the joints and
**activate FCI** (menu in Desk; required since system 4.2.0). Keep the external
activation / stop device in hand whenever the robot is in FCI mode.

### 1.3 Real-time kernel (preferred) or `--no-rt` (fallback)
libfranka by default (`RealtimeConfig.kEnforce`) needs a PREEMPT_RT kernel and RT
permissions:
* Ubuntu 22.04/24.04: `sudo pro attach` (free personal token) then
  `sudo pro enable realtime-kernel`, reboot, choose the `-realtime` kernel.
  Or build a PREEMPT_RT kernel as described in the Franka docs (takes long, do it at home).
* RT permissions (from the Franka docs):
  ```bash
  sudo addgroup realtime && sudo usermod -a -G realtime $(whoami)
  sudo tee -a /etc/security/limits.conf <<'EOF'
  @realtime soft rtprio 99
  @realtime soft priority 99
  @realtime soft memlock 102400
  @realtime hard rtprio 99
  @realtime hard priority 99
  @realtime hard memlock 102400
  EOF
  ```
  Log out and in again. `ulimit -r` should print 99.
* Optional: `sudo cpupower frequency-set -g performance` (governor)

**No RT kernel?** Every robot script accepts `--no-rt`, which maps to
`RealtimeConfig.kIgnore`. It works on any Ubuntu laptop but the loop may miss
packets (`communication_constraints_violation` reflexes). Mitigate: low speed
(default 0.1), laptop on mains power, close the browser/IDE indexers, no Wi-Fi
scanning (`nmcli radio wifi off` if you use USB-Ethernet for the team LAN).

### 1.4 Check
```bash
uv run python scripts/robot_check.py --robot-ip 172.16.0.2
uv run python scripts/gripper_test.py --backend real --dry-run
uv run python scripts/gripper_test.py --backend real --no-rt        # fingers move!
uv run python scripts/pick_place.py --backend real --dry-run --x 0.5 --y 0 --width 0.05 --height 0.05
```

---

## 2. Backups (things WILL break)

1. **Two Ubuntu laptops prepared** identically (repo + `uv sync --extra robot` +
   `fetch_assets.py` + static-IP connection profile created). Swapping = move one cable.
2. **No RT kernel on the backup?** Use `--no-rt`.
3. **Last resort: bootable Ubuntu USB stick** (24.04, "persistent" install with e.g.
   a full install onto a USB SSD) with this repo, uv, the `.venv` and `~/.cache/robot_descriptions`
   already on it. Boot any x86 laptop from it.
4. **Franka Desk always works without our code**: from any laptop on the
   robot cable, open `https://172.16.0.2`. You can jog the arm (hand-guiding with
   the pilot buttons), open/close the gripper and build simple "Apps" pipelines.
   That is enough to demo a fingertip design even if all software fails.
5. Keep a copy of the repo on a USB stick (`git bundle create getagrip.bundle --all`).

---

## 3. Team network (our router)

* Our router = private LAN for all 4 laptops. This avoids venue Wi-Fi with
  **client isolation** (laptops can't see each other) and captive portals.
* The **robot laptop joins the team LAN via Wi-Fi or a second Ethernet (USB adapter)**,
  separate from its direct robot cable. Make sure the robot-cable profile has
  `ipv4.never-default yes` and that the team LAN does NOT use 172.16.0.0/24.
* ⚠️ **Never plug our router (it runs DHCP) into the organizers' network** without
  asking. A second DHCP server can take down the venue network, including the
  other teams' robots. If you need an uplink, ask the organizers which port and use
  the router's WAN port only.
* The router has **no internet unless it has an uplink**. Install everything before
  the event: `uv sync --all-extras` on each machine (or at least the default set),
  `scripts/fetch_assets.py`, Cura + printer profiles, VS Code extensions. A full `.venv`
  can be copied between machines of the same OS if needed.
* Give the robot laptop a fixed DHCP lease on the router, or use mDNS: `robot-laptop.local`.

---

## 4. Developing from Mac / Windows

Work in **sim locally** (`--backend sim`), then run on the robot laptop in one of two ways:

### A. Git push/pull (simple, recommended)
```bash
git push                                     # on your laptop (to GitHub, or to a bare repo on the robot laptop)
uv run python scripts/deploy.py --host gag@robot-laptop.local \
    --run "scripts/pick_place.py --backend real --dry-run --x 0.5 --y 0 --width 0.05 --height 0.05"
```
`deploy.py` does `ssh host "cd ~/GetAGrip && git pull --ff-only && uv run python <script>"`.
Without internet, push to the robot laptop directly:
```bash
# once, on the robot laptop:  git init --bare ~/getagrip.git
git remote add robot gag@robot-laptop.local:getagrip.git
git push robot main
# on the robot laptop: cd ~/GetAGrip && git pull robot main  (deploy.py --remote robot does this)
```

### B. VS Code Remote-SSH into the robot laptop (edit + run directly on it)
On the Ubuntu robot laptop:
```bash
sudo apt install openssh-server
sudo systemctl enable --now ssh
hostname -I              # its IP on the team LAN (first address usually); or use <hostname>.local
```
On your laptop: install the VS Code extension **Remote - SSH**, then
`F1 → Remote-SSH: Connect to Host… → gag@<ip>`. Windows 10/11 has an OpenSSH client
built in. Set up keys once so you don't type passwords:
```bash
ssh-keygen -t ed25519            # if you have no key yet
ssh-copy-id gag@<ip>             # Windows: type %USERPROFILE%\.ssh\id_ed25519.pub | ssh gag@<ip> "cat >> ~/.ssh/authorized_keys"
```
Only ONE person drives the robot at a time: say it out loud, and the driver holds the stop button.

---

## 5. If the organizers require ROS 2 (`franka_ros2`)

We deliberately don't use ROS. If the setup forces it, add `robot/ros2_backend.py`
with a `Ros2Backend(Robot)` implementing the same primitives:
* `_read_q()` ← subscribe to `/joint_states` (or `franka_robot_state_broadcaster`)
* `_execute(traj)` ← send the sampled trajectory as a `FollowJointTrajectory` action to the
  joint trajectory controller (or publish to a position controller at the control rate)
* `gripper_move/grasp` ← the `franka_gripper` `Move` / `Grasp` actions
* register it in `robot/factory.py` as `--backend ros2`.
The planning code (IK, trajectories, safety box) and all demos stay unchanged.
