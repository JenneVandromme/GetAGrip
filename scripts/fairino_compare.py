"""How close is the simulated Fairino FR3 to the real one? Compare + calibrate. Offline, no robot needed.

    uv run python scripts/fairino_compare.py fk   sim/fairino/reference/real_<ts>.json          # kinematics
    uv run python scripts/fairino_compare.py fk   sim/fairino/reference/real_<ts>.json --fit    # + fit & save
    uv run python scripts/fairino_compare.py traj sim/fairino/reference/traj_real_<name>_<ts>.json [--fit]

fk:   for every joint configuration the REAL controller computed (GetForwardKin, captured with
      fairino_capture.py), compute the TCP pose in the MuJoCo model and report position error [mm] and
      orientation error [deg]. --fit fits flange offset, base height/yaw and per-joint zero offsets
      (least squares) and writes them to sim/fairino/calibration.json.
traj: for every move in a real `fairino_teach.py play --log` log, simulate the same move with the sim's
      MoveJ planner and compare duration, start latency and the joint path (RMS over time). --fit fits
      max joint velocity / acceleration / latency and writes them to calibration.json. Logs at two or
      more --speed values make the speed scaling identifiable.
"""

from __future__ import annotations

import _common  # noqa: F401

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from sim.fairino.model import CALIBRATION_FILE, JOINTS, build_model, load_calibration, pose_to_matrix
from sim.fairino.planner import plan_movej


# ----------------------------------------------------------------------------------------------- FK
class _RawFK:
    """FK to the wrist3 body with base/offset parameters applied outside MuJoCo (fast for fitting)."""

    def __init__(self):
        cal0 = load_calibration()
        cal0.update(base_z_m=0.0, base_yaw_deg=0.0, joint_offset_deg=[0] * 6, joint_sign=[1] * 6)
        self.m = build_model(cal0, table=False)
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.jnt_qposadr[self.m.joint(j).id] for j in JOINTS]
        self.bid = self.m.body("wrist3_link").id

    def tcp(self, q_deg, p: dict, T_tool: np.ndarray) -> np.ndarray:
        self.d.qpos[self.qadr] = np.radians(np.asarray(p["joint_sign"]) * np.asarray(q_deg) + p["joint_offset_deg"])
        mujoco.mj_kinematics(self.m, self.d)
        T = np.eye(4)
        T[:3, :3] = self.d.xmat[self.bid].reshape(3, 3)
        T[:3, 3] = self.d.xpos[self.bid]
        Tb = np.eye(4)
        Tb[:3, :3] = Rotation.from_euler("z", p["base_yaw_deg"], degrees=True).as_matrix()
        Tb[2, 3] = p["base_z_m"]
        Tf = np.eye(4)
        Tf[2, 3] = p["flange_offset_m"]
        return Tb @ T @ Tf @ T_tool


def _errors(fk: _RawFK, samples, p, T_tool):
    pos, rot = [], []
    for s in samples:
        T_real = pose_to_matrix(s["tcp_pose_mm_deg"])
        T_sim = fk.tcp(s["joints_deg"], p, T_tool)
        pos.append(1000 * (T_sim[:3, 3] - T_real[:3, 3]))
        rot.append(Rotation.from_matrix(T_real[:3, :3].T @ T_sim[:3, :3]).as_rotvec(degrees=True))
    return np.array(pos), np.array(rot)


def _report_fk(label, pos, rot):
    pn, rn = np.linalg.norm(pos, axis=1), np.linalg.norm(rot, axis=1)
    print(f"{label:>10}: position error mean {pn.mean():6.2f} mm  95% {np.percentile(pn, 95):6.2f}  max {pn.max():6.2f} | "
          f"orientation mean {rn.mean():5.3f} deg  max {rn.max():5.3f}")
    return pn, rn


def cmd_fk(args):
    ref = json.loads(Path(args.file).read_text())
    samples = [s for s in ref["fk_samples"] if s["tcp_pose_mm_deg"] is not None]
    cal = load_calibration()
    tool = ref.get("tcp_offset_mm_deg") or cal["tool_offset_mm_deg"]
    if ref.get("tcp_offset_mm_deg") and not np.allclose(tool, cal["tool_offset_mm_deg"]):
        print(f"NOTE: the controller's active tool offset {tool} differs from calibration.json "
              f"{cal['tool_offset_mm_deg']}; using the controller's.")
    T_tool = pose_to_matrix(tool)
    print(f"{len(samples)} FK samples from {args.file} (captured {ref.get('captured')}, tool {tool})")
    fk = _RawFK()
    pos, rot = _errors(fk, samples, cal, T_tool)
    pn, _ = _report_fk("current", pos, rot)
    worst = np.argsort(pn)[-3:][::-1]
    for i in worst:
        print(f"            worst: q={np.round(samples[i]['joints_deg'], 1)}  err {pn[i]:.2f} mm")
    if not args.fit:
        return

    # base yaw and the joint-1 offset are the same rotation about z: try yaw 0 / 180 (UR-style arms are
    # often mounted rotated 180 deg) and fit the rest as joint offsets.
    names = ["flange_offset_m", "base_z_m"] + [f"off_j{i + 1}" for i in range(6)]
    x0 = np.array([cal["flange_offset_m"], cal["base_z_m"], *cal["joint_offset_deg"]], float)
    best = None
    for yaw in (0.0, 180.0):
        def resid(x, yaw=yaw):
            p = dict(cal, flange_offset_m=x[0], base_z_m=x[1], base_yaw_deg=yaw, joint_offset_deg=list(x[2:]))
            ps, rs = _errors(fk, samples, p, T_tool)
            return np.concatenate([ps.ravel(), 5.0 * rs.ravel()])  # 1 deg ~ 5 mm weight

        r = least_squares(resid, x0, x_scale=[0.01, 0.01, 1, 1, 1, 1, 1, 1])
        if best is None or r.cost < best[0].cost:
            best = (r, yaw)
    r, yaw = best
    x = r.x
    p = dict(cal, flange_offset_m=float(x[0]), base_z_m=float(x[1]), base_yaw_deg=yaw,
             joint_offset_deg=[float(v) for v in x[2:]], tool_offset_mm_deg=[float(v) for v in tool])
    pos, rot = _errors(fk, samples, p, T_tool)
    _report_fk("fitted", pos, rot)
    print(f"            base_yaw_deg      {yaw:.1f}")
    for n, v in zip(names, x):
        print(f"            {n:16} {v: .5f}")
    if args.dry:
        print("(--dry: calibration.json not changed)")
        return
    p["fitted"] = sorted(set(cal.get("fitted", [])) | {f"kinematics from {Path(args.file).name}"})
    if ref.get("soft_limits_deg"):
        p["soft_limits_deg"] = ref["soft_limits_deg"]
    CALIBRATION_FILE.write_text(json.dumps(p, indent=2) + "\n")
    print(f"Saved {CALIBRATION_FILE}")


# --------------------------------------------------------------------------------------------- traj
def _moves(log):
    """Split a real log into moves: (t_cmd, q_start, q_target, t_onset, t_settle, times, joints)."""
    S = np.asarray(log["samples"], float)
    t, Q = S[:, 0], S[:, 1:7]
    ev = log["events"]
    starts = [e for e in ev if e["kind"] == "move_start"]
    dones = [e for e in ev if e["kind"] == "move_done"]
    out = []
    for k, (es, ed) in enumerate(zip(starts, dones)):
        t_end = min(ed["t"] + 0.5, starts[k + 1]["t"] if k + 1 < len(starts) else np.inf)
        sel = (t >= es["t"]) & (t < t_end)
        if sel.sum() < 5:
            continue
        ts, qs = t[sel], Q[sel]
        q0, q1 = qs[0], np.asarray(es["target_deg"], float)
        moved = np.abs(qs - q0).max(axis=1) > 0.05
        settled = np.abs(qs - q1).max(axis=1) < 0.05
        if not moved.any():
            continue
        t_on = ts[np.argmax(moved)]
        after = np.where(settled & (ts >= t_on))[0]
        t_set = ts[after[0]] if len(after) else ts[-1]
        out.append(dict(t_cmd=es["t"], q0=q0, q1=q1, t_on=t_on, t_set=t_set, ts=ts, qs=qs))
    return out


def _measured_duration(ts, qs, q0, q1, tol=0.05):
    moved = np.abs(qs - q0).max(axis=1) > tol
    settled = np.abs(qs - q1).max(axis=1) < tol
    if not moved.any():
        return 0.0
    i_on = int(np.argmax(moved))
    after = np.where(settled & (np.arange(len(ts)) >= i_on))[0]
    return float((ts[after[0]] if len(after) else ts[-1]) - ts[i_on])


def _sim_move_error(mv, vel_pct, speed_pct, mj, latency=None):
    """Simulate one move and compare the joint path. Aligned on the motion ONSET (the delay between our
    command and the onset varies with host-side work, so it is reported separately as latency)."""
    plan = plan_movej(mv["q0"], mv["q1"], vel_pct, speed_pct, mj)
    t_th = 0.0  # when the plan itself crosses the 0.05 deg onset threshold
    for x in np.linspace(0, max(plan.duration, 1e-3), 400):
        if np.abs(plan.sample(x)[0] - mv["q0"]).max() > 0.05:
            t_th = x
            break
    tt = mv["ts"] - mv["t_on"] + t_th
    q_sim = np.array([plan.sample(x)[0] for x in tt])
    rms = float(np.sqrt(np.mean((q_sim - mv["qs"]) ** 2)))
    return plan.duration, rms, q_sim


def cmd_traj(args):
    logs = [json.loads(Path(f).read_text()) for f in args.files]
    cal = load_calibration()
    mj = dict(cal["movej"])
    allmoves = []
    for f, log in zip(args.files, logs):
        mv = _moves(log)
        print(f"{Path(f).name}: {len(mv)} moves, speed {log['speed_pct']}%, MoveJ vel {log['movej_vel_pct']}%")
        allmoves += [(m, log["movej_vel_pct"], log["speed_pct"]) for m in mv]
    if not allmoves:
        raise SystemExit("no moves found in the log(s)")

    def table(mj, label):
        lat = mj.get("start_latency_s", 0.0)
        print(f"\n{label}: max vel {mj['max_joint_vel_deg_s']:.1f} deg/s, max acc {mj['max_joint_acc_deg_s2']:.1f} "
              f"deg/s^2, acc exp {mj.get('acc_speed_exponent', 1.0):.2f}, latency {lat * 1000:.0f} ms")
        print(f"  {'move':>4} {'dist':>7} {'real T':>8} {'sim T':>8} {'dT':>7} {'path RMS':>9}")
        errs = []
        for k, (m, v, s) in enumerate(allmoves, 1):
            T_real = m["t_set"] - m["t_on"]
            _, rms, q_sim = _sim_move_error(m, v, s, mj, lat)
            T_sim = _measured_duration(m["ts"], q_sim, m["q0"], m["q1"])  # same thresholds as the real log
            errs.append((T_sim - T_real, rms))
            print(f"  {k:>4} {np.abs(m['q1'] - m['q0']).max():6.1f}° {T_real:7.2f}s {T_sim:7.2f}s "
                  f"{T_sim - T_real:+6.2f}s {rms:8.2f}°")
        e = np.array(errs)
        print(f"  mean |dT| {np.abs(e[:, 0]).mean():.3f} s, mean path RMS {e[:, 1].mean():.2f} deg")

    latency = float(np.median([m["t_on"] - m["t_cmd"] for m, _, _ in allmoves]))
    print(f"command -> motion onset (median over moves): {latency * 1000:.0f} ms "
          f"(includes airo's FK/IK calls before each MoveJ)")
    table(mj, "current calibration")
    if not args.fit:
        return

    speeds = {s for _, _, s in allmoves}
    fit_exp = len(speeds) >= 2

    def unpack(x):
        d = dict(mj, max_joint_vel_deg_s=float(x[0]), max_joint_acc_deg_s2=float(x[1]), start_latency_s=latency)
        if fit_exp:
            d["acc_speed_exponent"] = float(x[2])
        return d

    def resid(x):
        d = unpack(x)
        r = []
        for m, v, s in allmoves:
            _, _, q_sim = _sim_move_error(m, v, s, d)
            r.append((q_sim - m["qs"]).ravel())
        return np.concatenate(r)

    x0 = [mj["max_joint_vel_deg_s"], mj["max_joint_acc_deg_s2"]]
    if fit_exp:
        x0.append(mj.get("acc_speed_exponent", 1.0))
    lo = [10, 10] + ([0.0] if fit_exp else [])
    hi = [720, 20000] + ([3.0] if fit_exp else [])
    r = least_squares(resid, x0, bounds=(lo, hi))
    fitted = unpack(r.x)
    table(fitted, "fitted")
    if not fit_exp:
        print("  (only one --speed in the logs: acc_speed_exponent kept; log another speed to fit it)")
    if args.dry:
        print("(--dry: calibration.json not changed)")
        return
    cal["movej"] = fitted
    cal["fitted"] = sorted(set(cal.get("fitted", [])) | {f"MoveJ timing from {', '.join(Path(f).name for f in args.files)}"})
    CALIBRATION_FILE.write_text(json.dumps(cal, indent=2) + "\n")
    print(f"Saved {CALIBRATION_FILE}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fk")
    a.add_argument("file")
    a.add_argument("--fit", action="store_true")
    a.add_argument("--dry", action="store_true", help="with --fit: report only, don't write calibration.json")
    b = sub.add_parser("traj")
    b.add_argument("files", nargs="+")
    b.add_argument("--fit", action="store_true")
    b.add_argument("--dry", action="store_true")
    args = p.parse_args()
    cmd_fk(args) if args.cmd == "fk" else cmd_traj(args)


if __name__ == "__main__":
    main()
