"""Barista & Butler 5-Act Judge Showreel Choreography (Layer 2 State Machine).

Composes the team's verified manipulation primitives into a timed, recoverable multi-act showcase:
  Act 1 (greet)      : Optional handshake greeting (open palm -> drag shake) or polite wrist bow
  Act 2 (set_table)  : Set table in SET_ORDER (doily -> stacked plate -> oriented napkin -> cup)
  Act 3 (cap_cup)    : Party trick — pick up cup lid, carry over coffee cup, release, close, tap-seal!
  Act 4 (interactive): Live gesture pointing playground (point to move any item, thumbs up to finish)
  Act 5 (cleanup)    : Reverse-order cleanup back to start poses + closing bow + timing scoreboard

Every act can be run individually (`acts=("cap_cup",)` etc.) during judge Q&A!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable

import numpy as np

from tasks.hard_code_per_object import (
    ScrapeGraspConfig,
    check_plan_reachability,
    execute_lid_on_cup,
    plan_lid_on_cup,
    print_plan,
)
from tasks.motion_executor import ObjectPose, SceneObjectTracker
from tasks.table_demo import (
    TABLE_SETTING_TARGETS,
    TOPIC_TASK_STATE,
    clean_the_table,
    detect_and_save_initial_poses,
    handle_interactive_taps,
    set_the_table,
)

ALL_ACTS: tuple[str, ...] = ("greet", "set_table", "cap_cup", "interactive", "cleanup")

# Reachable spot for BOTH horizontal cup grasp AND top-down lid-on-cup (verified via Fairino IK)
BARISTA_CUP_TARGET = ObjectPose(x=0.14, y=-0.44)
DEFAULT_LID_XY = (0.05, -0.32)


@dataclass
class ActRecord:
    act: str
    status: str  # "OK" | "SKIPPED" | "FAILED"
    duration_s: float
    note: str = ""


@dataclass
class ShowreelReport:
    acts: list[ActRecord] = field(default_factory=list)
    total_s: float = 0.0

    def summary_text(self) -> str:
        lines = ["\n=== BARISTA SHOWREEL SCOREBOARD ==="]
        for a in self.acts:
            note = f"  ({a.note})" if a.note else ""
            lines.append(f"  [{a.status:7s}] {a.act:12s} {a.duration_s:6.2f} s{note}")
        ok = sum(a.status == "OK" for a in self.acts)
        lines.append(f"  Total: {self.total_s:.2f} s  |  {ok}/{len(self.acts)} acts succeeded")
        return "\n".join(lines)


def _polite_bow(robot, *, joint_speed: float = 0.45, dry_run: bool = False) -> None:
    if dry_run or robot is None or not hasattr(robot, "get_joint_configuration"):
        return
    try:
        q = np.asarray(robot.get_joint_configuration(), dtype=float)
        if q.shape != (6,):
            return
        q_bow = q.copy()
        q_bow[4] += np.radians(10.0)
        robot.move_to_joint_configuration(q_bow, joint_speed=joint_speed).wait(timeout=15.0)
        robot.move_to_joint_configuration(q, joint_speed=joint_speed).wait(timeout=15.0)
    except Exception:
        pass


class BaristaShowreel:
    """Timed multi-act demo orchestrator publishing live phase telemetry to the IPC bus."""

    def __init__(
        self,
        robot,
        gripper,
        get_objects_fn: Callable[[], list],
        *,
        gestures=None,
        targets: dict[str, ObjectPose] | None = None,
        lid_xy: tuple[float, float] | None = DEFAULT_LID_XY,
        cup_xy_override: tuple[float, float] | None = None,
        cfg: ScrapeGraspConfig = ScrapeGraspConfig(),
        dry_run: bool = False,
        bus=None,
        handshake_fn: Callable[[], Any] | None = None,
    ) -> None:
        self.robot = robot
        self.gripper = gripper
        self.get_objects_fn = get_objects_fn
        self.gestures = gestures
        self.targets = dict(targets or TABLE_SETTING_TARGETS)
        self.lid_xy = lid_xy
        self.cup_xy_override = cup_xy_override
        self.cfg = cfg
        self.dry_run = dry_run
        self.bus = bus
        self.handshake_fn = handshake_fn
        self.start_poses: dict[str, ObjectPose] = {}
        self.current_poses: dict[str, ObjectPose] = {}
        self.table_z: float = -0.0703

    def _pub(self, phase: str, prompt: str = "") -> None:
        if self.bus is None:
            return
        try:
            self.bus.publish(TOPIC_TASK_STATE, {
                "phase": phase,
                "poses": {k: {"x": float(v.x), "y": float(v.y), "yaw": v.yaw} for k, v in self.current_poses.items()},
                "table_z": self.table_z,
                "ts": time.time(),
            })
            if prompt:
                self.bus.publish("task/prompt", {"prompt": prompt})
        except Exception:
            pass

    def _ensure_scanned(self) -> None:
        if self.start_poses:
            return
        self._pub("scan_table", "Scanning table for showreel...")
        objs = self.get_objects_fn()
        if objs:
            self.start_poses, self.table_z = detect_and_save_initial_poses(lambda: objs)
            self.current_poses = dict(self.start_poses)

    def _run_cap_cup(self) -> str:
        """Act 3: Pick up the lid, carry over the coffee cup, drop, close, and tap-seal!"""
        self._pub("cap_cup", "Act 3: Placing lid onto coffee cup + tap seal!")
        cup_pose = self.current_poses.get("coffee_cup")
        cup_xy = (
            self.cup_xy_override
            if self.cup_xy_override is not None
            else ((cup_pose.x, cup_pose.y) if cup_pose is not None else (BARISTA_CUP_TARGET.x, BARISTA_CUP_TARGET.y))
        )
        lid_pose = self.current_poses.get("lid")
        lid_xy = (lid_pose.x, lid_pose.y) if lid_pose is not None else self.lid_xy
        if lid_xy is None:
            return "no lid coordinates provided"

        arm_xy = None if (self.dry_run or self.robot is None) else np.asarray(self.robot.get_tcp_pose(), float)[:2, 3]
        plan = plan_lid_on_cup(lid_xy, cup_xy, self.table_z, arm_xy=arm_xy, cfg=self.cfg)
        if self.dry_run:
            print_plan(plan, self.cfg)
            return f"dry-run lid {tuple(round(v, 3) for v in lid_xy)} -> cup {tuple(round(v, 3) for v in cup_xy)}"

        q_hover, issues = check_plan_reachability(self.robot, plan)
        if issues:
            raise RuntimeError("Lid-on-cup IK refused: " + "; ".join(issues[:3]))
        execute_lid_on_cup(self.robot, plan, gripper=self.gripper, cfg=self.cfg, q_hover=q_hover)
        return f"lid capped cup at ({cup_xy[0]:+.2f}, {cup_xy[1]:+.2f})"

    def run(self, acts: tuple[str, ...] = ("greet", "set_table", "cap_cup", "cleanup")) -> ShowreelReport:
        t_all = time.perf_counter()
        report = ShowreelReport()
        tracker = SceneObjectTracker(self.robot, self.table_z) if (not self.dry_run and self.robot is not None) else None

        try:
            for act in acts:
                if act not in ALL_ACTS:
                    report.acts.append(ActRecord(act, "SKIPPED", 0.0, "unknown act"))
                    continue
                t0 = time.perf_counter()
                try:
                    if act == "greet":
                        self._pub("wait_start", "Act 1: Welcome greeting")
                        if self.handshake_fn is not None and not self.dry_run:
                            self.handshake_fn()
                            note = "handshake complete"
                        else:
                            _polite_bow(self.robot, joint_speed=self.cfg.joint_speed, dry_run=self.dry_run)
                            note = "welcome bow"
                        report.acts.append(ActRecord(act, "OK", time.perf_counter() - t0, note))

                    elif act == "set_table":
                        self._ensure_scanned()
                        if tracker is not None:
                            tracker._table_z = self.table_z
                            tracker.set_all_resting(self.current_poses)
                        self._pub("set_table", "Act 2: Precision table setting")
                        set_the_table(
                            self.robot, self.gripper, self.current_poses, self.table_z, self.targets,
                            cfg=self.cfg, dry_run=self.dry_run, scene_tracker=tracker,
                        )
                        report.acts.append(ActRecord(act, "OK", time.perf_counter() - t0, f"{len(self.current_poses)} items"))

                    elif act == "cap_cup":
                        self._ensure_scanned()
                        note = self._run_cap_cup()
                        report.acts.append(ActRecord(act, "OK", time.perf_counter() - t0, note))

                    elif act == "interactive":
                        self._ensure_scanned()
                        if self.gestures is None:
                            report.acts.append(ActRecord(act, "SKIPPED", 0.0, "no gesture source"))
                            continue
                        self._pub("interactive", "Act 4: Interactive gesture playground")
                        handle_interactive_taps(
                            self.robot, self.gripper, self.current_poses, self.table_z, self.gestures,
                            cfg=self.cfg, dry_run=self.dry_run, scene_tracker=tracker,
                        )
                        report.acts.append(ActRecord(act, "OK", time.perf_counter() - t0))

                    elif act == "cleanup":
                        self._ensure_scanned()
                        self._pub("cleanup", "Act 5: Reverse-order cleanup")
                        clean_the_table(
                            self.robot, self.gripper, self.current_poses, self.start_poses, self.table_z,
                            cfg=self.cfg, dry_run=self.dry_run, scene_tracker=tracker,
                        )
                        _polite_bow(self.robot, joint_speed=self.cfg.joint_speed, dry_run=self.dry_run)
                        report.acts.append(ActRecord(act, "OK", time.perf_counter() - t0, "clean + bow"))

                except Exception as exc:
                    print(f"  [Showreel] Act '{act}' failed: {exc}")
                    report.acts.append(ActRecord(act, "FAILED", time.perf_counter() - t0, str(exc)))
        finally:
            if tracker is not None:
                tracker.close()

        self._pub("done", "Showreel complete!")
        report.total_s = time.perf_counter() - t_all
        print(report.summary_text())
        return report
