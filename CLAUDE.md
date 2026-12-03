# CLAUDE.md

Team repo for the Dwengo **"Get a Grip"** hackathon (two days, on site).
Full challenge context: [`docs/CHALLENGE.md`](docs/CHALLENGE.md). Setup and commands: `README.md`.
Network/robot laptop: `docs/WORKFLOW.md`. Printing: `docs/PRINTING.md`.

## The challenge in one paragraph

Build a physical robotic gripper that can grasp, hold **and release** objects a standard
gripper finds difficult. Start from the supplied gripper kit (several printable designs,
e.g. parallelogram and rotational), design custom fingers or mechanisms, mount it on a
Franka **FR3** arm via the **Halberd wrist** (microcontroller, Bluetooth, Python control from a
PC), and tune the control. Mechanics and control together are what is judged. Each team also
gets an AmazingHand kit and a camera; Hugging Face provides GPUs. The arm trajectory is
**not fixed**: we may program the FR3 motion ourselves (the briefing's "provided trajectory" is
outdated).

## Hardware we have

* **Franka FR3** robot arm.
* **Wendy board** (NVIDIA Jetson Orin Nano, WendyOS) with a **ZED stereo camera**; runs `zed_node/`
  (`wendy run`), reachable over USB-Ethernet as `wendyos-hackathon-device-16.local`.
* **Dwengo** board (Halberd wrist microcontroller, Bluetooth/Python control).
* **Up to 8 servos.**

Most development happens **locally on the laptops** (sim, vision, tests); the boards only run
thin nodes (camera server, servo/gripper firmware). Keep code runnable without them.

## Branches / who works where

* `main`: shared base.
* `vision/localize`: 3D localisation of the test objects (paper plate, napkin, coffee cup,
  onderleggertje) from the ZED: `vision/locate.py`, `scripts/locate_objects.py`. Checked out in
  the separate worktree `../GetAGrip-vision`; don't switch branches in the main checkout, other
  agents share it.

**Agents always work in a git worktree placed in `.claude/worktrees/`** (e.g.
`git worktree add .claude/worktrees/<name> -b <branch>`), never directly in the main checkout. This
keeps parallel agents from colliding and the repo clean.

## ADRs: write down all progress and decisions (every agent, every session)

Many of us work in parallel and sessions are kept short, so `docs/adr/` is the shared memory.

* **Start** a session by reading the latest ADRs of your area: `ls docs/adr | tail -20`.
* **Before ending** a turn that decided, found or finished something, write it to an ADR: decisions
  (and the alternatives dropped), findings (hardware facts, measurements, what failed), progress
  and open questions. No ADR = it didn't happen for the next session.
* File name `docs/adr/YYYY-MM-DD-HHMM-<area>-<slug>.md` (local time, `date +%Y-%m-%d-%H%M`), so `ls`
  sorts them chronologically and parallel branches never collide. No numbers, no index file.
  Areas: `vision`, `arm`, `gripper`, `cad`, `sim`, `infra`, `task`, `process`.
* Format: `docs/adr/README.md`. Keep it short.
* Never rewrite an old decision: write a new ADR and set the old one's status to
  `Superseded by <file>`. Progress on the same topic: append a dated line to that ADR's `## Log`.
* Commit the ADR together with the change it describes.

## Unknown until the opening briefing

Test objects, scoring/judging, schedule, deadlines, exact rules. When announced, write them in
`docs/TASK.md` and treat that file as the source of truth over `docs/CHALLENGE.md`.

## Rules for agents working here

* The existing toolkit assumes the **stock Franka Hand + printed fingertips**. The challenge
  is a **kit gripper on the Halberd wrist**. Check `docs/CHALLENGE.md` "What this means for this
  repo" (and `docs/TASK.md` if it exists) before extending Franka-Hand-specific code.
* Keep the single `Robot` API (`robot/`) backend-agnostic: new behaviour goes in `tasks/`, new
  hardware goes in a new backend file. Code must run in sim without the hardware.
* Real-robot safety: keep `--dry-run`, low default speed and `SafetyLimits` intact. Never
  remove the confirmation before the first real motion.
* The venue router has no internet: dependencies and models must be fetchable in advance
  (`uv sync`, `scripts/fetch_assets.py`). Do not add runtime downloads.
* Python 3.12 via `uv`; pin new deps in `pyproject.toml`/`uv.lock` and regenerate
  `requirements.txt` (command in README). Run `uv run pytest` before pushing.

## Hackathon mode (overrides the global "plan first / review" defaults)

Speed beats polish: quick & dirty fixes are fine, good code still matters but efficiency comes first.

* No reviewer agent / subagent reviews. Skip pre-commit unless something breaks.
* Run only the quickest check that proves a change works (one test, one script run).
* Don't propose a plan and wait for a go: pick the simplest approach, do it, say in one line what you did.
  Ask only if truly ambiguous or risky for the hardware.
* No refactors, abstractions or docs unless asked. Don't widen scope.
