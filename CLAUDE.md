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
