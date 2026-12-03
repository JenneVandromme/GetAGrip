# ADRs: decisions and progress log

One file per decision or topic: `YYYY-MM-DD-HHMM-<area>-<slug>.md`, sorted by name = chronological.
Rules: see `CLAUDE.md` ("ADRs"). Latest first: `ls docs/adr | sort -r | head`.

## Template

```markdown
# <Title>

Status: Proposed | Accepted | Superseded by <file> | Done
Area: vision | arm | gripper | cad | sim | infra | task | process
Branch: <branch>   Owner: <who / which session>

## Context
Why this came up; constraints, facts found (hardware, measurements).

## Decision
What we do. Alternatives considered and why they were dropped (one line each).

## Consequences / open questions
What this implies for others; what is still unknown or untested.

## Log
- YYYY-MM-DD HH:MM: progress line (what changed, what was verified).
```
