# Challenge: "Get a Grip with Dwengo"

Source: the public participant briefing on Notion
(https://beaded-pineapple-898.notion.site/Get-a-Grip-with-Dwengo-Participant-briefing-41bd61b47ae28146a176c4190e6ebcc2),
read on 2026-12-03. Quotes are verbatim; everything else is a summary.
The briefing has **no dates, judging criteria or detailed rules**: those are announced at the
opening challenge briefing. Record them in `docs/TASK.md` the moment they are known.

## Goal

> "Build a robotic gripper that can handle objects a standard gripper finds difficult."

> "Over two days, your team will design, assemble and control a physical gripper. You can start
> with a supplied design, develop custom fingers, improve an existing mechanism or explore your
> own design around the kit's wrist interface."

> "The focus is on how the mechanics and control work together to grasp, hold and release objects."

The challenge combines mechanical design, assembly, electronics and programming.

## What teams build

Each team builds a physical gripper (its fingers and actuation) starting from the supplied
**gripper kit**. Three allowed routes:

* **Build from scratch:** custom mechanics and electronics around the microcontroller wrist.
* **Adapt a standard design:** assemble a printable mechanism and design custom fingers.
* **Improve an existing design:** refine grasping behaviour, actuation or control.

Parts of the build:

| Part | Briefing |
|---|---|
| Fingers and contact surfaces | Shape and contact points that let the gripper hold *and release* objects. |
| Mechanism and actuation | Use a supplied mechanism or develop how the fingers move and are driven. |
| Wrist and mounting | Connect through the **Halberd wrist** and the appropriate adapter (learning materials describe dovetail adapters and a bayonet connection). Follow the on-site mentor's mounting instructions. |
| Control | Send commands from your computer to the gripper; tune opening, closing and release. |
| Sensing (where supported) | Feedback from supplied components, once interface and availability are confirmed. |

Notes from the briefing:
* The kit is controlled over **Bluetooth from a PC using Python**; it mentions integrated sensors
  (their role in the challenge is still to be confirmed).
* The briefing says a provided robot-arm trajectory is planned. **Update from the team (2026-12-03):
  the arm trajectory is not fixed; teams may program and change the FR3 motion themselves.**
* Reference designs shown (official Dwengo / Grip-IT renders): a parallelogram gripper, a
  rotational gripper, and the Halberd wrist with its mounting plate. A Dwengo table-mounted
  gripper setup is shown as a reference photo ("event configuration is being finalised").

## Provided resources

| Resource | Current information |
|---|---|
| Robot | One supplied **Franka FR3** robot arm per team. |
| Gripper kits | Bolts and 3D-printed parts for several gripper designs. |
| AmazingHand kits | One per team. |
| Cameras | One per team. |
| Wrist and control | Microcontroller wrist with Bluetooth/Python control (see supplied materials). |
| Robot mounting | Table mounting, 4 clamps per robot setup. Follow the event setup instructions. |
| Team connections | Power, internet and an Ethernet connection to each robot are planned. |
| GPU | Hugging Face provides GPU support for teams on this challenge. |

## Still unknown (announced at the opening briefing)

* Final test object set.
* Detailed scoring and assessment rules, judging criteria, pitch/demo format.
* Schedule and deadlines (only "over two days" is known).
* Exact rules on allowed modifications and safety.

## What this means for this repo

The toolkit in this repo was built assuming the **stock Franka Hand** with custom fingertips
(`cad/`, `GraspParams`, `robot.gripper_*` via pylibfranka). The briefing instead centres on a
**kit gripper on the Halberd wrist, driven over Bluetooth from Python**, mounted on the FR3.
Teams may program the arm motion themselves (trajectory is not fixed). So:

* Still useful: FR3 sim/real arm control (`robot/`, `tasks/`) for our own approach/grasp/release
  trajectories, the vision stack, trial logging
  and comparison (`experiments/`), CadQuery workflow for printed finger geometry.
* Likely needed: a Bluetooth/Python driver for the Halberd wrist gripper (e.g. a new gripper
  backend), finger CAD for the kit's mechanisms/adapters instead of Franka Hand fingertips, and
  sim models of the kit grippers if sim comparison is still wanted.
* Confirm at the opening briefing before investing more in Franka-Hand-specific code.
