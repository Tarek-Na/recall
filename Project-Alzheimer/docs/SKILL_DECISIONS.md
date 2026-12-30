# Skill decisions

Verdicts on candidate skills, as required by `CLAUDE.md`. Each was made after
reading the skill's actual `SKILL.md`. Re-evaluate when the task changes.

## 2026-12-19 — first review of all candidates (no task started yet)

| Skill | Verdict | Task it was judged for | Reason |
|---|---|---|---|
| Superpowers (`obra/superpowers`) | REJECT | Work plan items 1–2 (TDD, debugging) | Our "How to work" already requires a failing test first and the full suite; its SessionStart hook makes brainstorming, plans, git worktrees and subagents mandatory on every task, which is too heavy for small changes, and this folder is not a git repository. |
| `huggingface-vision-trainer` (`huggingface/skills`) | USE, conditionally — item 4 only | Work plan item 4 (keys detector) | Only candidate that adds something we lack: a working fine-tuning script for closed-set detectors (D-FINE, RT-DETR v2, DETR, YOLOS) with dataset checking and mAP evaluation. Conditions: public images only; Hugging Face account, paid Jobs credit and a Hub push need the user's approval first, and the Hub repo must be private; it does not support OWLv2 and does no threshold calibration, so calibrating at the existing false-alarm rate stays our own work. |
| `huggingface-local-models` (`huggingface/skills`) | REJECT | Item 3 (interaction layer) | Does not exist: `skills/huggingface-local-models` returns 404 in the repository. Item 3 is also a separate project. |
| `robotics-testing` (`arpitg1304/robotics-agent-skills`) | REJECT | Items 1–2 (test ideas) | About a third ROS-bound, and it has nothing on occlusion, correlated misses, injected clocks or noise injection; we already have an injected `Clock`, `MockDetector` and `simulation/`. Several of its examples do not run as written. |
| `ros2`, `robotics-design-patterns` (same repository) | REJECT for this repository | — | `CLAUDE.md` forbids ROS code here. Re-evaluate for the separate simulated-robot project (item 5). |
| `lerobot`, `imitation-learning`, `robot-reinforcement-learning`, `isaac-sim`, `robot-bringup` | REJECT (not read) | — | Listed in `CLAUDE.md` as likely rejections; nothing in items 1–4 involves robot learning, Isaac Sim or physical bring-up. |

Nothing was installed.

## 2026-12-19 — survey of newer models, architectures and methods

| Skill | Verdict | Task it was judged for | Reason |
|---|---|---|---|
| `deep-research` (built-in) | USE | Research survey requested by the user before work plan item 2 | Web research only: no hardware, account, install or hooks; covers a multi-source survey the project docs cannot. Queries describe the project generically, with no personal details. Output in `reports/`, notes in `research_notes/`. |
