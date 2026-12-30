# CLAUDE.md

Perception server for an assistive robot that helps a person with Alzheimer's at home. Fixed cameras track everyday objects so the system can answer "where are my glasses?" with a position, an age and a confidence.

**The rule behind every decision:** a confident wrong location is worse than no answer. When evidence is weak, refuse or say "I don't know".

Read before changing code:
- `PERCEPTION_SPEC.md`: requirements. It wins if documents disagree; report the conflict.
- `ARCHITECTURE.md`: layers, contracts, failure behaviour.
- `README.md`: setup, measurements, known limits.

## Current constraint: no hardware

There are no cameras, robot or deployment GPU yet. Work only on what can be built and checked with `simulation/`, `MockDetector`, public data or video files.

- Never describe a simulated result as real-world performance.
- If a task needs hardware, say so, do the part that doesn't, and list what remains.

## Commands

```bash
pip install -e ".[test]"
pytest                                          # full suite, about 4 minutes
pytest tests/test_acceptance_geometry.py -v     # spec acceptance criteria
pytest tests/test_loopholes.py -v               # past wrong answers, pinned
python demo.py                                  # whole path, no model needed
python -m experiments.run_all                   # regenerate results/
```

## Rules that must hold

**Layers**
- Dependencies point down only: entry points > `runtime/` > `detection/`, `tracking/`, `storage/` > `geometry/`.
- Detectors know nothing of the world frame, tracking or identity. Storage knows nothing of cameras.
- Do not add ROS, navigation, speech, LLM, face recognition or web UI code to this repository.

**Conventions** (mistakes here corrupt positions silently)
- World frame: right-handed, metres, `Z` up, `Z = 0` at the floor, origin at the permanent marker.
- Camera frame: OpenCV (`x` right, `y` down, `z` forward).
- Transforms are named `<target>_from_<source>` and stored as `cam_from_world`.
- Time is UTC epoch seconds as a float, taken from the injected `Clock`.

**Honesty of answers**
- Never return a position without its age, and never invent one.
- Degenerate geometry raises. It does not return a plausible number.
- Leave `item_id` as `None` when the evidence does not decide.
- A camera that did not look is not evidence of absence.
- Preserve `surface_assumed` wherever a position is passed on.

**Data**
- Events are append-only. The server is the only writer, except for dismissals.
- Frames never leave the machine. Never upload images or recordings from the person's home.
- Never print or commit camera passwords, `config/room.json` or the database.

**Measured thresholds**
- `TrackerConfig` values come from measurements in `results/`. Do not change one without rerunning its experiment and reporting before and after.
- Never loosen a test or threshold just to make something pass.

## Skills: justify before use

The skills below are candidates, not instructions. Being listed here is not a reason to use one. Using no skill is a good outcome.

Before installing or using a skill for a task, read its actual `SKILL.md` and reason through these questions:

1. **Need:** which specific part of this task does it help with?
2. **Added value:** what does it provide that this file, the project docs and your own ability do not?
3. **Fit:** does any of its advice conflict with the rules above?
4. **Feasibility:** does it work without our missing hardware?
5. **Safety and cost:** does it run hooks or scripts, send data out, need an account or cost money?

**Use it only if** 1 and 2 have concrete answers, 3 shows no conflict you cannot simply ignore, and 4 and 5 are acceptable. Otherwise reject it. If you are unsure, reject it and continue without it.

Then:
- State the verdict in this form before starting:
  `Skill: <name> | USE or REJECT | Reason: <one specific sentence>`
- "It is about robotics" or "it is best practice" is not a specific reason.
- Record first-time verdicts in `docs/SKILL_DECISIONS.md` with the date and task. Re-evaluate when the task changes.
- Ask me before installing anything, enabling hooks, creating an account or spending money.
- If a skill turns out not to help, stop using it and update the record.
- Project rules always override a skill.

### Candidates

| Skill | Possible use | Check in particular |
|---|---|---|
| Superpowers (plugin) | Test-driven development, debugging | Does it add anything to our existing test discipline? Is its process too heavy for small changes? |
| `huggingface-vision-trainer` (`huggingface/skills`) | Training a keys detector | Runs on paid cloud GPUs: public data only. OWLv2 is not among its listed models, so a separate detector may be needed |
| `robotics-testing` (`arpitg1304/robotics-agent-skills`) | Test ideas, simulated robot | Mostly ROS-focused, so probably not useful in this repository |
| `ros2`, `robotics-design-patterns` (same repository) | Simulated robot controller | Only relevant to that separate project |

`huggingface-local-models` was listed here but does not exist in `huggingface/skills` (checked 2026-12-19). Find a real local-LLM skill when the interaction layer starts.

Likely rejections for now: `lerobot`, `imitation-learning`, `robot-reinforcement-learning`, `isaac-sim`, `robot-bringup`.

## Work plan

Do one item at a time. Confirm which one with me before starting.

1. **People blocking the view.** Add a simulated person to `simulation/`, measure false "gone" reports, then discount blocked cameras in `ObjectTracker._watched`. Anonymous person detection only, never identity.
2. **Correlated misses.** Let `MockDetector` miss the same object over many consecutive sweeps, and measure how the absence timings hold up.
3. **Interaction layer** (separate project). Answer "where is my...?" from a simulated database, opened with `ItemStore(path, read_only=True)`.
4. **Keys detector.** Train on public images, put it behind the `Detector` protocol, and calibrate its threshold at the existing false-alarm rate.
5. **Simulated robot** (separate project). Drive to a world-frame coordinate received from the interaction layer.

## How to work

1. Read the relevant code and docs. If they disagree with this file, tell me.
2. Give the skill verdicts and a short plan.
3. For a behaviour fix, first write a test that fails without it.
4. Make the smallest change that solves the problem.
5. Run the related tests, then the full suite.
6. For tracking or detection changes, measure before and after, including what the change costs.
7. Update the docs if behaviour or a measured figure changed.

Finish with: what changed, test results, measurements, and what is still unverified without hardware.
