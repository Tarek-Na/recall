# AGENTS.md

Instructions for Codex (and any other coding agent) working in this repository.

## Project

**Recall**: a final-year prototype that helps a person with Alzheimer's find a misplaced object in one room. Four fixed cameras record where objects were last seen; an assistant answers "where is my ...?" from that record; a simulated rover can drive to the search area.

| Folder | Role |
|---|---|
| `Project-Alzheimer/` | Perception server: detection, tracking, geometry, SQLite storage. The only database writer. |
| `Project-Alzheimer-assistant/` | Speech, intent and answers. Opens the database read-only. |
| `Project-Alzheimer-rover/` | Simulated rover: stand-off planning, mission checks. |
| repository root | End-to-end demos (`recall_demo.py`), replay (`Recall.html`), evaluation (`evaluate_guidance.py`), verification (`verify_recall.py`). |

**The rule behind every decision:** a confident wrong location is worse than no answer. When evidence is weak, refuse or say "I don't know".

## Read before changing code

Inside `Project-Alzheimer/`, read `CLAUDE.md` (rules), `PERCEPTION_SPEC.md` (requirements; it wins on conflict) and `ARCHITECTURE.md` (layers and contracts). For the other projects, read their `README.md`. Those rules apply to you in full.

The ones most often broken:
- Dependencies point down only: entry points > `runtime/` > `detection/`, `tracking/`, `storage/` > `geometry/`.
- World frame: metres, right-handed, `Z` up, `Z = 0` at the floor. Camera frame: OpenCV. Transforms are named `<target>_from_<source>`. Time is UTC epoch seconds from the injected `Clock`.
- Never return a position without its age. Degenerate geometry raises. Leave `item_id` as `None` when evidence does not decide. Preserve `surface_assumed`.
- `TrackerConfig` and other measured thresholds come from `results/`. Do not change one unless the task explicitly says to rerun its experiment.
- Never loosen a test or threshold to make something pass.
- There is no hardware. Never describe a simulated result as real-world performance.
- Never upload images, recordings, `config/room.json` or databases.

## Environment and tests

Windows, PowerShell, Python 3.13. The shared virtual environment is `.venv` at the root if present, otherwise `Project-Alzheimer\.venv`.

```powershell
python verify_recall.py --quick                         # fast cross-project check
cd Project-Alzheimer; python -m pytest tests/test_x.py  # one perception test file
cd Project-Alzheimer-rover; python -m pytest            # rover tests
python -m pytest test_recall_demo.py                    # root demo tests
```

Run each project's tests in its own process: the projects have same-named `experiments` packages.

## How tasks reach you

Claude Code plans and reviews; you implement. Tasks arrive as files in `.handoff/` named `NNN-slug.task.md`, each with a goal, the files in scope, constraints and a "Done when" check.

1. Do only what the task asks. Stay inside the listed files unless the task allows otherwise; if you need to go outside them, stop and say why.
2. For a behaviour fix, write a failing test first.
3. Run the "Done when" commands and the related test files.
4. Do not commit, push, change branches or install packages unless the task says so. Run pytest with `-p no:cacheprovider --basetemp=.handoff/tmp/pytest` (the sandbox cannot use the system temp folder), and delete `.handoff/tmp` and any other scratch folder you created before finishing: folders created by the sandbox cannot be deleted by the user's own account.
5. Finish with a short report: files changed, tests run with their pass/fail counts, anything left undone or uncertain. If the task gave a result file path, write the report there too.
