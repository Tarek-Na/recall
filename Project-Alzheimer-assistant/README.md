# Assistant: "where is my ...?"

Work-plan item 3 of the Project-Alzheimer perception system: the interaction
layer. It runs as a separate process from the perception server, and this is a
prototype for **one room**, in **English**.

```
"I can't find my glasses"
   -> intent.py    which item?        glasses_reading
   -> ItemStore    where, how old?    (read-only on the perception database)
   -> area.py      search area?       centre (1.20, 3.10) m, radius 0.20 m  -- or none, with a reason
   -> reply        "I can see your reading glasses now, on the coffee table."
```

The [rover simulator](../Project-Alzheimer-rover/) drives
to a free spot **near** the area, never onto it, and says "it should be around
here".

## Rules carried over from the perception project

- A confident wrong answer is worse than none. When the words or the evidence
  do not decide, the assistant asks, or says it does not know.
- A position is never passed on without its age.
- The robot gets a search area only when the item is **visible now** and its
  position was **measured**, not resting on a guessed surface. Otherwise the
  reply still says where the item was last seen, and why the assistant won't
  take the person there.
- The database is opened read-only. Nothing leaves the machine.
- The CLI uses local MiniLM when available. Use `--no-model` for rules only.
  `Dialogue` confirms voice and model-only requests. A yes is valid once
  for 30 seconds, then evidence is looked up again. `Assistant.handle()`
  remains a stateless single-turn API. See the [voice guide](../README.md).

## Run

The perception package is found from the sibling folder `../Project-Alzheimer`,
with nothing installed. Use the perception project's venv.

```bash
python -m pytest                                        # 60 tests (MiniLM tests skip if the model is absent)
python -m experiments.area_coverage                     # radius against error
# on the command line (PowerShell: $env:PYTHONPATH = "..\Project-Alzheimer")
PYTHONPATH=../Project-Alzheimer python -m assistant --db ../Project-Alzheimer/data/items.sqlite "where are my glasses"
```

## Search radius

The radius starts small and is a setting: `AreaPolicy(radius_m=...)`, or
`--radius` on the command line. It is meant to be widened as real position
errors are measured. The default is 0.20 m:

- multi-view error in the perception simulation: p95 2.1 cm;
- the store records a move only past 15 cm, so a nudged item can sit up to
  15 cm from its stored spot.

`experiments/area_coverage.py` sweeps radius against error
(`results/AREA_COVERAGE.md`). All of these figures are synthetic:

| error sigma, item nudged up to 15 cm | r = 0.15 m | r = 0.20 m | r = 0.30 m |
|---|---|---|---|
| 1 cm (simulated multi-view) | 94.7% | 100.0% | 100.0% |
| 5 cm | 73.8% | 93.7% | 100.0% |
| 10 cm | 50.2% | 71.7% | 94.8% |

Below 0.15 m, a nudged item is missed often whatever the camera accuracy. If a
real camera's error turns out nearer 10 cm, 0.30 m is the radius to try.

## Known limits

- The phrase list is hand-written English and has been tested only on the
  sentences in `tests/test_intent.py`. Synthetic speech results are in `results/local_voice.json`.
- No real position errors exist yet (no cameras), so the radius rests on
  simulated figures.
- Physical robot integration and real microphone trials remain open.
