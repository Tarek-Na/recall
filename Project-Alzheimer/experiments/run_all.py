"""Run every measurement and write the results durably.

Spec §11: "Measured figures from §9 are recorded somewhere durable for the
report."

    python -m experiments.run_all

Writes ``results/measurements.json`` (every number, for plotting later) and
``results/RESULTS.md`` (the tables, ready to paste into the report). Both are
regenerated from scratch each run, and both record the git-less provenance
that matters: the room configuration and the noise levels the numbers came
from, so a figure in the report can always be traced back to what produced it.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from experiments import (
    accelerator,
    accuracy,
    confusers,
    correlated_misses,
    coverage,
    detectability,
    inference_cost,
    open_vocab_benchmark,
    people,
    recall_curve,
    review_loopholes,
    room_photos,
    tiling_benefit,
    tracking,
    view_change,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _to_jsonable(value):
    """numpy types and arrays are not JSON-serialisable; make them so."""
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        # JSON has no NaN or Infinity; emit null so the file stays valid.
        return None if not np.isfinite(number) else number
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def main() -> int:
    started = time.time()
    print("Running measurements for the report. This takes a minute or two.\n")

    sections = []
    results = {}

    for name, module in (
        ("detectability", detectability),
        ("recall_curve", recall_curve),
        ("open_vocab_benchmark", open_vocab_benchmark),
        ("room_photos", room_photos),
        ("accuracy", accuracy),
        ("coverage", coverage),
        ("tracking", tracking),
        ("confusers", confusers),
        ("people", people),
        ("correlated_misses", correlated_misses),
        ("view_change", view_change),
        ("review_loopholes", review_loopholes),
        ("inference_cost", inference_cost),
        ("tiling_benefit", tiling_benefit),
        ("accelerator", accelerator),
    ):
        print(f"  {name} ...", end="", flush=True)
        section_started = time.time()
        data = module.run()
        results[name] = data
        sections.append(module.format_markdown(data))
        print(f" done ({time.time() - section_started:.1f}s)")

    RESULTS_DIR.mkdir(exist_ok=True)

    metadata = {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "note": (
            "Regenerate with `python -m experiments.run_all`. Every figure here "
            "comes from the synthetic room in perception/simulation/room.py; "
            "changing that room changes these numbers."
        ),
    }

    json_path = RESULTS_DIR / "measurements.json"
    json_path.write_text(
        json.dumps(_to_jsonable({"metadata": metadata, **results}), indent=2),
        encoding="utf-8",
    )

    markdown = "\n".join(
        [
            "# Measured results",
            "",
            "Spec §9's \"must be measured and reported, with no pass/fail "
            "threshold\" figures.",
            "These are observations, not assertions -- the test suite covers the",
            "pass/fail criteria separately.",
            "",
            f"Generated {metadata['generated_utc']} UTC · Python "
            f"{metadata['python']} · numpy {metadata['numpy']}",
            "",
            "Regenerate with `python -m experiments.run_all`.",
            "",
            "---",
            "",
            *sections,
        ]
    )
    markdown_path = RESULTS_DIR / "RESULTS.md"
    markdown_path.write_text(markdown, encoding="utf-8")

    print(f"\nWrote {json_path.relative_to(RESULTS_DIR.parent)}")
    print(f"Wrote {markdown_path.relative_to(RESULTS_DIR.parent)}")
    print(f"Total {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
