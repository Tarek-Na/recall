"""Correlated misses: how the absence timings hold up when a detector repeats its mistakes.

The tracker believes an object gone after as many consecutive missed sweeps as
its own detection rate says are needed for 99% confidence -- *if each sweep is
an independent chance*. A detector staring at an unchanged scene is not: the
same glint and the same angle make it miss the same object frame after frame.

Here the mock keeps OWLv2's measured recall exactly, but each camera's luck with
each object persists for ``miss_correlation_s`` seconds. Four items sit still
for half an hour -- every "disappeared" is false -- and then are all taken, to
see how long the real loss takes to report. No correlation time has been
measured for a real detector; this measures how much of one the logic survives.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from perception.clock import ManualClock
from perception.detection import DetectorProfile, MockDetector, SceneObject
from perception.detection.huggingface import MEASURED_MISS_CORRELATION_S
from perception.runtime.pipeline import PerceptionPipeline
from perception.simulation import default_room
from perception.storage import ItemStore
from perception.tracking import ObjectTracker, TrackerConfig

SWEEP_S = 2.0
STILL_MINUTES = 30
REMOVAL_MINUTES = 40
"""Long enough to see a removal reported at one correlation time per needed miss, not just at the old rule."""
SEEDS = (0, 1, 2)
CORRELATION_S = (0.0, 10.0, 30.0, 50.0, 70.0, 120.0, 300.0)
"""The detector's true correlation time. 50 and 70 s bracket what OWLv2 B/16 measured (49-71 s)."""
TRACKER_ASSUMES_S = (0.0, MEASURED_MISS_CORRELATION_S["owlv2-base-patch16-ensemble"])
"""Independence, as before; and the measured figure the live tracker now uses."""
FRAME = np.zeros((720, 1280, 3), np.uint8)
ITEMS = ("glasses", "phone", "remote", "wallet")


def _items(room):
    return [
        SceneObject("glasses", "glasses", room.point_on("dining_table", 0.5, 0.7), size_m=0.14),
        SceneObject("phone", "phone", room.point_on("coffee_table", 0.5, 0.4), size_m=0.15),
        SceneObject("remote", "remote", room.point_on("sideboard", 0.6, 0.5), size_m=0.16),
        SceneObject("wallet", "wallet", room.point_on("kitchen_counter", 0.5, 0.6), size_m=0.11),
    ]


def run_case(room, correlation_s, seed, still_minutes=STILL_MINUTES, removal_minutes=REMOVAL_MINUTES,
             tracker_correlation_s=0.0) -> dict:
    clock = ManualClock(1_700_000_000.0)
    store = ItemStore(clock=clock)
    detector = MockDetector(cameras=room.cameras, objects=_items(room),
                            profile=DetectorProfile.measured_per_item(miss_correlation_s=correlation_s),
                            rng=np.random.default_rng(seed))
    tracker = ObjectTracker(estimator=room.estimator(),
                            config=TrackerConfig(detector_miss_correlation_s=tracker_correlation_s))
    for name in ITEMS:
        tracker.register_item(name, name, unique_in_home=True)
        store.register_item(name, name, f"your {name}")
    pipeline = PerceptionPipeline(detector, tracker, store, list(ITEMS))

    # "Unseen" is a sweep in which the item's track was not re-seen by any camera.
    false_gone, longest, current, sweeps = Counter(), Counter(), Counter(), int(still_minutes * 60 / SWEEP_S)
    for _ in range(sweeps):
        report = pipeline.step({name: FRAME for name in room.cameras}, clock.now())
        seen = {track.item_id for track in tracker.tracks if track.item_id and track.last_seen == clock.now()}
        clock.advance(SWEEP_S)
        for name in ITEMS:
            current[name] = 0 if name in seen else current[name] + 1
            longest[name] = max(longest[name], current[name])
        for line in report.events:
            if line.endswith(" disappeared") and not line.startswith("unidentified"):
                false_gone[line.split()[0]] += 1

    detector.set_objects([])
    removed_at, reported = clock.now(), {}
    for _ in range(int(removal_minutes * 60 / SWEEP_S)):
        now = clock.now()
        report = pipeline.step({name: FRAME for name in room.cameras}, now)
        clock.advance(SWEEP_S)
        for line in report.events:
            name = line.split()[0]
            if line.endswith(" disappeared") and not line.startswith("unidentified") and name not in reported:
                reported[name] = now - removed_at
    hours = still_minutes / 60
    return {
        "false_gone_per_hour": {name: false_gone[name] / hours for name in ITEMS},
        "longest_unseen_run_s": {name: longest[name] * SWEEP_S for name in ITEMS},
        "reported_gone_after_s": {name: reported.get(name) for name in ITEMS},
    }


def run(seeds=SEEDS, correlations=CORRELATION_S) -> dict:
    room = default_room(with_distortion=True)
    return {
        "still_minutes": STILL_MINUTES, "removal_minutes": REMOVAL_MINUTES, "sweep_s": SWEEP_S,
        "seeds": list(seeds),
        "cases": [{"miss_correlation_s": tau, "tracker_assumes_s": assumed,
                   "runs": [run_case(room, tau, seed, tracker_correlation_s=assumed) for seed in seeds]}
                  for tau in correlations for assumed in TRACKER_ASSUMES_S],
    }


def _delays(runs, item):
    values = [run["reported_gone_after_s"][item] for run in runs]
    found = [v for v in values if v is not None]
    if not found:
        return "never"
    text = f"{min(found):.0f}-{max(found):.0f} s" if min(found) != max(found) else f"{found[0]:.0f} s"
    return text if len(found) == len(values) else f"{text} ({len(values) - len(found)} never)"


def format_markdown(results: dict) -> str:
    lines = [
        "## Correlated misses",
        "",
        f"Glasses, phone, remote and wallet sit still for {results['still_minutes']} minutes, then are all taken. "
        "OWLv2's measured recall is kept exactly, but each camera's hit or miss on each object persists for the "
        f"stated time. {len(results['seeds'])} runs each. **The correlation time of a real detector has not been "
        "measured**; 0 s is the independence every absence figure above assumes.",
        "",
        "| miss correlation | tracker assumes | " + " | ".join(f"{item}: false gone /h" for item in ITEMS) + " | " +
        " | ".join(f"{item}: longest unseen" for item in ITEMS) + " |",
        "|---|---|" + "---|" * (2 * len(ITEMS)),
    ]
    for case in results["cases"]:
        runs = case["runs"]
        gone = [np.mean([run["false_gone_per_hour"][item] for run in runs]) for item in ITEMS]
        unseen = [max(run["longest_unseen_run_s"][item] for run in runs) for item in ITEMS]
        lines.append(f"| {case['miss_correlation_s']:.0f} s | {case.get('tracker_assumes_s', 0.0):.0f} s | " + " | ".join(f"{g:.1f}" for g in gone) + " | " +
                     " | ".join(f"{u:.0f} s" for u in unseen) + " |")
    lines += [
        "",
        "And when they really are taken -- the cost side, which correlation should not change much:",
        "",
        "| miss correlation | tracker assumes | " + " | ".join(f"{item} reported gone after" for item in ITEMS) + " |",
        "|---|---|" + "---|" * len(ITEMS),
    ]
    for case in results["cases"]:
        lines.append(f"| {case['miss_correlation_s']:.0f} s | {case.get('tracker_assumes_s', 0.0):.0f} s | " +
                     " | ".join(_delays(case["runs"], item) for item in ITEMS) + " |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_markdown(run()))
