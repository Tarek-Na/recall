"""Pixels as a second witness: does checking the spot win back the speed that miss correlation cost?

Counting absence in OWLv2's measured miss correlation time (60 s) stopped still
objects being called gone, and made a real removal take minutes to report.
:class:`~perception.runtime.change.ViewChangeMonitor` checks whether the patch
of image an object lay on still looks as it did when the object was last seen;
a run of misses that all came with a changed patch is believed on the old
schedule.

Four items sit still for half an hour under a detector whose misses persist
50 s (inside OWLv2's measured 49-71 s), then are all taken. Frames are rendered:
the room's textured background and each item as a small dark patch, with fresh
sensor noise every frame. Three conditions: without the monitor, with it, and
with it while the light drops to three quarters halfway through -- the case
that must not read as change.

The items are flat patches and the noise is Gaussian. A real camera's noise,
compression and shadows are not modelled, which is why the monitor learns its
threshold from each camera's own sightings rather than using a number set here.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from perception.clock import ManualClock
from perception.detection import DetectorProfile, MockDetector, SceneObject
from perception.runtime.change import ViewChangeMonitor
from perception.runtime.pipeline import PerceptionPipeline
from perception.simulation import default_room
from perception.simulation.render import item_planes, render_planes
from perception.storage import ItemStore
from perception.tracking import ObjectTracker, TrackerConfig

SWEEP_S = 2.0
STILL_MINUTES = 30
REMOVAL_MINUTES = 20
SEEDS = (0, 1, 2)
DETECTOR_CORRELATION_S = 50.0
TRACKER_ASSUMES_S = 60.0
NOISE_SIGMA = 3.0
DIMMED_GAIN = 0.75
ITEMS = ("glasses", "phone", "remote", "wallet")
CONDITIONS = (("without the pixel check", False, False), ("with it", True, False),
              ("with it, light dropping to 75% halfway", True, True))


def _items(room):
    return [
        SceneObject("glasses", "glasses", room.point_on("dining_table", 0.5, 0.7), size_m=0.14),
        SceneObject("phone", "phone", room.point_on("coffee_table", 0.5, 0.4), size_m=0.15),
        SceneObject("remote", "remote", room.point_on("sideboard", 0.6, 0.5), size_m=0.16),
        SceneObject("wallet", "wallet", room.point_on("kitchen_counter", 0.5, 0.6), size_m=0.11),
    ]


class _Camera:
    """Noise-free grey renders per scene, rendered once; every frame adds fresh noise and light."""

    def __init__(self, room, seed):
        self.room, self.seed, self.cache = room, seed, {}

    def frames(self, objects, rng, gain=1.0):
        key = tuple(sorted(obj.item_id for obj in objects))
        if key not in self.cache:
            self.cache[key] = {name: render_planes(camera, item_planes(objects), seed=self.seed,
                                                   noise_sigma=0)[:, :, 0].astype(np.float32)
                               for name, camera in self.room.cameras.items()}
        return {name: np.clip(image * gain + rng.standard_normal(image.shape, dtype=np.float32) * NOISE_SIGMA,
                              0, 255).astype(np.uint8)
                for name, image in self.cache[key].items()}


def run_case(room, seed, *, monitor: bool, dim: bool, still_minutes=STILL_MINUTES,
             removal_minutes=REMOVAL_MINUTES) -> dict:
    clock = ManualClock(1_700_000_000.0)
    store = ItemStore(clock=clock)
    objects = _items(room)
    detector = MockDetector(cameras=room.cameras, objects=list(objects),
                            profile=DetectorProfile.measured_per_item(miss_correlation_s=DETECTOR_CORRELATION_S),
                            rng=np.random.default_rng(seed))
    tracker = ObjectTracker(estimator=room.estimator(),
                            config=TrackerConfig(detector_miss_correlation_s=TRACKER_ASSUMES_S))
    for name in ITEMS:
        tracker.register_item(name, name, unique_in_home=True)
        store.register_item(name, name, f"your {name}")
    pipeline = PerceptionPipeline(detector, tracker, store, list(ITEMS),
                                  view_changes=ViewChangeMonitor() if monitor else None)
    camera, rng = _Camera(room, seed), np.random.default_rng(10_000 + seed)

    def gone_in(report):
        return [line.split()[0] for line in report.events
                if line.endswith(" disappeared") and not line.startswith("unidentified")]

    still = int(still_minutes * 60 / SWEEP_S)
    false_gone, changed_while_there = Counter(), 0
    for index in range(still):
        gain = DIMMED_GAIN if dim and index >= still // 2 else 1.0
        frames = camera.frames(objects, rng, gain)
        if monitor:
            changed_while_there += len(pipeline.view_changes.changed(tracker, frames, list(room.cameras)))
        for name in gone_in(pipeline.step(frames, clock.now())):
            false_gone[name] += 1
        clock.advance(SWEEP_S)

    detector.set_objects([])
    removed_at, reported = clock.now(), {}
    for index in range(int(removal_minutes * 60 / SWEEP_S)):
        now = clock.now()
        frames = camera.frames([], rng, DIMMED_GAIN if dim else 1.0)
        for name in gone_in(pipeline.step(frames, now)):
            reported.setdefault(name, now - removed_at)
        clock.advance(SWEEP_S)
    return {
        "false_gone_per_hour": {name: false_gone[name] / (still_minutes / 60) for name in ITEMS},
        "changed_calls_while_there_per_hour": changed_while_there / (still_minutes / 60),
        "reported_gone_after_s": {name: reported.get(name) for name in ITEMS},
    }


def run(seeds=SEEDS) -> dict:
    room = default_room(with_distortion=True)
    return {
        "still_minutes": STILL_MINUTES, "removal_minutes": REMOVAL_MINUTES, "sweep_s": SWEEP_S,
        "detector_correlation_s": DETECTOR_CORRELATION_S, "tracker_assumes_s": TRACKER_ASSUMES_S,
        "seeds": list(seeds),
        "conditions": [{"condition": label, "runs": [run_case(room, seed, monitor=monitor, dim=dim) for seed in seeds]}
                       for label, monitor, dim in CONDITIONS],
    }


def _delays(runs, item):
    values = [run["reported_gone_after_s"][item] for run in runs]
    found = [v for v in values if v is not None]
    if not found:
        return "not within the window"
    text = f"{min(found):.0f}-{max(found):.0f} s" if min(found) != max(found) else f"{found[0]:.0f} s"
    return text if len(found) == len(values) else f"{text} ({len(values) - len(found)} not within the window)"


def format_markdown(results: dict) -> str:
    lines = [
        "## Pixels as a second witness to absence",
        "",
        f"Glasses, phone, remote and wallet sit still for {results['still_minutes']} minutes, then are all taken; "
        f"the detector's misses persist {results['detector_correlation_s']:.0f} s and the tracker counts absence "
        f"in {results['tracker_assumes_s']:.0f} s. Rendered frames: textured room, items as small dark patches, "
        f"fresh sensor noise each frame. {len(results['seeds'])} runs each; removals watched for "
        f"{results['removal_minutes']} minutes. Flat patches and Gaussian noise -- a real camera's compression and "
        "shadows are not modelled.",
        "",
        "| condition | " + " | ".join(f"{item}: false gone /h" for item in ITEMS) +
        " | spots called changed while the item was there, /h |",
        "|---|" + "---|" * (len(ITEMS) + 1),
    ]
    for case in results["conditions"]:
        runs = case["runs"]
        gone = [np.mean([run["false_gone_per_hour"][item] for run in runs]) for item in ITEMS]
        changed = np.mean([run["changed_calls_while_there_per_hour"] for run in runs])
        lines.append(f"| {case['condition']} | " + " | ".join(f"{g:.1f}" for g in gone) + f" | {changed:.1f} |")
    lines += ["", "| condition | " + " | ".join(f"{item} reported gone after" for item in ITEMS) + " |",
              "|---|" + "---|" * len(ITEMS)]
    for case in results["conditions"]:
        lines.append(f"| {case['condition']} | " + " | ".join(_delays(case["runs"], item) for item in ITEMS) + " |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_markdown(run()))
