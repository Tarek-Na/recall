"""People blocking the view: false "gone" reports, and what discounting blocked cameras costs.

A person moves about the room for an hour -- standing at the dining table, the
sideboard, the kitchen counter, sitting on the sofa by the coffee table, leaving
the room -- while four items stay exactly where they are. Every "disappeared"
in that hour is false. Then a second case, the one the discount must not
spoil: someone walks to the dining table, picks up the glasses, and leaves.

Three detector settings:

- **not looking for people** -- the detector as configured before this
  measurement, and the baseline;
- **people found 95% / 80% of the time** -- a ``person`` box per camera per
  frame at that rate, which the tracker uses to discount cameras whose view of
  an object is covered. Both rates are assumptions, not measurements.

OWLv2's measured per-item recall and false-alarm rate throughout. The person is
a cylinder, so this measures the mechanism, not how a real body occludes.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from perception.clock import ManualClock
from perception.detection import DetectorProfile, MockDetector, SceneObject
from perception.runtime.pipeline import PerceptionPipeline
from perception.simulation import SimulatedPerson, default_room
from perception.storage import ItemStore
from perception.tracking import ObjectTracker, TrackerConfig

SWEEP_S = 2.0
MINUTES = 60
SEEDS = (0, 1, 2)
WALK_M_PER_S = 1.0
FRAME = np.zeros((720, 1280, 3), np.uint8)
SETTINGS = (  # (label, person recall, occluder margin in px; None for the default)
    ("nobody in the room", 0.0, None),
    ("not looking for people", 0.0, None),
    ("people found 95% of the time", 0.95, None),
    ("people found 95%, no margin round their boxes", 0.95, 0.0),
    ("people found 80% of the time", 0.80, None),
)

# Where a person stands or sits, and how tall they are there. ``None`` is out of the room.
STATIONS = {
    "dining table": ((2.0, 2.05), 1.70),
    "sideboard": ((0.80, 2.25), 1.70),
    "kitchen counter": ((4.30, 1.05), 1.70),
    "sofa": ((1.20, 3.70), 1.25),
    "middle of the room": ((2.6, 2.4), 1.70),
    "out of the room": (None, None),
}
DOOR = (4.6, 3.6)


def _items(room):
    return [
        SceneObject("glasses", "glasses", room.point_on("dining_table", 0.5, 0.7), size_m=0.14),
        SceneObject("phone", "phone", room.point_on("coffee_table", 0.5, 0.4), size_m=0.15),
        SceneObject("remote", "remote", room.point_on("sideboard", 0.6, 0.5), size_m=0.16),
        SceneObject("wallet", "wallet", room.point_on("kitchen_counter", 0.5, 0.6), size_m=0.11),
    ]


class _Routine:
    """A person moving between stations at walking pace, dwelling at each."""

    def __init__(self, rng, seconds):
        self.segments = []  # (start, end, from_xy, to_xy, height); from_xy None = out of the room
        t, here, height = 0.0, None, None
        names = list(STATIONS)
        while t < seconds:
            name = names[rng.integers(len(names))]
            there, there_height = STATIONS[name]
            if (there is None) != (here is None) or (there is not None and there != here):
                start = here if here is not None else DOOR
                end = there if there is not None else DOOR
                walk = float(np.hypot(end[0] - start[0], end[1] - start[1])) / WALK_M_PER_S
                self.segments.append((t, t + walk, start, end, 1.70))
                t += walk
            dwell = float(rng.uniform(20.0, 240.0))
            self.segments.append((t, t + dwell, there, there, there_height))
            t += dwell
            here, height = there, there_height

    def people_at(self, t):
        for start, end, a, b, height in self.segments:
            if start <= t < end:
                if a is None:
                    return []
                f = 0.0 if end <= start else (t - start) / (end - start)
                xy = (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
                return [SimulatedPerson(xy, height_m=height)]
        return []


def _pipeline(room, objects, person_recall, seed, margin=None):
    clock = ManualClock(1_700_000_000.0)
    store = ItemStore(clock=clock)
    detector = MockDetector(cameras=room.cameras, objects=list(objects),
                            profile=DetectorProfile.measured_per_item(person_recall=person_recall),
                            rng=np.random.default_rng(seed))
    config = TrackerConfig() if margin is None else TrackerConfig(occluder_margin_px=margin)
    tracker = ObjectTracker(estimator=room.estimator(), config=config)
    names = [obj.item_id for obj in objects]
    for name in names:
        tracker.register_item(name, name, unique_in_home=True)
        store.register_item(name, name, f"your {name}")
    return PerceptionPipeline(detector, tracker, store, names), detector, clock, store, tracker


def _sweep(pipeline, clock, room):
    report = pipeline.step({name: FRAME for name in room.cameras}, clock.now())
    clock.advance(SWEEP_S)
    return report


def _gone(report):
    return [line.split()[0] for line in report.events
            if line.endswith(" disappeared") and not line.startswith("unidentified")]


def lived_in_hour(room, person_recall, seed, minutes=MINUTES, margin=None, with_people=True) -> dict:
    objects = _items(room)
    pipeline, detector, clock, store, tracker = _pipeline(room, objects, person_recall, seed, margin)
    routine = _Routine(np.random.default_rng(1000 + seed), minutes * 60)
    false_gone, visible, blocked_sweeps = Counter(), Counter(), 0
    sweeps = int(minutes * 60 / SWEEP_S)
    for index in range(sweeps):
        detector.people = routine.people_at(index * SWEEP_S) if with_people else []
        blocked_sweeps += any(person.blocks(camera, obj.centre_world) for person in detector.people
                              for obj in objects for camera in room.cameras.values())
        for name in _gone(_sweep(pipeline, clock, room)):
            false_gone[name] += 1
        for obj in objects:
            visible[obj.item_id] += store.where_is(obj.item_id).status == "visible"
    hours = minutes / 60
    return {
        "false_gone_per_hour": {obj.item_id: false_gone[obj.item_id] / hours for obj in objects},
        "visible_share": {obj.item_id: visible[obj.item_id] / sweeps for obj in objects},
        "sweeps_with_a_view_blocked": blocked_sweeps / sweeps,
        "person_tracks": sum(1 for track in tracker.tracks if track.label == "person"),
    }


def taken_by_someone(room, person_recall, seed, margin=None) -> dict:
    """Walk in, stand at the table, pick up the glasses, leave: when is the loss reported?"""
    objects = _items(room)
    pipeline, detector, clock, store, tracker = _pipeline(room, objects, person_recall, seed, margin)
    for _ in range(int(120 / SWEEP_S)):  # settle, nobody in the room
        _sweep(pipeline, clock, room)
    table, _ = STATIONS["dining table"]
    walk_in = float(np.hypot(table[0] - DOOR[0], table[1] - DOOR[1])) / WALK_M_PER_S
    stand, taken_after = 30.0, 5.0
    removed_at, reported_after, t = None, None, 0.0
    while t < walk_in * 2 + stand + 600:
        if t < walk_in:
            f = t / walk_in
            xy = (DOOR[0] + f * (table[0] - DOOR[0]), DOOR[1] + f * (table[1] - DOOR[1]))
        elif t < walk_in + stand:
            xy = table
            if removed_at is None and t >= walk_in + taken_after:
                detector.remove("glasses")
                removed_at = t
        elif t < 2 * walk_in + stand:
            f = (t - walk_in - stand) / walk_in
            xy = (table[0] + f * (DOOR[0] - table[0]), table[1] + f * (DOOR[1] - table[1]))
        else:
            xy = None
        detector.people = [] if xy is None else [SimulatedPerson(xy)]
        if "glasses" in _gone(_sweep(pipeline, clock, room)) and reported_after is None:
            reported_after = t - removed_at
        t += SWEEP_S
    return {"reported_after_s": reported_after, "person_left_after_s": 2 * walk_in + stand - removed_at}


SEATED_AT = (2.0, 1.95)  # torso 15 cm back from the dining table's north edge
SEATED_MINUTES = 10


def sat_in_front(room, person_recall, seed, margin=None, take_after_s=None) -> dict:
    """Someone sits at the table for ten minutes with the glasses just in front of them.

    The case the discount exists for: the glasses 5 cm in from the edge, where
    a seated body hides them from every corner camera. With ``take_after_s``
    the glasses are picked up that long after sitting down, and the cost is how
    long after that the loss is reported -- not before the person gets up.
    """
    glasses = SceneObject("glasses", "glasses", (SEATED_AT[0], 1.75, 0.75), size_m=0.14)
    pipeline, detector, clock, store, tracker = _pipeline(room, [glasses], person_recall, seed, margin)
    for _ in range(int(60 / SWEEP_S)):
        _sweep(pipeline, clock, room)
    seated, false_gone, visible, reported, removed_at = int(SEATED_MINUTES * 60 / SWEEP_S), 0, 0, None, None
    for index in range(seated + int(120 / SWEEP_S)):
        t = index * SWEEP_S
        detector.people = [SimulatedPerson(SEATED_AT, height_m=1.25)] if index < seated else []
        if take_after_s is not None and removed_at is None and t >= take_after_s:
            detector.remove("glasses")
            removed_at = t
        gone = "glasses" in _gone(_sweep(pipeline, clock, room))
        if removed_at is None:
            false_gone += gone
        elif gone and reported is None:
            reported = t - removed_at
        if index < seated:
            visible += store.where_is("glasses").status == "visible"
    return {"false_gone": false_gone, "visible_share_while_seated": visible / seated,
            "reported_after_s": reported, "got_up_after_s": None if removed_at is None else seated * SWEEP_S - removed_at}


def run(seeds=SEEDS, minutes=MINUTES) -> dict:
    room = default_room(with_distortion=True)
    results = {"minutes": minutes, "sweep_s": SWEEP_S, "seeds": list(seeds), "settings": []}
    results["seated"] = []
    for cameras in (4, 2):
        seated_room = default_room(with_distortion=True, n_cameras=cameras)
        for label, recall, margin in SETTINGS[1:]:
            results["seated"].append({
                "cameras": cameras, "setting": label,
                "stays": [sat_in_front(seated_room, recall, seed, margin) for seed in seeds],
                "taken": [sat_in_front(seated_room, recall, seed, margin, take_after_s=60.0) for seed in seeds],
            })
    for label, recall, margin in SETTINGS:
        results["settings"].append({
            "setting": label, "person_recall": recall,
            "occluder_margin_px": TrackerConfig().occluder_margin_px if margin is None else margin,
            "hour": [lived_in_hour(room, recall, seed, minutes, margin, label != "nobody in the room")
                     for seed in seeds],
            "taken": [] if label == "nobody in the room" else [taken_by_someone(room, recall, seed, margin)
                                                               for seed in seeds],
        })
    return results


def format_markdown(results: dict) -> str:
    items = list(results["settings"][0]["hour"][0]["false_gone_per_hour"])
    blocked = np.mean([run["sweeps_with_a_view_blocked"] for run in results["settings"][1]["hour"]])
    lines = [
        "## People blocking the view",
        "",
        f"A person moves about the room for {results['minutes']} minutes while glasses, phone, remote and wallet "
        f"stay put; some camera's view of some item is blocked in {blocked:.0%} of sweeps. Every \"disappeared\" "
        f"is false. {len(results['seeds'])} runs each, OWLv2's measured recall. Person-detection rates are "
        "assumed, not measured.",
        "",
        "| detector | " + " | ".join(f"{item}: false gone /h" for item in items) + " | " +
        " | ".join(f"{item} visible" for item in items) + " | person tracks |",
        "|---|" + "---|" * (2 * len(items) + 1),
    ]
    for setting in results["settings"]:
        runs = setting["hour"]
        gone = [np.mean([run["false_gone_per_hour"][item] for run in runs]) for item in items]
        shown = [np.mean([run["visible_share"][item] for run in runs]) for item in items]
        tracks = sum(run["person_tracks"] for run in runs)
        lines.append(f"| {setting['setting']} | " + " | ".join(f"{value:.1f}" for value in gone) + " | " +
                     " | ".join(f"{value:.0%}" for value in shown) + f" | {tracks} |")
    lines += [
        "",
        "The cost, when someone really does take something: they walk to the dining table, pick up the glasses "
        "five seconds after arriving, stand there 25 s more, and leave.",
        "",
        "| detector | reported gone after the glasses were taken | person out of the way after |",
        "|---|---|---|",
    ]
    for setting in results["settings"]:
        if not setting["taken"]:
            continue
        after = [run["reported_after_s"] for run in setting["taken"]]
        shown = ", ".join("never" if a is None else f"{a:.0f} s" for a in after)
        left = setting["taken"][0]["person_left_after_s"]
        lines.append(f"| {setting['setting']} | {shown} | {left:.0f} s |")
    lines += [
        "",
        f"The case the discount is for: someone sits at the dining table for {SEATED_MINUTES} minutes with the "
        "glasses 5 cm in from the edge in front of them, hidden from every camera. \"Taken\": picked up a minute "
        "after sitting down, the person staying seated.",
        "",
        "| cameras | detector | glasses still there: falsely gone | answered \"visible\" while seated | "
        "taken: reported gone after | taken: person got up after |",
        "|---|---|---|---|---|---|",
    ]
    for case in results.get("seated", []):
        gone = sum(run["false_gone"] for run in case["stays"])
        shown = np.mean([run["visible_share_while_seated"] for run in case["stays"]])
        after = ", ".join("never" if run["reported_after_s"] is None else f"{run['reported_after_s']:.0f} s"
                          for run in case["taken"])
        up = case["taken"][0]["got_up_after_s"]
        lines.append(f"| {case['cameras']} | {case['setting']} | {gone} in {len(case['stays'])} runs | "
                     f"{shown:.0%} | {after} | {up:.0f} s |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_markdown(run()))
