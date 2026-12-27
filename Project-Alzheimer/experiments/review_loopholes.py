"""The loopholes a critical review found, measured with each fix switched off and on.

Each is a situation a real home produces and the synthetic room did not, until
it was staged: an open-vocabulary detector that raises duplicate boxes, calls a
phone a remote now and then, or finds a dull wallet in one sweep in five; and a
phone put down on a seat the surface model does not have. The fix for each is
switched off by replacing the one method that implements it, so the "before"
column is the same code minus that fix, not an older version of everything.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager

import numpy as np

from perception.clock import ManualClock
from perception.detection import Detection, DetectorProfile, MockDetector, SceneObject
from perception.geometry.errors import GeometryError
from perception.runtime.pipeline import PerceptionPipeline
from perception.simulation import default_room
from perception.storage import ItemStore
from perception.tracking import ObjectTracker, TrackState, association
from perception.tracking.tracker import ObjectTracker as _Tracker

SWEEP_S = 2.0
FRAME = np.zeros((720, 1280, 3), np.uint8)


@contextmanager
def _without(fix: str):
    """The same code with one fix taken out."""
    saved = []

    def replace(owner, name, value):
        saved.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    if fix == "adaptive absence":
        replace(_Tracker, "misses_for_absence", lambda self, track: 1)
    elif fix == "label conflicts":
        replace(_Tracker, "_apply_label_conflicts", lambda self: None)
    elif fix == "joining views":
        replace(_Tracker, "_join_views_of_one_object", lambda self, matched, leftover: matched)
        replace(_Tracker, "_confirms_precise_position", lambda self, track, observations: False)
    elif fix == "duplicate suppression":
        replace(association, "suppress_duplicates", lambda detections, already=(): list(detections))
        replace(_Tracker, "_merge_coincident_tracks", lambda self: None)
    elif fix is not None:
        raise ValueError(fix)
    try:
        yield
    finally:
        for owner, name, value in reversed(saved):
            setattr(owner, name, value)


class _Duplicating:
    def __init__(self, inner, rate, rng):
        self.inner, self.rate, self.rng = inner, rate, rng

    def detect(self, frame, camera, timestamp):
        found = self.inner.detect(frame, camera, timestamp)
        return found + [Detection(d.camera_name, d.label, d.score * 0.9, d.bbox_px + self.rng.normal(0, 3, 4),
                                  d.timestamp) for d in found if self.rng.random() < self.rate]


class _Mislabelling:
    def __init__(self, inner, rate, rng):
        self.inner, self.rate, self.rng = inner, rate, rng

    def detect(self, frame, camera, timestamp):
        return [Detection(d.camera_name, "remote", d.score, d.bbox_px, d.timestamp)
                if d.label == "phone" and self.rng.random() < self.rate else d
                for d in self.inner.detect(frame, camera, timestamp)]


def _pipeline(room, detector, items):
    clock = ManualClock(1_700_000_000.0)
    store = ItemStore(clock=clock)
    tracker = ObjectTracker(estimator=room.estimator())
    for item in items:
        tracker.register_item(item, item, unique_in_home=True)
        store.register_item(item, item, f"the {item}")
    return PerceptionPipeline(detector, tracker, store, list(items)), clock, store, tracker


def _sweep(pipeline, clock, room):
    report = pipeline.step({name: FRAME for name in room.cameras}, clock.now())
    clock.advance(SWEEP_S)
    return report


def still_wallet(room, seed=0, still_minutes=40, removal_minutes=6) -> dict:
    """A wallet sitting still, then taken: false 'gone' per hour, and how long the real one takes."""
    objects = [SceneObject("wallet", "wallet", room.point_on("dining_table", 0.4, 0.5), size_m=0.11),
               SceneObject("glasses", "glasses", room.point_on("coffee_table", 0.4, 0.5), size_m=0.14)]
    detector = MockDetector(cameras=room.cameras, objects=objects, profile=DetectorProfile.measured_per_item(),
                            rng=np.random.default_rng(seed))
    pipeline, clock, _, _ = _pipeline(room, detector, ["wallet", "glasses"])
    false_gone = Counter()
    for _ in range(int(still_minutes * 60 / SWEEP_S)):
        for line in _sweep(pipeline, clock, room).events:
            if line.endswith(" disappeared") and not line.startswith("unidentified"):
                false_gone[line.split()[0]] += 1
    detector.set_objects([])
    removed_at, reported = clock.now(), {}
    for _ in range(int(removal_minutes * 60 / SWEEP_S)):
        now = clock.now()
        for line in _sweep(pipeline, clock, room).events:
            name = line.split()[0]
            if line.endswith(" disappeared") and name not in reported:
                reported[name] = now - removed_at
    hours = still_minutes / 60
    return {"false_gone_per_hour": {k: false_gone[k] / hours for k in ("wallet", "glasses")},
            "reported_gone_after_s": {k: reported.get(k) for k in ("wallet", "glasses")}}


def phone_called_remote(room, seed=0, minutes=30) -> dict:
    """The phone on the counter, one box in five called a remote, the remote in a drawer."""
    phone = SceneObject("phone", "phone", room.point_on("kitchen_counter", 0.5, 0.5), size_m=0.15)
    mock = MockDetector(cameras=room.cameras, objects=[phone], profile=DetectorProfile.measured_per_item(),
                        rng=np.random.default_rng(seed))
    pipeline, clock, store, _ = _pipeline(room, _Mislabelling(mock, 0.2, np.random.default_rng(seed + 7)),
                                          ["phone", "remote"])
    sweeps, claimed = int(minutes * 60 / SWEEP_S), 0
    for _ in range(sweeps):
        _sweep(pipeline, clock, room)
        claimed += "can see the remote" in store.where_is("remote").describe()
    return {"remote_claimed_share": claimed / sweeps}


def phone_on_unmodelled_seat(room, seed=0, minutes=20, seat=(3.4, 3.0, 0.45)) -> dict:
    seat = np.array(seat)
    detector = MockDetector(cameras=room.cameras, objects=[SceneObject("phone", "phone", seat, size_m=0.15)],
                            profile=DetectorProfile.measured_per_item(), rng=np.random.default_rng(seed))
    pipeline, clock, _, tracker = _pipeline(room, detector, ["phone"])
    sweeps, most, wrong, errors = int(minutes * 60 / SWEEP_S), 0, 0, []
    for n in range(sweeps):
        _sweep(pipeline, clock, room)
        most = max(most, sum(1 for t in tracker.reportable_tracks
                             if t.label == "phone" and t.state is TrackState.CONFIRMED))
        track = tracker.track_for_item("phone")
        if n >= 60 and track is not None:
            error = float(np.linalg.norm(track.position_world[:2] - seat[:2]))
            errors.append(error)
            wrong += error > 0.5
    return {"most_confirmed_tracks": most, "answered_over_half_a_metre_out": wrong / (sweeps - 60),
            "median_error_m": float(np.median(errors)) if errors else None}


def duplicate_boxes(room, seed=0, minutes=20) -> dict:
    objects = [SceneObject(name, name, room.point_on(surface, 0.5, 0.5), size_m=size)
               for name, surface, size in (("glasses", "dining_table", 0.14), ("phone", "kitchen_counter", 0.15),
                                           ("remote", "coffee_table", 0.16))]
    mock = MockDetector(cameras=room.cameras, objects=objects, profile=DetectorProfile.measured_per_item(),
                        rng=np.random.default_rng(seed))
    pipeline, clock, _, tracker = _pipeline(room, _Duplicating(mock, 0.3, np.random.default_rng(seed + 9)),
                                            ["phone", "remote"])
    sweeps, ghost_sweeps = int(minutes * 60 / SWEEP_S), 0
    for _ in range(sweeps):
        _sweep(pipeline, clock, room)
        labels = Counter(t.label for t in tracker.reportable_tracks if t.state is TrackState.CONFIRMED)
        ghost_sweeps += any(count > 1 for count in labels.values())
    return {"sweeps_with_a_ghost_track": ghost_sweeps / sweeps}


def two_view_coincidences(room, seed=0, trials=20000) -> dict:
    """How often rays to two different objects, from two cameras, meet as if they were one."""
    estimator, rng = room.estimator(), np.random.default_rng(seed)
    surfaces, names = list(room.surface_model), list(room.cameras)
    tested = agreed = 0
    for _ in range(trials):
        points = []
        for _ in range(2):
            surface = surfaces[rng.integers(len(surfaces))]
            points.append(np.array([rng.uniform(*surface.x_bounds), rng.uniform(*surface.y_bounds),
                                    surface.height_m + 0.03]))
        if np.linalg.norm(points[0] - points[1]) < 0.3:
            continue
        a, b = (room.cameras[name] for name in rng.choice(names, 2, replace=False))
        (pa, va), (pb, vb) = a.project_one(points[0]), b.project_one(points[1])
        if not (va and vb):
            continue
        tested += 1
        try:
            fix = estimator.estimate([(a, pa), (b, pb)])
        except GeometryError:
            continue
        agreed += fix.method == "multi_view" and fix.quality["ray_rms_distance_m"] <= association.DEFAULT_MAX_RAY_RMS_M
    return {"pairs": tested, "agreeing_share": agreed / tested}


CASES = (
    ("adaptive absence", still_wallet),
    ("label conflicts", phone_called_remote),
    ("joining views", phone_on_unmodelled_seat),
    ("duplicate suppression", duplicate_boxes),
)


def run() -> dict:
    room = default_room(with_distortion=True)
    results = {}
    for fix, case in CASES:
        with _without(fix):
            before = case(room)
        results[fix] = {"without": before, "with": case(room)}
    results["two-view coincidences"] = two_view_coincidences(room)
    return results


def format_markdown(results: dict) -> str:
    absence, labels = results["adaptive absence"], results["label conflicts"]
    seat, duplicates = results["joining views"], results["duplicate suppression"]
    coincidences = results["two-view coincidences"]

    def gone(side, item):
        after = absence[side]["reported_gone_after_s"][item]
        return "never" if after is None else f"{after:.0f} s"

    return "\n".join([
        "## Loopholes found in review",
        "",
        "Each fix switched off and on in the same code. OWLv2's measured recall throughout.",
        "",
        "| situation | measure | without the fix | with it |",
        "|---|---|---|---|",
        f"| wallet sitting still for 40 min | declared gone, per hour | "
        f"{absence['without']['false_gone_per_hour']['wallet']:.1f} | {absence['with']['false_gone_per_hour']['wallet']:.1f} |",
        f"| wallet then taken | reported gone after | {gone('without', 'wallet')} | {gone('with', 'wallet')} |",
        f"| glasses then taken | reported gone after | {gone('without', 'glasses')} | {gone('with', 'glasses')} |",
        f"| phone on the counter, 1 box in 5 called a remote, remote in a drawer | \"I can see the remote\" | "
        f"{labels['without']['remote_claimed_share']:.0%} of the time | {labels['with']['remote_claimed_share']:.0%} |",
        f"| phone on a seat the surface model lacks | most confirmed phone tracks | "
        f"{seat['without']['most_confirmed_tracks']} | {seat['with']['most_confirmed_tracks']} |",
        f"| | answer over 0.5 m out | {seat['without']['answered_over_half_a_metre_out']:.0%} | "
        f"{seat['with']['answered_over_half_a_metre_out']:.0%} |",
        f"| | median error | {seat['without']['median_error_m']:.2f} m | {seat['with']['median_error_m']:.3f} m |",
        f"| 3 in 10 boxes duplicated | sweeps with a second track of one object | "
        f"{duplicates['without']['sweeps_with_a_ghost_track']:.0%} | {duplicates['with']['sweeps_with_a_ghost_track']:.0%} |",
        "",
        f"Not fixed, and why view-joining needs three cameras when another object of the kind is about: rays to "
        f"two *different* objects from two cameras meet within 5 cm, inside the room, in "
        f"{coincidences['agreeing_share']:.1%} of {coincidences['pairs']} random pairings. Two views alone cannot "
        "tell one object from two without an appearance signal, and OWLv2 gives none.",
        "",
    ])


if __name__ == "__main__":
    print(format_markdown(run()))
