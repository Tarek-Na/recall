"""False alarms that repeat: what they do to the answers, and what dismissing one costs.

The tracker's defence against false positives -- a detection only one camera
reports must agree with itself ten times before it is believed -- works because
random false alarms land somewhere new each frame. Measured here, a quarter of
a random false alarm per camera per frame (OWLv2's operating point, five items)
never produced a claim in half an hour.

An open-vocabulary detector's worst false alarms are not random. A picture frame
that reads as a phone from one camera reads as one every frame. This measures a
:class:`~perception.detection.Confuser` of that kind on the sideboard, with the
person's phone in their pocket the whole time: how soon the system claims to
see a phone, and how much of the time it goes on claiming it. Then the same with
the confuser dismissed as soon as the claim appears -- and the price of that: a
real phone later put down at the dismissed spot, and one put down elsewhere.
"""

from __future__ import annotations

import numpy as np

from perception.clock import ManualClock
from perception.detection import Confuser, DetectorProfile, MockDetector, SceneObject
from perception.runtime.pipeline import PerceptionPipeline
from perception.simulation import default_room
from perception.storage import ItemStore
from perception.tracking import ObjectTracker, TrackerConfig

SWEEP_S = 2.0
MINUTES = 20
SEEDS = (0, 1)
CONFUSER_CASES = (
    ("one camera, 30% of frames", ("cam_se",), 0.3),
    ("one camera, 60% of frames", ("cam_se",), 0.6),
    ("two cameras, 10% of frames", ("cam_se", "cam_nw"), 0.1),
    ("two cameras, 30% of frames", ("cam_se", "cam_nw"), 0.3),
)


def _claims_a_phone(answer: str) -> bool:
    return "can see" in answer and "phone" in answer


class _Session:
    def __init__(self, room, confusers, *, unique: bool, seed: int):
        self.room = room
        self.clock = ManualClock(1_700_000_000.0)
        self.store = ItemStore(clock=self.clock)
        glasses = SceneObject("g", "glasses", room.point_on("dining_table", 0.4, 0.5), size_m=0.14)
        self.detector = MockDetector(cameras=room.cameras, objects=[glasses], confusers=list(confusers),
                                     profile=DetectorProfile.measured_per_item(), rng=np.random.default_rng(seed))
        tracker = ObjectTracker(estimator=room.estimator(), config=TrackerConfig(lost_after_s=30.0))
        tracker.register_item("phone", "phone", unique_in_home=unique)
        self.store.register_item("phone", "phone", "your phone")
        self.pipeline = PerceptionPipeline(self.detector, tracker, self.store, ["phone"])
        self.frame = np.zeros((720, 1280, 3), np.uint8)

    def sweep(self) -> str:
        self.pipeline.step({name: self.frame for name in self.room.cameras}, self.clock.now())
        answer = self.store.where_is("phone").describe()
        self.clock.advance(SWEEP_S)
        return answer

    def dismiss_claim(self) -> bool:
        """What a carer would do on hearing it: say the phone it sees is not one."""
        status = self.store.where_is("phone")
        visible = [s for s in status.unidentified_sightings if s.status == "visible"]
        if visible:
            self.store.dismiss_sighting(visible[0].track_id, note="picture frame")
            return True
        if status.status == "visible":
            self.store.dismiss("phone", status.position_world, note="picture frame")
            return True
        return False


def _run_case(room, confusers, *, unique: bool, dismiss: bool, seed: int, minutes: float = MINUTES) -> dict:
    session = _Session(room, confusers, unique=unique, seed=seed)
    sweeps = int(minutes * 60 / SWEEP_S)
    first_claim, claiming, dismissed_at = None, 0, None
    for index in range(sweeps):
        answer = session.sweep()
        if _claims_a_phone(answer):
            claiming += 1
            if first_claim is None:
                first_claim = index * SWEEP_S
            if dismiss and dismissed_at is None and session.dismiss_claim():
                dismissed_at = index * SWEEP_S
    return {"first_claim_s": first_claim, "claiming_fraction": claiming / sweeps, "dismissed_at_s": dismissed_at,
            "answer": session.store.where_is("phone").describe()}


def _price_of_dismissing(room, seed: int) -> dict:
    """A dismissed confuser, then the real phone put down: at the spot, and elsewhere."""
    sideboard = room.point_on("sideboard", 0.5, 0.5)
    outcomes = {}
    for where, point in (("at the dismissed spot", sideboard), ("on the dining table", room.point_on("dining_table", 0.7, 0.3))):
        session = _Session(room, [Confuser("frame", "phone", sideboard, 0.15, ("cam_se",), 0.6)], unique=True, seed=seed)
        for _ in range(60):
            answer = session.sweep()
            if _claims_a_phone(answer):
                session.dismiss_claim()
        phone = SceneObject("phone", "phone", point, size_m=0.15)
        session.detector.set_objects(session.detector.objects + [phone])
        found_after = None
        for index in range(150):
            answer = session.sweep()
            if found_after is None and "I can see your phone now" in answer:
                found_after = index * SWEEP_S
        outcomes[where] = {"found_after_s": found_after, "answer": answer}
    return outcomes


def run() -> dict:
    room = default_room(with_distortion=True)
    sideboard = room.point_on("sideboard", 0.5, 0.5)
    # The phone is marked unique in the home throughout, because that is where a
    # repeated false alarm does the most harm. Without the mark the timings are
    # the same -- the tracker confirms the same track -- and only the wording
    # changes, which one short run records.
    cases = [{"confuser": "none (random false alarms only)", "dismiss": False,
              "runs": [_run_case(room, [], unique=True, dismiss=False, seed=seed) for seed in SEEDS]}]
    for label, cameras, rate in CONFUSER_CASES:
        confusers = [Confuser("frame", "phone", sideboard, 0.15, cameras, rate)]
        for dismiss in (False, True):
            runs = [_run_case(room, confusers, unique=True, dismiss=dismiss, seed=seed) for seed in SEEDS]
            cases.append({"confuser": label, "dismiss": dismiss, "runs": runs})
    wording = _run_case(room, [Confuser("frame", "phone", sideboard, 0.15, ("cam_se", "cam_nw"), 0.3)],
                        unique=False, dismiss=False, seed=0, minutes=1)
    return {"minutes": MINUTES, "sweep_s": SWEEP_S, "seeds": list(SEEDS), "cases": cases,
            "not_unique_answer": wording["answer"], "price_of_dismissing": _price_of_dismissing(room, seed=0)}


def _first(runs) -> str:
    times = [run["first_claim_s"] for run in runs if run["first_claim_s"] is not None]
    if not times:
        return "never"
    shown = f"{min(times):.0f}-{max(times):.0f} s" if len(times) > 1 and min(times) != max(times) else f"{times[0]:.0f} s"
    return shown if len(times) == len(runs) else f"{shown} ({len(times)} of {len(runs)} runs)"


def format_markdown(results: dict) -> str:
    lines = [
        "## False alarms that repeat",
        "",
        f"The phone is in the person's pocket for {results['minutes']} minutes; a picture frame on the sideboard "
        "is taken for a phone by some cameras. Detector: OWLv2's measured recall with random false alarms at its "
        f"operating point. {len(results['seeds'])} runs each; \"claiming\" is the share of sweeps in which "
        "asking for the phone gets \"I can see ... phone\".",
        "",
        "| repeated false alarm | dismissed when heard | first claim | claiming | claims after the dismissal |",
        "|---|---|---|---|---|",
    ]
    sweeps = results["minutes"] * 60 / results["sweep_s"]
    for case in results["cases"]:
        share = np.mean([run["claiming_fraction"] for run in case["runs"]])
        after = "-"
        if case["dismiss"]:
            # The claim that prompted each dismissal is the one heard; count the rest.
            after = str(sum(max(0, round(run["claiming_fraction"] * sweeps) - 1)
                            for run in case["runs"] if run["dismissed_at_s"] is not None))
        lines.append(f"| {case['confuser']} | {'yes' if case['dismiss'] else 'no'} | "
                     f"{_first(case['runs'])} | {share:.1%} | {after} |")
    unique_claim = next(case["runs"][0]["answer"] for case in results["cases"]
                        if not case["dismiss"] and case["confuser"].startswith("one camera, 60"))
    lines += [
        "",
        f"The phone is marked `unique_in_home`, so the claim is about *your* phone: \"{unique_claim}\" "
        f"Without the mark it is \"{results['not_unique_answer']}\"",
        "",
        "What dismissing costs, with the frame dismissed and then the real phone put down:",
        "",
        "| real phone put down | found after | answer at the end |",
        "|---|---|---|",
    ]
    for where, outcome in results["price_of_dismissing"].items():
        found = "never" if outcome["found_after_s"] is None else f"{outcome['found_after_s']:.0f} s"
        lines.append(f"| {where} | {found} | {outcome['answer']} |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_markdown(run()))
