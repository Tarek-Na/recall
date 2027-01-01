"""Score simulated guidance against known placements without exposing truth to the rover."""
import argparse
from collections import Counter
from dataclasses import replace
from functools import partial
import json
import math
from pathlib import Path

import cv2
import numpy as np

from recall_demo import DEFAULT_ROOM_FILE, simulated_home
from perception.config import RoomConfig
from perception.detection.item_tags import ItemTagDetector
from perception.detection.mock import DetectorProfile, MockDetector, SceneObject, TYPICAL_OBJECT_SIZES_M
from perception.geometry.camera import CameraIntrinsics
from perception.simulation import PHONE_MARKER_ID, default_room, render_marker_view


class TaggedPhoneScene(MockDetector):
    """Render one marked phone and pass only pixels to the real marker reader."""

    def __init__(self, *, side_m, blur, **kwargs):
        super().__init__(**kwargs)
        self.side_m = side_m
        self.blur = blur
        self.angle = self.rng.uniform(0, 360)
        self.reader = ItemTagDetector(MockDetector(self.cameras),
                                      {PHONE_MARKER_ID: ("phone", np.ones(1))}, "DICT_4X4_50")

    def detect(self, frame, camera_name, timestamp):
        # The second phone is unmarked. It contributes no marker pixels.
        target = next(obj for obj in self.objects if obj.item_id == "target")
        centre = target.position_world + [0, 0, .015]
        image = render_marker_view(self.cameras[camera_name], centre, self.side_m, self.angle,
                                   self.rng, self.blur, 1.)
        return [] if image is None else self.reader.detect(image, camera_name, timestamp)


def tag_options(tag_mm, scale, blur):
    config = RoomConfig.load(DEFAULT_ROOM_FILE)
    for name, camera in config.cameras.items():
        lens = camera.intrinsics
        scaled = CameraIntrinsics.from_fov(lens.width * scale, lens.height * scale,
                                           lens.horizontal_fov_deg, distortion=lens.distortion)
        config.cameras[name] = replace(camera, intrinsics=scaled)
    return dict(config=config, references={"phone_mobile": np.ones(1)},
                detector_factory=partial(TaggedPhoneScene, side_m=tag_mm / 1000, blur=blur))


def outcome(trip, true_point):
    if trip is None:
        return "no_destination"
    if trip.status != "arrived":
        assert trip.phrase is None
        return trip.status
    _, x, y = trip.trajectory[-1]
    bearing = math.atan2(true_point[1] - y, true_point[0] - x)
    error = abs(math.degrees(math.remainder(bearing - trip.yaw_rad, 2 * math.pi)))
    correct = math.dist((x, y), true_point[:2]) <= 1. and error <= 30
    return "correct" if correct else "wrong"


def trial(label, surface, case, seed, *, perfect, correlated=False, tag=None):
    room = default_room()
    point = room.point_on(surface)
    size = TYPICAL_OBJECT_SIZES_M[label]
    embedding = np.eye(32)[0] if label == "phone" else None
    objects = [SceneObject("target", label, point, size, embedding)]
    references = {"phone_mobile": embedding} if label == "phone" else {}
    other = room.point_on("kitchen_counter" if surface != "kitchen_counter" else "coffee_table")
    if case == "two_phones":
        objects.append(SceneObject("lookalike", label, other, size, embedding))
    # Approximate persistence measured under repeated image perturbations.
    persistence = {"phone": 51., "remote": 64.}[label] if correlated else 0.
    profile = DetectorProfile.measured_per_item(miss_correlation_s=persistence)
    injected = False
    options = tag or dict(references=references, profile=profile)
    with simulated_home(objects=objects, seed=seed, perfect=perfect, **options) as home:
        def change(elapsed):
            nonlocal point, injected
            if not injected and elapsed >= 2. and case in ("moved", "one_blocked", "outage"):
                injected = True
                if case == "moved":
                    point = other
                    home.pipeline.detector.move("target", point)
                elif case == "one_blocked":
                    home.frames[list(home.frames)[seed % 4]] = None
                elif case == "outage":
                    home.frames = dict.fromkeys(home.frames)
            return True

        reply, trip = home.ask("Find my " + label, keep_going=change)
        result = outcome(trip, point)
        if result == "correct" and ((case == "two_phones" and not tag) or
                math.dist(reply.area.centre_xy, point[:2]) > reply.area.radius_m):
            result = "wrong"
        return result, injected


def write_json(path, arguments, counts_by_case):
    results = [
        {"mode": mode, "label": label, "case": case, "counts": counts}
        for (mode, label, case), counts in counts_by_case.items()
    ]
    document = {"arguments": arguments, "results": results}
    Path(path).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def run(*, correlated=False, seed_start=0, tag_mm=None, scale=1, blur=.55, json_path=None):
    counts_by_case = {}
    surfaces = ("coffee_table", "dining_table", "sideboard", "kitchen_counter")
    tag = tag_options(tag_mm, scale, blur) if tag_mm else None
    if tag:
        cv2.setNumThreads(2)
        print(f"Marked phone, {tag_mm} mm, {scale}x linear resolution, blur {blur} px", flush=True)
    for perfect, seeds in ((True, range(4)), (False, range(seed_start, seed_start + 5))):
        if perfect and (correlated or tag):
            continue
        for label in (("phone",) if tag else ("phone", "remote")):
            cases = ["stationary", "one_blocked", "moved", "outage"]
            if label == "phone":
                cases.append("two_phones")
            for case in cases:
                # Repeating an ideal scene only adds information for a different blocked camera.
                trials = seeds if not perfect or case == "one_blocked" else [0]
                results = [trial(label, surface, case, seed, perfect=perfect, correlated=correlated, tag=tag)
                           for surface in surfaces for seed in trials]
                counts = Counter(result for result, _ in results)
                if case in ("moved", "one_blocked", "outage"):
                    counts["injected"] = sum(injected for _, injected in results)
                mode = "tag" if tag else "perfect" if perfect else "correlated" if correlated else "noisy"
                print(mode, label, case, dict(counts), flush=True)
                counts_by_case[mode, label, case] = dict(counts)
    if json_path is not None:
        arguments = dict(correlated=correlated, seed_start=seed_start, tag_mm=tag_mm,
                         scale=scale, blur=blur)
        write_json(json_path, arguments, counts_by_case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--correlated", action="store_true", help="Model persistent misses per camera")
    modes.add_argument("--tag-mm", type=int, choices=range(20, 61), metavar="20-60",
                       help="Use a rendered phone marker with this black square width in mm")
    parser.add_argument("--scale", type=int, choices=[1, 2], default=1, help="Tag camera scale")
    parser.add_argument("--blur", type=float, default=.55, help="Tag image Gaussian blur in pixels")
    parser.add_argument("--seed-start", type=int, default=0, help="First of five noisy seeds")
    parser.add_argument("--json", dest="json_path", type=Path, help="Write run arguments and counts to PATH")
    run(**vars(parser.parse_args()))

