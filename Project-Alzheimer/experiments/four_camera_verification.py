"""Test two- and three-view geometry with injected per-view label errors."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from perception.detection.base import Detection
from perception.geometry.guided_search import confirm_guided_pair, confirm_guided_views
from perception.simulation import default_room


def simulate(seed=62, sweeps=300):
    rng = np.random.default_rng(seed)
    room = default_room(n_cameras=4)
    surface = room.surface_model["dining_table"]
    point = room.point_on(surface.name, .47, .52, clearance_m=.05)
    decoy = room.point_on(surface.name, .25, .73, clearance_m=.04)
    source, *others = room.cameras.values()
    assert all(cam.sees(point) and cam.sees(decoy) for cam in (source, *others))
    limits = dict(max_skew_s=.12, max_reprojection_px=4.)

    def observed(camera, position, timestamp):
        pixel = camera.project_one(position)[0] + rng.normal(0., .65, size=2)
        return Detection(camera.name, "keys", .7, [*(pixel-4), *(pixel+4)], timestamp)

    counts = {}
    for mode in ("true_item", "unrelated_false_boxes", "same_lookalike", "delayed_views"):
        result = Counter()
        for _ in range(sweeps):
            anchor = observed(source, decoy if mode == "same_lookalike" else point, 10.)
            views = []
            for camera in others:
                position = point
                timestamp = 10. + rng.uniform(-.025, .025)
                if mode == "unrelated_false_boxes":
                    position = room.point_on(surface.name, *rng.uniform(.1,.9,2), clearance_m=.05)
                elif mode == "same_lookalike":
                    position = decoy
                elif mode == "delayed_views":
                    timestamp += .2
                candidates = [observed(camera, position, timestamp)] if rng.random() < .8 else []
                views.append((camera,candidates))
            accepted_pair = any(confirm_guided_pair(source, anchor, camera, detection, surface, **limits)
                                is not None for camera,candidates in views for detection in candidates)
            accepted_triple = confirm_guided_views(source, anchor, views, surface, **limits) is not None
            result["two_view_accepted"] += accepted_pair
            result["three_view_accepted"] += accepted_triple
        counts[mode] = dict(result)
    return dict(sweeps_per_scenario=sweeps, seed=seed, cases=counts)


if __name__ == "__main__":
    report = simulate()
    print(json.dumps(report, indent=2))
    Path("results/four_camera_verification.json").write_text(json.dumps(report, indent=2))
