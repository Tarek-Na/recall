"""One-room sensitivity analysis using the prior OWLv2 per-size curves."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from perception.detection.mock import DetectorProfile, TYPICAL_OBJECT_SIZES_M, apparent_size_px
from perception.geometry.triangulation import DEFAULT_MIN_RAY_ANGLE_DEG, max_pairwise_angle_deg
from perception.simulation import default_room


def run(effective_pixel_scale=1.):
    room = default_room(n_cameras=4)
    cameras = list(room.cameras.values())
    rng = np.random.default_rng(14)
    sample = room.sample_points_on_surfaces(60, rng=rng)
    profile = DetectorProfile.measured_per_item()
    paired = list(combinations(range(len(cameras)), 2))
    report = {}
    for label in ("keys", "glasses", "remote", "phone"):
        view_probs, valid_pairs, surfaces = [], [], []
        for surface, point in sample:
            rays = {}
            chances = np.zeros(len(cameras))
            for i, camera in enumerate(cameras):
                pixel, visible = camera.project_one(point)
                if visible:
                    rays[i] = camera.pixel_to_ray(pixel)
                    size_px = apparent_size_px(camera, point, TYPICAL_OBJECT_SIZES_M[label])
                    chances[i] = profile.recall_at(size_px * effective_pixel_scale, label)
            view_probs.append(chances)
            valid_pairs.append([i in rays and j in rays and
                                max_pairwise_angle_deg((rays[i], rays[j])) >= DEFAULT_MIN_RAY_ANGLE_DEG
                                for i, j in paired])
            surfaces.append(surface)
        p, valid = np.array(view_probs), np.array(valid_pairs)
        shape = (len(sample), 300)
        independent = rng.random((*shape, len(cameras)))
        common = rng.random((*shape, 1))
        shared = rng.random((*shape, 1)) < .5
        best = p.argmax(axis=1)
        report[label] = {"best_view_mean": float(p.max(axis=1).mean())}
        for name, values in (
            ("independent", independent),
            ("shared_half", np.where(shared, common, independent)),
            ("shared_half_best_blocked", np.where(shared, common, independent)),
        ):
            found = values < p[:, None, :]
            if name.endswith("blocked"):
                found[np.arange(len(sample)), :, best] = False
            pair_found = np.stack([found[:, :, i] & found[:, :, j] & valid[:, None, k]
                                   for k, (i, j) in enumerate(paired)], axis=-1).any(axis=-1)
            any_view = found.any(axis=-1)
            report[label][name] = {
                "any_view": float(any_view.mean()),
                "two_usable_views": float(pair_found.mean()),
                "surfaces": {surface: {
                    "any_view": float(any_view[np.array(surfaces) == surface].mean()),
                    "two_usable_views": float(pair_found[np.array(surfaces) == surface].mean()),
                } for surface in sorted(set(surfaces))},
            }
    return report


if __name__ == "__main__":
    data = {"current_sampling": run(), "double_effective_pixels": run(2.)}
    Path("results/multiview_detection.json").write_text(json.dumps(data, indent=2))
    for scenario, measurements in data.items():
        for label, result in measurements.items():
            print(scenario, label, round(100 * result["best_view_mean"], 1),
                  [(key, round(100 * value["any_view"], 1), round(100 * value["two_usable_views"], 1))
                   for key, value in result.items() if isinstance(value, dict)])
