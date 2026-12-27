"""Compare aim and horizontal field of view for four fixed upper corners."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from perception.detection.mock import DetectorProfile, TYPICAL_OBJECT_SIZES_M, apparent_size_px
from perception.geometry.triangulation import DEFAULT_MIN_RAY_ANGLE_DEG
from perception.simulation import default_room


def pair_probability(probabilities, valid):
    """Exact pair probability with independent and shared detection difficulty."""
    independent = np.zeros(len(probabilities))
    shared = np.zeros_like(independent)
    pairs = list(combinations(range(4), 2))
    for a, b in pairs:
        joint = np.minimum(probabilities[:, a], probabilities[:, b])
        shared = np.maximum(shared, joint * valid[a, b])
    for mask in range(16):
        seen = np.array([bool(mask & (1 << i)) for i in range(4)])
        usable = np.zeros(len(probabilities), dtype=bool)
        for a, b in pairs:
            if seen[a] and seen[b]:
                usable |= valid[a, b]
        independent += usable * np.where(seen, probabilities, 1 - probabilities).prod(axis=1)
    return (independent + shared) / 2


def evaluate(room, points, groups):
    cameras = list(room.cameras.values())
    profile = DetectorProfile.measured_per_item()
    directions, visible, sizes = [], [], []
    for camera in cameras:
        pixels, inside = camera.project(points)
        frame = np.array([camera.intrinsics.width, camera.intrinsics.height])
        # Keep enough space for a box around the center of the object.
        visible.append(inside & ((pixels >= .05 * frame) & (pixels <= .95 * frame)).all(axis=1))
        rays = points - camera.position_world
        directions.append(rays / np.linalg.norm(rays, axis=1, keepdims=True))
        sizes.append([apparent_size_px(camera, point, 1.) for point in points])
    visible = np.array(visible).T
    sizes = np.array(sizes).T
    valid = {}
    for a, b in combinations(range(4), 2):
        cosine = (directions[a] * directions[b]).sum(axis=1)
        valid[a, b] = visible[:, a] & visible[:, b] & (cosine <= np.cos(np.radians(DEFAULT_MIN_RAY_ANGLE_DEG)))
    coverage = np.any(list(valid.values()), axis=0)
    results = {}
    for label in ("phone", "remote"):
        pixels = sizes * TYPICAL_OBJECT_SIZES_M[label]
        chances = np.array([profile.recall_at(px, label) for px in pixels.ravel()]).reshape(pixels.shape)
        results[label] = pair_probability(chances * visible, valid)
    return {group: dict(coverage=float(coverage[rows].mean()),
                        **{label: float(values[rows].mean()) for label, values in results.items()})
            for group, rows in groups.items()}


def run():
    room = default_room()
    samples = room.sample_points_on_surfaces(300, rng=np.random.default_rng(14))
    names = np.array([name for name, _ in samples])
    points = np.array([point for _, point in samples])
    groups = {name: names == name for name in sorted(set(names))}
    groups["furniture"] = names != "floor"
    groups["all"] = np.ones(len(points), dtype=bool)
    report = {}
    for fov in (70, 75, 80, 85, 90, 100):
        for aim in (0., .4, .75, 1.):
            target = [room.width_m / 2, room.depth_m / 2, aim]
            layout = default_room(hfov_deg=fov, aim_at=target)
            result = evaluate(layout, points, groups)
            report[f"{fov}deg_{aim:.2f}m"] = result
            print(fov, aim, *(round(100 * result[group][key], 1)
                              for group in ("floor", "furniture") for key in ("coverage", "phone", "remote")))
    # Repeat the floor-center configurations with less clearance to the ceiling.
    for fov in (85, 90, 100):
        layout = default_room(hfov_deg=fov, camera_height_m=room.height_m - .05)
        report[f"{fov}deg_0.00m_high_mount"] = evaluate(layout, points, groups)
    return report


if __name__ == "__main__":
    Path("results/corner_camera_aim.json").write_text(json.dumps(run(), indent=2))
