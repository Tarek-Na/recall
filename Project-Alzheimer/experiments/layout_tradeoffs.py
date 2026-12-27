"""Check a key-focused layout against other belongings and calibration drift."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.key_camera_layouts import layouts
from experiments.key_tag_geometry import ID, render
from perception.detection.mock import DetectorProfile, TYPICAL_OBJECT_SIZES_M, apparent_size_px
from perception.geometry.camera import Camera
from perception.geometry.frames import Pose
from perception.geometry.markers import detect_markers
from perception.geometry.triangulation import DEFAULT_MIN_RAY_ANGLE_DEG, max_pairwise_angle_deg, triangulate_observations
from perception.simulation import default_room


def layout_recall(room):
    points = room.sample_points_on_surfaces(50, rng=np.random.default_rng(43))
    profile = DetectorProfile.measured_per_item()
    rng = np.random.default_rng(42)
    draws = rng.random((len(points), 200, 4))
    draws = np.where(rng.random((len(points), 200, 1)) < .5, rng.random((len(points), 200, 1)), draws)
    results = {}
    for name, cameras in layouts(room).items():
        results[name] = {}
        for label in ("keys", "glasses", "phone", "remote"):
            detections = []
            for index, (_, support) in enumerate(points):
                point = support + [0., 0., .04]
                rays, seen = {}, {}
                for i, camera in enumerate(cameras):
                    pixel, visible = camera.project_one(point)
                    if visible:
                        rays[i] = camera.pixel_to_ray(pixel)
                        size = apparent_size_px(camera, point, TYPICAL_OBJECT_SIZES_M[label])
                        seen[i] = draws[index, :, i] < profile.recall_at(size, label)
                pair = np.zeros(200, dtype=bool)
                for i, j in combinations(seen, 2):
                    if max_pairwise_angle_deg([rays[i], rays[j]]) >= DEFAULT_MIN_RAY_ANGLE_DEG:
                        pair |= seen[i] & seen[j]
                detections.append(pair.mean())
            results[name][label] = round(float(np.mean(detections)), 4)
    return results


def calibration_drift(room):
    cameras = layouts(room)["two_wide_two_detail"][-2:]
    rng = np.random.default_rng(17)
    records = []
    for name, point in room.sample_points_on_surfaces(50, rng=np.random.default_rng(43)):
        if name != "dining_table":
            continue
        centre = point + [0., 0., .015]
        angle = rng.uniform(0, 360)
        views = []
        for camera in cameras:
            image = render(camera, centre, .04, angle, rng, 1.2, .5)
            marker = detect_markers(image).get(ID) if image is not None else None
            if marker is not None:
                views.append(marker.mean(axis=0))
        if len(views) == 2:
            records.append((centre, views))
    results = {}
    original = cameras[0]
    for degrees in (0., .25, .5, 1.):
        theta = np.deg2rad(degrees)
        c, s = np.cos(theta), np.sin(theta)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        pose = original.pose
        shifted = Camera(original.name, original.intrinsics,
                         Pose(pose.R_cam_from_world @ rotation,
                              -pose.R_cam_from_world @ rotation @ original.position_world))
        errors, residuals = [], []
        for centre, pixels in records:
            fix = triangulate_observations(zip((shifted, cameras[1]), pixels))
            errors.append(1000 * np.linalg.norm(fix.point_world - centre))
            residuals.append(fix.reprojection_rms_px)
        results[degrees] = dict(pairs=len(records), median_error_mm=round(float(np.median(errors)), 2),
                                p95_error_mm=round(float(np.percentile(errors, 95)), 2),
                                rms_above_4px=int(np.sum(np.asarray(residuals)>4.)))
    return results


if __name__ == "__main__":
    import cv2
    cv2.setNumThreads(2)
    room = default_room()
    report = dict(pair_probability=layout_recall(room), yaw_drift=calibration_drift(room))
    print(json.dumps(report, indent=2))
    Path("results/layout_tradeoffs.json").write_text(json.dumps(report, indent=2))
