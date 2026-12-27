"""Single-camera tag depth versus triangulation on identical synthetic frames."""
import json
from pathlib import Path

import cv2
import numpy as np

from experiments.key_camera_layouts import layouts
from experiments.key_tag_geometry import ID, render
from perception.geometry.errors import GeometryError
from perception.geometry.markers import detect_markers
from perception.geometry.tag_position import estimate_tag_centre
from perception.geometry.triangulation import triangulate_observations
from perception.simulation import default_room


def stats(errors):
    return dict(positions=len(errors), median_mm=round(float(np.median(errors)), 2) if errors else None,
                p95_mm=round(float(np.percentile(errors, 95)), 2) if errors else None)


def run():
    cv2.setNumThreads(2)
    room = default_room()
    cameras = layouts(room)["two_wide_two_detail"][-2:]
    points = [point + [0., 0., .015] for name, point in
              room.sample_points_on_surfaces(100, rng=np.random.default_rng(81))
              if name == "dining_table"]
    report = {}
    for condition, blur, light in (("clear", .55, 1.), ("dim_blurred", 1.2, .5)):
        for side in (.04, .06):
            rng = np.random.default_rng(19)
            mono, stereo, fallback = [], [], []
            seen = 0
            for point in points:
                yaw = rng.uniform(0., 360.)
                views, estimate = [], None
                for index, camera in enumerate(cameras):
                    frame = render(camera, point, side, yaw, rng, blur, light)
                    corners = detect_markers(frame).get(ID) if frame is not None else None
                    if corners is None:
                        continue
                    views.append((camera, corners.mean(axis=0)))
                    if index == 0:
                        seen += 1
                        estimate = estimate_tag_centre(camera, corners, side)
                        if estimate is not None:
                            mono.append(1000 * np.linalg.norm(point - estimate))
                if len(views) == 2:
                    try:
                        fix = triangulate_observations(views)
                    except GeometryError:
                        continue
                    stereo.append(1000 * np.linalg.norm(point - fix.point_world))
                elif estimate is not None:
                    fallback.append(1000 * np.linalg.norm(point - estimate))
            report[f"{condition}_{round(side*1000)}mm"] = dict(
                trials=len(points), first_camera_reads=seen, first_camera_pose=stats(mono),
                two_camera_pose=stats(stereo), first_camera_only=stats(fallback))
    return report


if __name__ == "__main__":
    data = run()
    print(json.dumps(data, indent=2))
    Path("results/key_tag_depth.json").write_text(json.dumps(data, indent=2))
