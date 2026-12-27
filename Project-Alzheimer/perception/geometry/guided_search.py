"""Bound a cross-camera search using a calibrated ray and a chosen surface.

Use with independently timed observations. The surface limits the search;
the detector still has to return an actual box in the second view.
"""
import numpy as np

from .errors import GeometryError
from .triangulation import triangulate_observations


def guided_window(source, pixel, target, surface, *, object_height_m=.12,
                  padding_px=32, max_side_px=256):
    """Return native target-camera bounds for the projected height interval."""
    if source.name == target.name:
        raise ValueError("The target must be a different camera")
    if not np.isfinite(object_height_m) or object_height_m <= 0:
        raise ValueError("Expected a positive finite object height")
    if not isinstance(padding_px, int) or padding_px < 0 or max_side_px <= 0:
        raise ValueError("Expected valid crop bounds")
    ray = source.pixel_to_ray(pixel)
    if abs(ray.direction[2]) < 1e-8:
        return None
    heights = surface.height_m + np.linspace(0., object_height_m, 9)
    distances = (heights - ray.origin[2]) / ray.direction[2]
    points = [ray.point_at(t) for t in distances if t > 0]
    eligible = [point for point in points if surface.contains_xy(point)]
    if not eligible:
        return None
    pixels, visible = target.project(eligible)
    if not visible.any():
        return None
    pixels = pixels[visible]
    start = np.maximum(np.floor(pixels.min(axis=0)).astype(int) - padding_px, 0)
    end = np.minimum(np.ceil(pixels.max(axis=0)).astype(int) + padding_px + 1,
                     [target.intrinsics.width, target.intrinsics.height])
    if np.any(end <= start) or np.any(end - start > max_side_px):
        return None
    return tuple(map(int, (*start, *end)))


def confirm_guided_pair(source, seed, target, candidate, surface, *,
                        max_skew_s, max_reprojection_px, object_height_m=.12):
    """Return a triangulation only if the captured pair agrees geometrically.

    A caller must also check for other compatible candidates and report any
    ambiguity. Detection confidence and identity are separate from geometry.
    """
    if not np.isfinite([max_skew_s, max_reprojection_px, object_height_m]).all() or min(
        max_skew_s, max_reprojection_px, object_height_m
    ) <= 0:
        raise ValueError("Expected positive finite confirmation limits")
    if (source.name == target.name or seed.camera_name != source.name or candidate.camera_name != target.name
            or seed.label != candidate.label or not np.isfinite([seed.timestamp, candidate.timestamp]).all()
            or abs(seed.timestamp - candidate.timestamp) > max_skew_s):
        return None
    try:
        estimate = triangulate_observations(
            [(source, seed.centroid_px), (target, candidate.centroid_px)]
        )
    except GeometryError:
        return None
    point = estimate.point_world
    error = estimate.reprojection_rms_px
    if (error is None or not np.isfinite(error) or error > max_reprojection_px
            or not surface.contains_xy(point)
            or not surface.height_m <= point[2] <= surface.height_m + object_height_m):
        return None
    return estimate


def confirm_guided_views(source, seed, view_candidates, surface, *,
                         max_skew_s, max_reprojection_px, object_height_m=.12):
    """Verify a seed with at least two other distinct, unambiguous camera views.

    Candidate boxes have already passed each camera's detection policy.
    Geometry alone cannot distinguish a real item from a physical lookalike.
    """
    matches = [(source, seed)]
    seen_cameras = {source.name}
    for camera, candidates in view_candidates:
        if camera.name in seen_cameras:
            raise ValueError("Each camera can contribute only one set of candidates")
        seen_cameras.add(camera.name)
        compatible = [
            candidate for candidate in candidates
            if confirm_guided_pair(source, seed, camera, candidate, surface,
                                   max_skew_s=max_skew_s, max_reprojection_px=max_reprojection_px,
                                   object_height_m=object_height_m) is not None
        ]
        if len(compatible) > 1:
            return None
        if compatible:
            matches.append((camera, compatible[0]))

    if len(matches) < 3:
        return None
    times = [box.timestamp for _, box in matches]
    if max(times) - min(times) > max_skew_s:
        return None
    try:
        fix = triangulate_observations([(camera, box.centroid_px) for camera, box in matches])
    except GeometryError:
        return None
    point = fix.point_world
    if (not surface.contains_xy(point)
            or not surface.height_m <= point[2] <= surface.height_m + object_height_m):
        return None
    for camera, box in matches:
        pixel, visible = camera.project_one(point)
        if not visible or np.linalg.norm(pixel - box.centroid_px) > max_reprojection_px:
            return None
    return fix
