"""Experimental metric estimates from a known-size square marker."""
import cv2
import numpy as np

from .calibration import marker_corner_points


def estimate_tag_centre(camera, corners, side_m, *, max_error_px=.75, max_disagreement_m=.05):
    """Return world XYZ or None if the two plausible planar poses disagree.

    The input corners are in printed ArUco order. The physical size refers to
    the black square. The result is the centre of the tag in the world frame.
    """
    pixels = np.asarray(corners, dtype=np.float64)
    if pixels.shape != (4, 2) or not np.isfinite(pixels).all():
        raise ValueError("Expected four finite pixel coordinates in marker order")
    if not np.isfinite([side_m, max_error_px, max_disagreement_m]).all() or min(
            side_m, max_error_px, max_disagreement_m) <= 0:
        raise ValueError("Expected a positive finite size and error budgets")
    if not cv2.isContourConvex(pixels.astype(np.float32)) or cv2.contourArea(
            pixels.astype(np.float32), oriented=True) <= 0:
        return None
    square = marker_corner_points((0., 0.), side_m)
    intrinsics = camera.intrinsics
    count, rotations, translations, _ = cv2.solvePnPGeneric(
        square, pixels, intrinsics.K, intrinsics.distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    solutions = []
    for rotation, translation in zip(rotations, translations):
        if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            continue
        matrix = cv2.Rodrigues(rotation)[0]
        if np.any((square @ matrix.T + translation.ravel())[:, 2] <= 0):
            continue
        projection, _ = cv2.projectPoints(square, rotation, translation, intrinsics.K, intrinsics.distortion)
        rms = np.sqrt(np.mean(np.sum((projection.reshape(4, 2) - pixels) ** 2, axis=1)))
        if rms <= max_error_px:
            solutions.append((rms, camera.pose.camera_to_world(translation.reshape(1, 3))[0]))
    if not count or not solutions:
        return None
    best = min(solutions, key=lambda solution: solution[0])[1]
    if any(np.linalg.norm(point - best) > max_disagreement_m for _, point in solutions):
        return None
    return best
