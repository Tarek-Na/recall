"""Render a synthetic view of an optical item marker."""
import cv2
import numpy as np

from perception.geometry.calibration import marker_corner_points


PHONE_MARKER_ID = 49
# Short white quiet zone around the black square.
PATTERN = np.pad(cv2.aruco.generateImageMarker(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), PHONE_MARKER_ID, 180), 30,
    constant_values=255)
BLACK_CORNERS = np.float32([[30,30],[209,30],[209,209],[30,209]])


def render_marker_view(camera, centre, side, angle, rng, blur_px, light):
    coords = marker_corner_points(centre[:2], side, height_m=centre[2], yaw_deg=angle)
    pixels, visible = camera.project(coords)
    if not visible.all():
        return None
    intrinsics = camera.intrinsics
    # Render only the marker and its margin at 3x; area downsampling gives
    # fractional pixel coverage before adding camera blur and noise.
    lo = np.maximum(np.floor(pixels.min(axis=0)-45).astype(int), 0)
    hi = np.minimum(np.ceil(pixels.max(axis=0)+45).astype(int),
                    [intrinsics.width,intrinsics.height])
    size = tuple(hi-lo)
    transform = cv2.getPerspectiveTransform(BLACK_CORNERS, np.float32((pixels-lo)*3))
    oversampled = cv2.warpPerspective(PATTERN, transform, (size[0]*3,size[1]*3),
                                     borderValue=145)
    patch = cv2.resize(oversampled,size,interpolation=cv2.INTER_AREA)
    patch = cv2.GaussianBlur(patch,(0,0),blur_px)
    patch = np.clip(light*patch + rng.normal(0,2.5,patch.shape),0,255).astype(np.uint8)
    frame = np.full((intrinsics.height,intrinsics.width),round(145*light),np.uint8)
    frame[lo[1]:hi[1],lo[0]:hi[0]] = patch
    return frame
