"""Rendered camera images of a room with printed markers in it.

Every geometry test before this module worked on *projected points*: exact
pixel coordinates computed by the same camera model under test. That verifies
the arithmetic but skips the part of calibration that touches reality -- a
detector reading marker corners off pixels, with blur, noise and sub-pixel
error, in whatever order that detector chooses.

This renders actual images. Each marker is a printed sheet lying on a surface,
drawn into each camera's view by the homography its plane induces, which is
exact for a pinhole camera. OpenCV's ArUco detector then reads the corners back
from the pixels, and the calibration and triangulation code have to cope with
what it returns.

Why the placement is written out again here
-------------------------------------------
:func:`perception.geometry.calibration.marker_corner_points` states which world
point each detected corner corresponds to. If this renderer used that function
to decide where to draw the marker, a wrong convention would agree with itself
and every test would pass. So the physical placement is derived independently,
from what a sheet of paper lying face up actually looks like: seen from above,
in a right-handed frame whose Z axis points up out of the floor, X runs to the
right and Y runs up the page, so the printed top edge lies along +Y and the
printed top-left corner is at (-x, +y).

Lens distortion
---------------
A plane's image under a *pinhole* camera is exactly a homography. A real lens
bends it, so a distorted camera is rendered in two steps: the scene is drawn
for the ideal pinhole camera on a canvas large enough to hold everything the
lens can see, and then every pixel of the distorted image looks up where its
ray lands on that canvas. The lookup comes from OpenCV's iterative
undistortion, which inverts the lens model to 1e-10 px here -- the one-shot
version is off by 0.03 px at the corners, which is not nothing when the point
of the rendering is to test a calibration that claims sub-pixel accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..geometry.camera import Camera, CameraIntrinsics
from ..geometry.frames import Pose

QUIET_ZONE = 0.25
"""White margin around the black square, as a fraction of its side on each edge.

ArUco needs a light border to find the square's outline; a real printout has one.
"""


def sheet_corners_world(centre_xy, square_size_m, *, height_m=0.0, yaw_deg=0.0) -> np.ndarray:
    """World corners of the printed *sheet*, printed TL, TR, BR, BL.

    Derived from the physical description in the module docstring, not from the
    calibration module. ``yaw_deg`` turns the sheet anticlockwise seen from
    above -- the right-hand rule about +Z.
    """
    half = square_size_m * (1.0 + 2.0 * QUIET_ZONE) / 2.0
    printed_tl_tr_br_bl = np.array([[-half, half], [half, half], [half, -half], [-half, -half]])
    theta = np.radians(yaw_deg)
    turn = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    corners = np.zeros((4, 3))
    corners[:, :2] = printed_tl_tr_br_bl @ turn.T + np.asarray(centre_xy, dtype=float)
    corners[:, 2] = height_m
    return corners


def marker_sheet_image(dictionary, marker_id: int, pixels: int = 240) -> np.ndarray:
    """The printed sheet: the ArUco square with its white quiet zone, as BGR."""
    import cv2

    square = cv2.aruco.generateImageMarker(dictionary, marker_id, pixels)
    margin = int(round(pixels * QUIET_ZONE))
    sheet = cv2.copyMakeBorder(square, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR)


@dataclass(frozen=True)
class PlacedMarker:
    marker_id: int
    centre_xy: tuple[float, float]
    height_m: float = 0.0
    yaw_deg: float = 0.0

    def placement(self) -> dict:
        """The entry an operator would write into the MarkerLayout for this sheet."""
        return {"centre_xy": self.centre_xy, "height_m": self.height_m, "yaw_deg": self.yaw_deg}


def render_view(
    camera: Camera,
    markers,
    square_size_m: float,
    *,
    dictionary=None,
    noise_sigma: float = 3.0,
    blur_sigma: float = 0.6,
    seed: int = 0,
) -> np.ndarray:
    """What ``camera`` would see: a textured floor with the markers drawn in."""
    import cv2

    dictionary = dictionary or cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    planes = [
        (marker_sheet_image(dictionary, marker.marker_id),
         sheet_corners_world(marker.centre_xy, square_size_m, height_m=marker.height_m,
                             yaw_deg=marker.yaw_deg))
        for marker in markers
    ]
    return render_planes(camera, planes, noise_sigma=noise_sigma, blur_sigma=blur_sigma, seed=seed)


def render_planes(
    camera: Camera,
    planes,
    *,
    noise_sigma: float = 3.0,
    blur_sigma: float = 0.6,
    seed: int = 0,
    noise_seed: int | None = None,
    gain: float = 1.0,
) -> np.ndarray:
    """Flat printed things in view of ``camera``, over a textured background.

    ``planes`` is a sequence of ``(texture, corners_world)``: a BGR image and
    the (4, 3) world positions of its top-left, top-right, bottom-right and
    bottom-left corners. A plane any of whose corners is behind the camera is
    left out. Lens distortion is rendered exactly; see the module docstring.

    ``seed`` fixes the background. ``noise_seed``, when given, draws the
    sensor noise separately, so successive frames of one unchanged scene share
    their background and differ only in noise -- as a fixed camera's do.
    ``gain`` scales the light, for exposure flicker or a lamp switched on.
    """
    import cv2

    intrinsics = camera.intrinsics
    width, height = intrinsics.width, intrinsics.height
    rng = np.random.default_rng(seed)
    noise_rng = rng if noise_seed is None else np.random.default_rng(noise_seed)

    if intrinsics.has_distortion:
        lookup_x, lookup_y, left, top, canvas_w, canvas_h = _undistortion_lookup(intrinsics)
        ideal = CameraIntrinsics(fx=intrinsics.fx, fy=intrinsics.fy, cx=intrinsics.cx + left,
                                 cy=intrinsics.cy + top, width=canvas_w, height=canvas_h)
        pinhole = Camera(camera.name, ideal, camera.pose)
    else:
        pinhole, canvas_w, canvas_h = camera, width, height

    # Low-frequency texture, so detection is not handed a flat grey field.
    coarse = rng.normal(115, 20, (max(2, canvas_h // 24), max(2, canvas_w // 24)))
    background = cv2.resize(np.clip(coarse, 0, 255).astype(np.uint8), (canvas_w, canvas_h),
                            interpolation=cv2.INTER_CUBIC)
    image = cv2.cvtColor(background, cv2.COLOR_GRAY2BGR).astype(np.float32)

    for texture, corners in planes:
        in_front = pinhole.pose.world_to_camera(np.asarray(corners, dtype=float).reshape(4, 3))[:, 2] > 1e-9
        if not np.all(in_front):
            continue
        rows, cols = texture.shape[:2]
        # The texture's outer corners, not its corner pixels' centres: OpenCV puts
        # pixel centres on integers, so the image's edge is half a pixel further out.
        # Mapping the centres instead shifts the whole plane by half a texel, which
        # is enough to pull a lens calibration's focal length several percent off.
        source = np.float32([[-0.5, -0.5], [cols - 0.5, -0.5], [cols - 0.5, rows - 0.5], [-0.5, rows - 0.5]])
        pixels = np.float32(_pinhole_pixels(pinhole, corners))
        homography = cv2.getPerspectiveTransform(source, pixels)
        warped = cv2.warpPerspective(texture, homography, (canvas_w, canvas_h), flags=cv2.INTER_AREA)
        coverage = cv2.warpPerspective(
            np.ones((rows, cols), np.float32), homography, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR
        )[..., None]
        image = image * (1.0 - coverage) + warped.astype(np.float32) * coverage

    if intrinsics.has_distortion:
        image = cv2.remap(image, lookup_x, lookup_y, interpolation=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    if blur_sigma > 0:
        image = cv2.GaussianBlur(image, (0, 0), blur_sigma)
    image = image * float(gain)
    if noise_sigma > 0:
        image = image + noise_rng.normal(0.0, noise_sigma, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def item_planes(objects, *, seed: int = 0):
    """Scene objects as flat patches lying where they rest, for :func:`render_planes`.

    Each is a square of the object's size, dark and mottled -- a stand-in with
    roughly the contrast of glasses or a phone on a table, not a likeness of
    either. Enough for what pixels are used for here: telling that the spot an
    object lay on has changed.
    """
    planes = []
    for index, obj in enumerate(objects):
        rng = np.random.default_rng(seed + 7919 * index)
        texture = np.clip(rng.normal(45, 18, (24, 24, 3)), 0, 255).astype(np.uint8)
        centre = np.asarray(obj.position_world, dtype=float)
        planes.append((texture, sheet_corners_world(centre[:2], obj.size_m, height_m=centre[2])))
    return planes


def _pinhole_pixels(camera: Camera, corners) -> np.ndarray:
    """Pinhole projection without the in-image test: a plane may run off the edge."""
    in_camera = camera.pose.world_to_camera(np.asarray(corners, dtype=float).reshape(-1, 3))
    normalised = in_camera[:, :2] / in_camera[:, 2:3]
    intrinsics = camera.intrinsics
    return np.column_stack([intrinsics.fx * normalised[:, 0] + intrinsics.cx,
                            intrinsics.fy * normalised[:, 1] + intrinsics.cy])


@lru_cache(maxsize=16)
def _undistortion_lookup_cached(key):
    import cv2

    fx, fy, cx, cy, width, height, distortion = key
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    pixels = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)
    ideal = cv2.undistortPointsIter(pixels, K, np.array(distortion), None, K, criteria).reshape(-1, 2)
    left = int(np.ceil(max(0.0, -ideal[:, 0].min()))) + 2
    top = int(np.ceil(max(0.0, -ideal[:, 1].min()))) + 2
    canvas_w = int(np.ceil(ideal[:, 0].max())) + left + 3
    canvas_h = int(np.ceil(ideal[:, 1].max())) + top + 3
    lookup_x = (ideal[:, 0] + left).reshape(height, width).astype(np.float32)
    lookup_y = (ideal[:, 1] + top).reshape(height, width).astype(np.float32)
    return lookup_x, lookup_y, left, top, canvas_w, canvas_h


def _undistortion_lookup(intrinsics: CameraIntrinsics):
    """For each pixel of the distorted image, where it falls on the pinhole canvas."""
    key = (float(intrinsics.fx), float(intrinsics.fy), float(intrinsics.cx), float(intrinsics.cy),
           int(intrinsics.width), int(intrinsics.height),
           tuple(float(v) for v in np.asarray(intrinsics.distortion, dtype=float).reshape(-1)))
    return _undistortion_lookup_cached(key)


# Marker detection moved to the geometry package, where the live drift check
# needs it; re-exported so existing imports keep working.
from ..geometry.markers import DuplicateMarkerError, detect_markers  # noqa: E402,F401


def projected_centre(corners) -> np.ndarray:
    """Where a square's centre falls in the image: the crossing of its diagonals.

    Not the mean of the four corners. Perspective does not preserve midpoints,
    so the corner average is biased towards the nearer edge; the diagonals'
    intersection is the true image of the centre.
    """
    p0, p1, p2, p3 = (np.append(np.asarray(c, dtype=float), 1.0) for c in corners)
    crossing = np.cross(np.cross(p0, p2), np.cross(p1, p3))
    return crossing[:2] / crossing[2]
