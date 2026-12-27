"""The pinhole camera: world points to pixels, and pixels back to rays.

A ``Camera`` is a fixed, calibrated sensor in the room. It owns its intrinsics
(what the lens does) and its pose (where it is bolted). Both come from the
calibration procedure in spec §8 and are persisted to configuration.

The two operations that matter:

``project``
    world point -> pixel. Used to generate synthetic data, to score a
    calibration by reprojection error, and to check a fused estimate against
    the observations that produced it.

``pixel_to_ray``
    pixel -> a ray in the world frame. This is the half that loses depth, and
    everything in :mod:`perception.geometry.surfaces` and
    :mod:`perception.geometry.triangulation` exists to recover it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .frames import Pose, as_points3, elevation_deg, normalise

# Model 5 radial/tangential terms (k1, k2, p1, p2, k3), OpenCV's default
# ordering. Enough for the wide-angle indoor cameras this system uses;
# fisheye lenses would need OpenCV's separate fisheye model instead.
DISTORTION_LENGTH = 5

# Undistortion has no closed form, so OpenCV iterates. The default of 5
# iterations leaves residuals of a few hundredths of a pixel at the frame
# edges, which is tens of millimetres on a 4 m sightline -- enough on its own
# to fail the spec's sub-millimetre noise-free round trip. Iterating to
# convergence costs nothing at these volumes and makes the round trip exact to
# numerical precision.
_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 50, 1.0e-12)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Lens and sensor parameters, in pixels.

    Spec §8 step 2: intrinsics are calibrated *first*, because pose estimation
    assumes an undistorted image. Skipping it corrupts everything downstream
    silently, so this type carries the distortion coefficients with the focal
    lengths rather than letting them be passed separately and forgotten.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    distortion: np.ndarray = field(default_factory=lambda: np.zeros(DISTORTION_LENGTH))

    def __post_init__(self) -> None:
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError(f"focal lengths must be positive, got fx={self.fx}, fy={self.fy}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"image size must be positive, got {self.width}x{self.height}")
        coefficients = np.asarray(self.distortion, dtype=float).reshape(-1)
        if coefficients.size == 0:
            coefficients = np.zeros(DISTORTION_LENGTH)
        if coefficients.size not in (4, 5, 8, 12, 14):
            raise ValueError(
                f"distortion must have 4, 5, 8, 12 or 14 coefficients, got {coefficients.size}"
            )
        coefficients.flags.writeable = False
        object.__setattr__(self, "distortion", coefficients)
        object.__setattr__(self, "width", int(self.width))
        object.__setattr__(self, "height", int(self.height))

    @property
    def K(self) -> np.ndarray:
        """The 3x3 camera matrix."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ]
        )

    @property
    def has_distortion(self) -> bool:
        return bool(np.any(self.distortion != 0.0))

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        horizontal_fov_deg: float,
        *,
        distortion=None,
    ) -> "CameraIntrinsics":
        """Build ideal intrinsics from a field of view.

        For synthetic rooms and for sizing a real camera before it arrives.
        Assumes square pixels and a centred principal point.
        """
        if not 0.0 < horizontal_fov_deg < 180.0:
            raise ValueError(f"horizontal_fov_deg must be in (0, 180), got {horizontal_fov_deg}")
        focal = (width / 2.0) / np.tan(np.radians(horizontal_fov_deg) / 2.0)
        return cls(
            fx=float(focal),
            fy=float(focal),
            cx=(width - 1) / 2.0,
            cy=(height - 1) / 2.0,
            width=int(width),
            height=int(height),
            distortion=np.zeros(DISTORTION_LENGTH) if distortion is None else distortion,
        )

    @property
    def horizontal_fov_deg(self) -> float:
        return float(np.degrees(2.0 * np.arctan((self.width / 2.0) / self.fx)))

    @property
    def vertical_fov_deg(self) -> float:
        return float(np.degrees(2.0 * np.arctan((self.height / 2.0) / self.fy)))

    def to_dict(self) -> dict:
        return {
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "width": int(self.width),
            "height": int(self.height),
            "distortion": [float(c) for c in self.distortion],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CameraIntrinsics":
        return cls(
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            width=int(data["width"]),
            height=int(data["height"]),
            distortion=np.asarray(data.get("distortion", np.zeros(DISTORTION_LENGTH)), dtype=float),
        )


@dataclass(frozen=True)
class Ray:
    """A viewing ray in the **world** frame.

    ``origin`` is the camera's optical centre; ``direction`` is a unit vector
    pointing away from the camera through the pixel. A point on the ray is
    ``origin + t * direction`` for ``t > 0``.
    """

    origin: np.ndarray
    direction: np.ndarray
    camera_name: str = ""
    pixel: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        origin = np.asarray(self.origin, dtype=float).reshape(3)
        direction = normalise(self.direction, "ray direction")
        origin.flags.writeable = False
        direction.flags.writeable = False
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "direction", direction)

    def point_at(self, distance: float) -> np.ndarray:
        """The point ``distance`` metres along the ray from its origin."""
        return self.origin + float(distance) * self.direction

    @property
    def elevation_deg(self) -> float:
        """Angle above the horizontal. Negative for a downward-looking ray.

        The spec's support-plane error scales as ``1 / tan(elevation)``, so a
        ray close to horizontal is a warning sign regardless of which surface
        it is intersected with.
        """
        return elevation_deg(self.direction)

    def distance_to_point(self, point) -> float:
        """Perpendicular distance from a world point to this ray's line."""
        offset = np.asarray(point, dtype=float).reshape(3) - self.origin
        along = float(offset @ self.direction)
        return float(np.linalg.norm(offset - along * self.direction))


@dataclass(frozen=True)
class Camera:
    """A fixed, calibrated camera in the room."""

    name: str
    intrinsics: CameraIntrinsics
    pose: Pose

    @property
    def position_world(self) -> np.ndarray:
        """Where this camera is, in the world frame."""
        return self.pose.camera_position_world

    # -- world -> pixel ---------------------------------------------------

    def project(self, points_world) -> tuple[np.ndarray, np.ndarray]:
        """Project world points to pixels.

        Returns ``(pixels, visible)`` where ``pixels`` is (N, 2) and
        ``visible`` is an (N,) bool mask that is True only where the point is
        in front of the camera *and* lands inside the image.

        Points behind the camera get a mask of False; their pixel values are
        meaningless and must not be used. A pinhole projection of a point
        behind the camera produces a perfectly plausible in-frame pixel, which
        is why the mask exists rather than the caller eyeballing the numbers.
        """
        points = as_points3(points_world, "points_world")
        in_camera = self.pose.world_to_camera(points)
        in_front = in_camera[:, 2] > 1e-9

        pixels = np.full((points.shape[0], 2), np.nan)
        if np.any(in_front):
            rvec, tvec = self.pose.to_rvec_tvec()
            projected, _ = cv2.projectPoints(
                points[in_front].reshape(-1, 1, 3),
                rvec.reshape(3, 1),
                tvec.reshape(3, 1),
                self.intrinsics.K,
                self.intrinsics.distortion,
            )
            pixels[in_front] = projected.reshape(-1, 2)

        inside = (
            (pixels[:, 0] >= 0.0)
            & (pixels[:, 0] <= self.intrinsics.width - 1)
            & (pixels[:, 1] >= 0.0)
            & (pixels[:, 1] <= self.intrinsics.height - 1)
        )
        return pixels, in_front & inside & np.all(np.isfinite(pixels), axis=1)

    def project_one(self, point_world) -> tuple[np.ndarray, bool]:
        """``project`` for a single point, returning ``(pixel, visible)``."""
        pixels, visible = self.project(np.asarray(point_world, dtype=float).reshape(1, 3))
        return pixels[0], bool(visible[0])

    def sees(self, point_world) -> bool:
        """True if this camera has an unobstructed-geometry view of the point.

        Field of view only -- this does not model occlusion by furniture.
        """
        return self.project_one(point_world)[1]

    # -- pixel -> ray -----------------------------------------------------

    def undistort_pixels(self, pixels) -> np.ndarray:
        """Map distorted image pixels to ideal pinhole pixels.

        Everything downstream of here assumes an undistorted image, per spec
        §8 step 2.
        """
        array = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
        if not self.intrinsics.has_distortion:
            return array.reshape(-1, 2).copy()
        undistorted = cv2.undistortPointsIter(
            array,
            self.intrinsics.K,
            self.intrinsics.distortion,
            None,
            self.intrinsics.K,
            _UNDISTORT_CRITERIA,
        )
        return undistorted.reshape(-1, 2)

    def pixel_to_normalised(self, pixels) -> np.ndarray:
        """Pixels to normalised image coordinates ``(x/z, y/z)``, undistorted."""
        array = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
        normalised = cv2.undistortPointsIter(
            array,
            self.intrinsics.K,
            self.intrinsics.distortion,
            None,
            None,
            _UNDISTORT_CRITERIA,
        )
        return normalised.reshape(-1, 2)

    def pixel_to_ray(self, pixel) -> Ray:
        """Build the world-frame viewing ray through a pixel.

        This is the operation that cannot be inverted without extra
        information: every point along the returned ray projects back to the
        same pixel. Recovering a position needs either a support surface
        (:mod:`.surfaces`) or a second camera (:mod:`.triangulation`).
        """
        normalised = self.pixel_to_normalised(pixel)[0]
        direction_camera = np.array([normalised[0], normalised[1], 1.0])
        direction_world = self.pose.direction_camera_to_world(direction_camera)
        return Ray(
            origin=self.position_world,
            direction=direction_world,
            camera_name=self.name,
            pixel=(float(np.ravel(pixel)[0]), float(np.ravel(pixel)[1])),
        )

    def rays_for_pixels(self, pixels) -> list[Ray]:
        """``pixel_to_ray`` for an (N, 2) array of pixels."""
        array = np.asarray(pixels, dtype=float).reshape(-1, 2)
        return [self.pixel_to_ray(pixel) for pixel in array]

    # -- serialisation ----------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "intrinsics": self.intrinsics.to_dict(),
            "pose": self.pose.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Camera":
        return cls(
            name=str(data["name"]),
            intrinsics=CameraIntrinsics.from_dict(data["intrinsics"]),
            pose=Pose.from_dict(data["pose"]),
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        position = self.position_world
        return (
            f"Camera({self.name!r}, at [{position[0]:.2f}, {position[1]:.2f}, "
            f"{position[2]:.2f}] m, {self.intrinsics.width}x{self.intrinsics.height})"
        )
