"""Multi-camera position estimation -- the default path, not the fallback.

Spec §5 is emphatic about this: when two or more cameras see the same object,
**no height assumption is needed**, and the whole argument for overlapping
camera coverage is that it removes the systematic error described in
:mod:`perception.geometry.surfaces`. A single-camera estimate is what the
system falls back to when it has no choice.

Method
------
Two viewing rays that should meet at an object will not actually intersect;
calibration error and detection noise leave them skew. The estimate is the
point closest to all of them in a least-squares sense: minimise

    sum_i || (I - d_i d_i^T) (p - o_i) ||^2

over ``p``, where ``o_i`` is camera ``i``'s centre and ``d_i`` its unit ray
direction. The bracket projects onto the plane perpendicular to the ray, so
each term is the squared perpendicular distance from ``p`` to ray ``i``.
Differentiating gives a 3x3 linear system::

    A = sum_i (I - d_i d_i^T)
    b = sum_i (I - d_i d_i^T) o_i
    p = A^-1 b

The residual falls out for free and is a genuinely useful quality figure: if
the rays pass within 8 mm of a common point the cameras agree, and if they
miss by 40 cm something is wrong -- a stale calibration, or two different
objects mistaken for one.

Degeneracy
----------
``A`` becomes singular as the rays become parallel. Two cameras side by side
looking the same way can give a beautifully small residual while the position
along the shared direction is almost unconstrained. The residual alone will
not catch this, so the angle between the rays is checked explicitly and
:class:`DegenerateGeometryError` is raised. Spec §5 requires exactly this:
near-parallel rays must raise, not return a plausible-looking number.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .camera import Camera, Ray
from .errors import DegenerateGeometryError

# Minimum angle between the widest pair of rays. Below this the intersection
# is poorly conditioned along the shared viewing direction: at 5 degrees, a
# 2-pixel disagreement on a 4 m sightline already moves the estimate by
# several centimetres along that axis, and it degrades quadratically.
DEFAULT_MIN_RAY_ANGLE_DEG = 5.0

# Backstop on the normal matrix, for configurations the pairwise-angle test
# misses -- e.g. three rays that are pairwise separated but very nearly
# coplanar-and-concurrent.
MAX_CONDITION_NUMBER = 1.0e6

# Ray agreement at which multi-view confidence has halved. Two well-calibrated
# cameras on a 3 m sightline with 2 px of detection noise typically agree to
# within a couple of centimetres, so 5 cm marks the point where the views have
# started genuinely disagreeing rather than just being noisy.
CONFIDENCE_AGREEMENT_SCALE_M = 0.05

# Ray separation above which the geometry is considered fully conditioned.
WELL_CONDITIONED_ANGLE_DEG = 15.0


@dataclass(frozen=True)
class MultiViewEstimate:
    """A position fixed by two or more cameras, with its agreement figures."""

    point_world: np.ndarray
    camera_names: tuple[str, ...]
    ray_rms_distance_m: float
    """RMS perpendicular distance from the estimate to each contributing ray.

    The headline "how well do the views agree" number.
    """
    ray_max_distance_m: float
    max_pairwise_angle_deg: float
    """Angle between the most widely separated pair of rays. Small is bad."""
    condition_number: float
    reprojection_rms_px: float | None
    confidence: float

    def __post_init__(self) -> None:
        point = np.asarray(self.point_world, dtype=float).reshape(3)
        point.flags.writeable = False
        object.__setattr__(self, "point_world", point)

    @property
    def n_cameras(self) -> int:
        return len(self.camera_names)

    def describe(self) -> str:  # pragma: no cover - reporting aid
        return (
            f"({self.point_world[0]:.3f}, {self.point_world[1]:.3f}, "
            f"{self.point_world[2]:.3f}) m from {self.n_cameras} cameras "
            f"[{', '.join(self.camera_names)}], rays agree to "
            f"{self.ray_rms_distance_m * 1000:.1f} mm, confidence {self.confidence:.2f}"
        )


def max_pairwise_angle_deg(rays) -> float:
    """The widest angle between any pair of ray directions, in degrees.

    This is the conditioning of the intersection stated in a form that can go
    straight into a report: two cameras 90 degrees apart around an object give
    an excellent fix, two cameras 2 degrees apart give an expensive guess.
    """
    directions = [np.asarray(ray.direction, dtype=float) for ray in rays]
    if len(directions) < 2:
        return 0.0
    widest = 0.0
    for first, second in combinations(directions, 2):
        cosine = float(np.clip(first @ second, -1.0, 1.0))
        widest = max(widest, float(np.degrees(np.arccos(cosine))))
    return widest


def _confidence_from(
    ray_rms_distance_m: float, max_angle_deg: float
) -> float:
    """Fold view agreement and ray geometry into one [0, 1] number."""
    agreement = 1.0 / (1.0 + (ray_rms_distance_m / CONFIDENCE_AGREEMENT_SCALE_M) ** 2)
    geometry = float(np.clip(max_angle_deg / WELL_CONDITIONED_ANGLE_DEG, 0.0, 1.0))
    return float(np.clip(agreement * geometry, 0.0, 1.0))


def triangulate_rays(
    rays,
    *,
    min_ray_angle_deg: float = DEFAULT_MIN_RAY_ANGLE_DEG,
    weights=None,
    require_in_front: bool = True,
) -> MultiViewEstimate:
    """Find the point closest to a bundle of viewing rays.

    Needs at least two rays and no support-surface assumption at all -- this
    is the whole point of overlapping coverage.

    Raises :class:`DegenerateGeometryError` when the rays are too close to
    parallel for the intersection to mean anything, when the normal matrix is
    ill-conditioned, or when the resulting point lies behind a contributing
    camera.
    """
    ray_list = list(rays)
    if len(ray_list) < 2:
        raise ValueError(
            f"triangulation needs at least 2 rays, got {len(ray_list)}. "
            "For a single view use perception.geometry.surfaces.resolve_pixel."
        )

    if weights is None:
        weight_array = np.ones(len(ray_list))
    else:
        weight_array = np.asarray(weights, dtype=float).reshape(-1)
        if weight_array.size != len(ray_list):
            raise ValueError(
                f"got {weight_array.size} weights for {len(ray_list)} rays"
            )
        if np.any(weight_array <= 0.0):
            raise ValueError("ray weights must be positive")

    widest_angle = max_pairwise_angle_deg(ray_list)
    if widest_angle < min_ray_angle_deg:
        names = ", ".join(ray.camera_name or "?" for ray in ray_list)
        raise DegenerateGeometryError(
            f"rays from [{names}] are separated by only {widest_angle:.3f} deg, "
            f"below the {min_ray_angle_deg:.2f} deg limit. Near-parallel rays leave "
            "the position along the shared viewing direction essentially "
            "unconstrained, so no estimate is reported."
        )

    normal_matrix = np.zeros((3, 3))
    rhs = np.zeros(3)
    for ray, weight in zip(ray_list, weight_array):
        direction = np.asarray(ray.direction, dtype=float)
        projector = np.eye(3) - np.outer(direction, direction)
        normal_matrix += weight * projector
        rhs += weight * (projector @ np.asarray(ray.origin, dtype=float))

    condition = float(np.linalg.cond(normal_matrix))
    if not np.isfinite(condition) or condition > MAX_CONDITION_NUMBER:
        raise DegenerateGeometryError(
            f"the ray bundle is numerically degenerate (condition number "
            f"{condition:.3e} exceeds {MAX_CONDITION_NUMBER:.0e}). The rays do not "
            "constrain all three axes; no estimate is reported."
        )

    point = np.linalg.solve(normal_matrix, rhs)

    if require_in_front:
        for ray in ray_list:
            along = float((point - np.asarray(ray.origin, dtype=float)) @ ray.direction)
            if along <= 0.0:
                raise DegenerateGeometryError(
                    f"the triangulated point lies {abs(along):.3f} m behind camera "
                    f"{ray.camera_name or '?'}, which cannot be observing it"
                )

    distances = np.array([ray.distance_to_point(point) for ray in ray_list])
    rms_distance = float(np.sqrt(np.mean(distances**2)))

    return MultiViewEstimate(
        point_world=point,
        camera_names=tuple(ray.camera_name for ray in ray_list),
        ray_rms_distance_m=rms_distance,
        ray_max_distance_m=float(np.max(distances)),
        max_pairwise_angle_deg=widest_angle,
        condition_number=condition,
        reprojection_rms_px=None,
        confidence=_confidence_from(rms_distance, widest_angle),
    )


def triangulate_observations(
    observations,
    *,
    min_ray_angle_deg: float = DEFAULT_MIN_RAY_ANGLE_DEG,
    require_in_front: bool = True,
) -> MultiViewEstimate:
    """Triangulate from ``(camera, pixel)`` pairs.

    Convenience over :func:`triangulate_rays` that also reports reprojection
    error, which catches a mistake the ray residual cannot: if one camera's
    stored pose is wrong, its ray is wrong in world coordinates but the bundle
    may still close up tidily somewhere plausible. Reprojecting the result
    back into each image compares against what was actually measured.
    """
    pairs = list(observations)
    if len(pairs) < 2:
        raise ValueError(f"triangulation needs at least 2 observations, got {len(pairs)}")

    rays = [camera.pixel_to_ray(pixel) for camera, pixel in pairs]
    estimate = triangulate_rays(
        rays, min_ray_angle_deg=min_ray_angle_deg, require_in_front=require_in_front
    )

    residuals = []
    for camera, pixel in pairs:
        projected, _ = camera.project_one(estimate.point_world)
        if np.all(np.isfinite(projected)):
            residuals.append(projected - np.asarray(pixel, dtype=float).reshape(2))
    reprojection_rms = (
        float(np.sqrt(np.mean(np.sum(np.vstack(residuals) ** 2, axis=1))))
        if residuals
        else None
    )

    return MultiViewEstimate(
        point_world=estimate.point_world,
        camera_names=tuple(camera.name for camera, _ in pairs),
        ray_rms_distance_m=estimate.ray_rms_distance_m,
        ray_max_distance_m=estimate.ray_max_distance_m,
        max_pairwise_angle_deg=estimate.max_pairwise_angle_deg,
        condition_number=estimate.condition_number,
        reprojection_rms_px=reprojection_rms,
        confidence=estimate.confidence,
    )
