"""How far wrong is this position, given how noisy the pixels are?

Spec §5: "Report the positional uncertainty in metres that results from a
given pixel-level measurement error. **This produces the accuracy figures for
the project report.**"

Two routes, deliberately both implemented:

:func:`propagate_pixel_noise`
    Linearised. Builds the Jacobian of (pixels -> world point) numerically and
    pushes the pixel covariance through it: ``C_world = J C_pixel J^T``. Fast,
    gives a full 3x3 covariance, and is the right tool inside a tracking
    filter that wants a measurement covariance every frame.

:func:`monte_carlo_uncertainty`
    Samples. Perturbs the pixels and re-runs the real estimator thousands of
    times. Slow, but assumption-free -- it captures the non-linearity that the
    Jacobian throws away, and it keeps working where the linearisation breaks
    down (grazing rays, near-parallel views, an estimate sitting on a surface
    boundary).

They are both here because agreement between them is itself the evidence that
the linearisation is trustworthy in a given configuration, and disagreement is
a warning that the geometry is in a regime where a covariance is a misleading
way to describe the error. The report should quote the Monte Carlo figures and
use the linearised ones to show they are consistent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import Camera
from .errors import GeometryError
from .surfaces import SurfaceModel, SupportSurface, intersect_ray_with_plane
from .triangulation import triangulate_rays

# Pixel step for the numerical Jacobian. Large enough that the estimator's own
# rounding does not dominate the difference, small enough to stay linear.
JACOBIAN_STEP_PX = 0.5


@dataclass(frozen=True)
class PositionUncertainty:
    """Positional uncertainty in metres, in several forms.

    The covariance is the complete answer; the scalars are what goes in a
    table in the report.
    """

    covariance: np.ndarray
    """(3, 3) position covariance in the world frame, m^2."""
    method: str
    n_samples: int | None = None

    def __post_init__(self) -> None:
        covariance = np.asarray(self.covariance, dtype=float).reshape(3, 3)
        covariance.flags.writeable = False
        object.__setattr__(self, "covariance", covariance)

    @property
    def sigma_xyz_m(self) -> np.ndarray:
        """Per-axis standard deviations, metres."""
        return np.sqrt(np.clip(np.diag(self.covariance), 0.0, None))

    @property
    def sigma_horizontal_m(self) -> float:
        """RMS horizontal (x/y) error, metres.

        The number that matters operationally: the robot navigates on the
        floor plane, and height error mostly does not affect where it drives.
        """
        return float(np.sqrt(max(self.covariance[0, 0] + self.covariance[1, 1], 0.0)))

    @property
    def sigma_vertical_m(self) -> float:
        return float(np.sqrt(max(self.covariance[2, 2], 0.0)))

    @property
    def sigma_3d_m(self) -> float:
        """RMS 3D error, metres -- the trace, which is rotation-invariant."""
        return float(np.sqrt(max(float(np.trace(self.covariance)), 0.0)))

    @property
    def principal_axes_m(self) -> np.ndarray:
        """Standard deviations along the covariance's principal axes, largest first.

        A long thin ellipsoid means the geometry constrains one direction far
        worse than the others -- the signature of a near-parallel ray pair, or
        of a single view where the error runs along the viewing direction.
        """
        eigenvalues = np.linalg.eigvalsh(self.covariance)
        return np.sqrt(np.clip(eigenvalues, 0.0, None))[::-1]

    @property
    def anisotropy(self) -> float:
        """Ratio of largest to smallest principal standard deviation.

        Near 1 is a well-conditioned fix. Large means the estimate is
        essentially one-dimensionally uncertain.
        """
        axes = self.principal_axes_m
        return float(axes[0] / max(axes[-1], 1e-12))

    def horizontal_radius_m(self, probability: float = 0.95) -> float:
        """Radius of the horizontal circle containing ``probability`` of the error.

        Assumes the horizontal error is roughly circular Gaussian, so this is
        the Rayleigh quantile. Quoting a 95% radius is more honest than
        quoting a standard deviation, because it is the number that answers
        "how far might the robot actually be off".
        """
        if not 0.0 < probability < 1.0:
            raise ValueError(f"probability must be in (0, 1), got {probability}")
        sigma_per_axis = self.sigma_horizontal_m / np.sqrt(2.0)
        return float(sigma_per_axis * np.sqrt(-2.0 * np.log(1.0 - probability)))

    def summary(self) -> str:  # pragma: no cover - reporting aid
        return (
            f"horizontal sigma {self.sigma_horizontal_m * 100:.1f} cm, "
            f"95% within {self.horizontal_radius_m() * 100:.1f} cm, "
            f"vertical sigma {self.sigma_vertical_m * 100:.1f} cm, "
            f"anisotropy {self.anisotropy:.1f} ({self.method})"
        )


# -- the estimators, as plain pixel -> point functions --------------------


def _single_view_point(
    camera: Camera, pixel, surface: SupportSurface, min_elevation_deg: float
) -> np.ndarray:
    ray = camera.pixel_to_ray(pixel)
    point, _ = intersect_ray_with_plane(
        ray, surface.height_m, min_elevation_deg=min_elevation_deg
    )
    return point


def _multi_view_point(cameras, pixels, min_ray_angle_deg: float) -> np.ndarray:
    rays = [camera.pixel_to_ray(pixel) for camera, pixel in zip(cameras, pixels)]
    return triangulate_rays(rays, min_ray_angle_deg=min_ray_angle_deg).point_world


# -- linearised propagation ----------------------------------------------


def propagate_pixel_noise(
    estimator,
    pixels,
    pixel_noise_px: float,
    *,
    step_px: float = JACOBIAN_STEP_PX,
) -> PositionUncertainty:
    """Push pixel noise through any pixel -> point estimator.

    ``estimator`` takes an (M, 2) array of pixels and returns a (3,) world
    point. ``pixel_noise_px`` is the per-coordinate standard deviation of the
    detector's centroid error, assumed independent between coordinates and
    between cameras -- reasonable for independent detections, and it is the
    assumption the report should state.

    The Jacobian is built by central differences, so this works for the
    surface-intersection estimator and the triangulation estimator alike
    without either needing to know it is being differentiated.
    """
    base_pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
    n_coordinates = base_pixels.size

    base_point = np.asarray(estimator(base_pixels), dtype=float).reshape(3)
    if not np.all(np.isfinite(base_point)):
        raise GeometryError("estimator returned a non-finite point; cannot linearise")

    jacobian = np.zeros((3, n_coordinates))
    flat = base_pixels.reshape(-1)
    for index in range(n_coordinates):
        forward = flat.copy()
        backward = flat.copy()
        forward[index] += step_px
        backward[index] -= step_px
        point_forward = np.asarray(
            estimator(forward.reshape(-1, 2)), dtype=float
        ).reshape(3)
        point_backward = np.asarray(
            estimator(backward.reshape(-1, 2)), dtype=float
        ).reshape(3)
        jacobian[:, index] = (point_forward - point_backward) / (2.0 * step_px)

    pixel_covariance = (float(pixel_noise_px) ** 2) * np.eye(n_coordinates)
    covariance = jacobian @ pixel_covariance @ jacobian.T
    # Symmetrise: differencing leaves asymmetries at the 1e-18 level that make
    # eigenvalue routines complain.
    covariance = 0.5 * (covariance + covariance.T)
    return PositionUncertainty(covariance=covariance, method="linearised")


def single_view_uncertainty(
    camera: Camera,
    pixel,
    surface: SupportSurface,
    pixel_noise_px: float = 2.0,
    *,
    min_elevation_deg: float = 8.0,
) -> PositionUncertainty:
    """Uncertainty of a one-camera, one-surface position estimate.

    Note what this does *not* include: the error from picking the wrong
    surface. That is a systematic error, not a noise term, and it is typically
    an order of magnitude larger. See :func:`surface_misidentification_error`.
    """
    return propagate_pixel_noise(
        lambda pixels: _single_view_point(camera, pixels[0], surface, min_elevation_deg),
        np.asarray(pixel, dtype=float).reshape(1, 2),
        pixel_noise_px,
    )


def multi_view_uncertainty(
    cameras,
    pixels,
    pixel_noise_px: float = 2.0,
    *,
    min_ray_angle_deg: float = 5.0,
) -> PositionUncertainty:
    """Uncertainty of a triangulated position from two or more cameras."""
    camera_list = list(cameras)
    return propagate_pixel_noise(
        lambda p: _multi_view_point(camera_list, p, min_ray_angle_deg),
        np.asarray(pixels, dtype=float).reshape(-1, 2),
        pixel_noise_px,
    )


# -- Monte Carlo ----------------------------------------------------------


def monte_carlo_uncertainty(
    estimator,
    pixels,
    pixel_noise_px: float,
    *,
    samples: int = 2000,
    rng: np.random.Generator | None = None,
) -> tuple[PositionUncertainty, np.ndarray]:
    """Sample the error distribution by perturbing the pixels and re-estimating.

    Returns ``(uncertainty, points)`` where ``points`` is the (K, 3) cloud of
    estimates that survived -- draws where the estimator raised on degenerate
    geometry are dropped, and a large drop count is itself the finding.

    Slower than :func:`propagate_pixel_noise` and more trustworthy. The report
    should quote these numbers.
    """
    base_pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
    generator = rng if rng is not None else np.random.default_rng(0)

    points: list[np.ndarray] = []
    for _ in range(int(samples)):
        noisy = base_pixels + generator.normal(0.0, pixel_noise_px, size=base_pixels.shape)
        try:
            points.append(np.asarray(estimator(noisy), dtype=float).reshape(3))
        except GeometryError:
            continue  # degenerate draw; excluded rather than fudged

    if len(points) < 2:
        raise GeometryError(
            f"only {len(points)} of {samples} Monte Carlo draws produced a position; "
            "the geometry is degenerate under this noise level"
        )

    cloud = np.vstack(points)
    covariance = np.cov(cloud.T)
    return (
        PositionUncertainty(
            covariance=covariance, method="monte_carlo", n_samples=cloud.shape[0]
        ),
        cloud,
    )


# -- the systematic error that dominates everything -----------------------


def surface_misidentification_error(
    camera: Camera,
    true_point_world,
    assumed_surface_height_m: float,
    *,
    min_elevation_deg: float = 8.0,
) -> dict:
    """How far wrong a single view goes when it picks the wrong surface.

    Spec §9 asks for this number explicitly and expects it to be large:
    "**This number is the justification for overlapping camera coverage** and
    is one of the more defensible findings the project can produce."

    Projects ``true_point_world`` into ``camera``, then resolves that pixel
    against a plane at ``assumed_surface_height_m`` and measures how far the
    answer moved. Returns the measured error alongside the spec's closed-form
    prediction ``height_error / tan(elevation)``, so the report can show the
    two agree.
    """
    true_point = np.asarray(true_point_world, dtype=float).reshape(3)
    pixel, visible = camera.project_one(true_point)
    if not visible:
        raise GeometryError(
            f"camera {camera.name!r} cannot see "
            f"({true_point[0]:.2f}, {true_point[1]:.2f}, {true_point[2]:.2f})"
        )

    ray = camera.pixel_to_ray(pixel)
    assumed_point, _ = intersect_ray_with_plane(
        ray, assumed_surface_height_m, min_elevation_deg=min_elevation_deg
    )

    horizontal_error = float(np.linalg.norm(assumed_point[:2] - true_point[:2]))
    height_error = abs(float(assumed_surface_height_m) - float(true_point[2]))
    elevation = abs(ray.elevation_deg)
    predicted = (
        height_error / np.tan(np.radians(elevation)) if elevation > 1e-6 else float("inf")
    )

    return {
        "camera": camera.name,
        "true_point_world": true_point,
        "assumed_point_world": assumed_point,
        "true_height_m": float(true_point[2]),
        "assumed_height_m": float(assumed_surface_height_m),
        "height_error_m": height_error,
        "ray_elevation_deg": elevation,
        "horizontal_error_m": horizontal_error,
        "predicted_error_m": float(predicted),
        "camera_distance_m": float(np.linalg.norm(camera.position_world - true_point)),
    }


def compare_single_and_multi_view(
    cameras,
    true_point_world,
    surface: SupportSurface,
    pixel_noise_px: float = 2.0,
    *,
    samples: int = 1000,
    rng: np.random.Generator | None = None,
) -> dict:
    """Measure what a second camera buys, on identical noisy input.

    Spec §9 requires that a multi-camera estimate beats a single-camera one on
    the same noisy input. This produces the numbers behind that claim: the
    error distribution each way, driven by the same pixel noise level, with
    the single-view estimate given the *correct* surface so the comparison is
    as favourable to it as it can honestly be.
    """
    camera_list = list(cameras)
    if len(camera_list) < 2:
        raise ValueError("need at least 2 cameras to compare against a single view")

    true_point = np.asarray(true_point_world, dtype=float).reshape(3)
    pixels = []
    for camera in camera_list:
        pixel, visible = camera.project_one(true_point)
        if not visible:
            raise GeometryError(f"camera {camera.name!r} cannot see the test point")
        pixels.append(pixel)
    pixel_array = np.vstack(pixels)

    generator = rng if rng is not None else np.random.default_rng(0)

    single_errors: list[float] = []
    multi_errors: list[float] = []
    for _ in range(int(samples)):
        noisy = pixel_array + generator.normal(0.0, pixel_noise_px, size=pixel_array.shape)
        try:
            single = _single_view_point(camera_list[0], noisy[0], surface, 8.0)
            single_errors.append(float(np.linalg.norm(single[:2] - true_point[:2])))
        except GeometryError:
            pass
        try:
            multi = _multi_view_point(camera_list, noisy, 5.0)
            multi_errors.append(float(np.linalg.norm(multi[:2] - true_point[:2])))
        except GeometryError:
            pass

    def _stats(errors: list[float]) -> dict:
        if not errors:
            return {"n": 0, "median_m": float("nan"), "p95_m": float("nan"), "mean_m": float("nan")}
        array = np.asarray(errors)
        return {
            "n": int(array.size),
            "median_m": float(np.median(array)),
            "p95_m": float(np.percentile(array, 95)),
            "mean_m": float(np.mean(array)),
        }

    single_stats = _stats(single_errors)
    multi_stats = _stats(multi_errors)
    return {
        "pixel_noise_px": float(pixel_noise_px),
        "true_point_world": true_point,
        "single_view": single_stats,
        "multi_view": multi_stats,
        "improvement_factor": (
            single_stats["median_m"] / multi_stats["median_m"]
            if multi_stats["median_m"] > 0
            else float("inf")
        ),
    }
