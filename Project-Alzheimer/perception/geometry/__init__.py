"""Geometry: pixels to world coordinates, and the honesty that has to go with it.

Stage 1 of the spec's build order, and the stage it says projects like this
fail at. Nothing here needs a camera, a GPU or a trained model -- it is all
testable on synthetic data today.

Entry points
------------
:class:`PositionEstimator`
    What the rest of the system calls. Observations in, a
    :class:`PositionFix` out, with multi-camera triangulation as the default
    path and single-view surface intersection as the fallback.

:func:`solve_camera_pose`
    Calibration: where is this camera, and is the answer good enough to use.

:func:`monte_carlo_uncertainty`, :func:`surface_misidentification_error`
    The measurement functions behind the report's results section.

Conventions are fixed in :mod:`perception.geometry.frames` and are not
negotiable; read that module before changing anything here.
"""

from .calibration import (
    CalibrationResult,
    MarkerLayout,
    IntrinsicsSolution,
    calibrate_intrinsics,
    solve_intrinsics,
    marker_corner_points,
    reprojection_residuals,
    solve_camera_pose,
)
from .camera import Camera, CameraIntrinsics, Ray
from .errors import (
    CalibrationError,
    DegenerateGeometryError,
    GeometryError,
    OutOfBoundsError,
)
from .estimator import (
    METHOD_MULTI_VIEW,
    METHOD_SINGLE_VIEW,
    PositionEstimator,
    PositionFix,
    nearest_surface,
)
from .frames import Pose, elevation_deg, orthonormalise, rotation_angle_deg
from .surfaces import (
    SingleViewEstimate,
    SupportSurface,
    SurfaceHit,
    SurfaceModel,
    candidate_hits,
    intersect_ray_with_plane,
    intersect_ray_with_surface,
    resolve_pixel,
    support_plane_error_m,
)
from .triangulation import (
    MultiViewEstimate,
    max_pairwise_angle_deg,
    triangulate_observations,
    triangulate_rays,
)
from .uncertainty import (
    PositionUncertainty,
    compare_single_and_multi_view,
    monte_carlo_uncertainty,
    multi_view_uncertainty,
    propagate_pixel_noise,
    single_view_uncertainty,
    surface_misidentification_error,
)

__all__ = [
    # frames
    "Pose",
    "elevation_deg",
    "orthonormalise",
    "rotation_angle_deg",
    # camera
    "Camera",
    "CameraIntrinsics",
    "Ray",
    # errors
    "GeometryError",
    "DegenerateGeometryError",
    "OutOfBoundsError",
    "CalibrationError",
    # surfaces
    "SupportSurface",
    "SurfaceModel",
    "SurfaceHit",
    "SingleViewEstimate",
    "intersect_ray_with_plane",
    "intersect_ray_with_surface",
    "candidate_hits",
    "resolve_pixel",
    "support_plane_error_m",
    # triangulation
    "MultiViewEstimate",
    "triangulate_rays",
    "triangulate_observations",
    "max_pairwise_angle_deg",
    # estimator
    "PositionEstimator",
    "PositionFix",
    "nearest_surface",
    "METHOD_MULTI_VIEW",
    "METHOD_SINGLE_VIEW",
    # calibration
    "CalibrationResult",
    "MarkerLayout",
    "solve_camera_pose",
    "IntrinsicsSolution",
    "calibrate_intrinsics",
    "solve_intrinsics",
    "marker_corner_points",
    "reprojection_residuals",
    # uncertainty
    "PositionUncertainty",
    "propagate_pixel_noise",
    "single_view_uncertainty",
    "multi_view_uncertainty",
    "monte_carlo_uncertainty",
    "surface_misidentification_error",
    "compare_single_and_multi_view",
]
