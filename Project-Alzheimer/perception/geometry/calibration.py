"""Recovering a fixed camera's pose from markers at known world positions.

This is the software half of spec §8. The physical half -- printing markers at
a precisely measured size on matte paper, measuring where they lie, and taking
them up afterwards so they are not a trip hazard in a patient's home -- is a
procedure this module has to support, not replace.

Order of operations, and why it matters
---------------------------------------
1. **Intrinsics first** (:func:`calibrate_intrinsics`). Pose estimation
   assumes an undistorted image. Solving a pose against a lens whose
   distortion is unknown produces a pose that absorbs the distortion: it fits
   the calibration points well and is wrong everywhere else.

2. **Then pose** (:func:`solve_camera_pose`), from markers whose world
   positions were measured with a tape.

3. **Then check** -- always. A pose that misses the reprojection budget is
   rejected by raising :class:`CalibrationError`. Spec §5 requires this: the
   failure mode of silently accepting a bad pose is a system that is confident
   and wrong about every object it ever sees, which is the outcome the whole
   project is built to avoid.

The canonical origin
--------------------
Spec §8 step 5: one permanent marker is designated the origin, and every other
measurement is expressed relative to it. Without that, re-running calibration
after a camera is bumped silently invalidates every coordinate already in the
database -- the room gets re-mapped and the stored "glasses at (2.1, 3.4)"
now refers to somewhere else entirely. :class:`MarkerLayout` records which
marker that is, so the choice is part of the configuration rather than folklore.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import Camera, CameraIntrinsics
from .errors import CalibrationError
from .frames import Pose, orthonormalise

# Reprojection budget for an accepted camera pose. Sub-pixel is achievable
# with well-printed markers on matte paper and correct intrinsics; 1 px is a
# deliberately forgiving ceiling that still rejects a genuinely bad solve.
DEFAULT_REPROJECTION_BUDGET_PX = 1.0

# A single 4-corner marker is solvable but noise-sensitive (spec §8 step 3),
# so a solve resting on fewer points than this is flagged.
RECOMMENDED_MIN_POINTS = 8

# Fraction of the supplied points RANSAC must keep for the solve to be
# trusted. One mis-measured marker out of six costs 17% of the points and is
# exactly what RANSAC is for; losing 40% means the correspondences themselves
# are wrong, and the pose fitted to the surviving minority can be both
# self-consistent and completely false. See ``_check_plausible``.
DEFAULT_MIN_INLIER_FRACTION = 0.6

# Minimum height of the camera above the highest calibration marker, in
# metres. Markers lie flat on floors and tables; the cameras that observe them
# are mounted high. A solved pose below its own markers is not a camera.
MIN_HEIGHT_ABOVE_MARKERS_M = 0.10


@dataclass(frozen=True)
class CalibrationResult:
    """An accepted camera pose, with the evidence that it is any good."""

    camera_name: str
    pose: Pose
    reprojection_rms_px: float
    reprojection_max_px: float
    n_points: int
    residuals_px: np.ndarray
    """(N, 2) per-point reprojection residuals, for diagnosing a bad marker."""
    budget_px: float
    method: str
    inlier_fraction: float = 1.0
    """Fraction of supplied points the pose was actually fitted to.

    A low value means most of the correspondences disagreed with the accepted
    pose, which is a far stronger warning than a good reprojection error is a
    reassurance -- the error is only ever measured over the points that
    survived.
    """
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        residuals = np.asarray(self.residuals_px, dtype=float).reshape(-1, 2)
        residuals.flags.writeable = False
        object.__setattr__(self, "residuals_px", residuals)

    @property
    def worst_point_index(self) -> int:
        """Index of the point with the largest residual -- the one to re-measure."""
        return int(np.argmax(np.linalg.norm(self.residuals_px, axis=1)))

    def to_camera(self, intrinsics: CameraIntrinsics) -> Camera:
        """Build the configured :class:`Camera` this calibration describes."""
        return Camera(name=self.camera_name, intrinsics=intrinsics, pose=self.pose)

    def summary(self) -> str:
        """A line for the calibration operator to read before walking away."""
        position = self.pose.camera_position_world
        text = (
            f"{self.camera_name}: at ({position[0]:.3f}, {position[1]:.3f}, "
            f"{position[2]:.3f}) m, reprojection RMS {self.reprojection_rms_px:.3f} px "
            f"(max {self.reprojection_max_px:.3f}) over {self.n_points} points "
            f"via {self.method}"
        )
        for warning in self.warnings:
            text += f"\n  warning: {warning}"
        return text


def _check_plausible(
    pose: Pose,
    world_points: np.ndarray,
    camera_name: str,
    *,
    require_above_markers: bool,
) -> None:
    """Reject a pose that is arithmetically consistent but physically absurd.

    **A low reprojection error is not proof of a correct pose**, and this is
    not a hypothetical. With a roughly symmetric marker layout, pairing the
    detected corners with the world points in reverse order yields a pose that
    RANSAC fits to a six-point subset with 0.64 px reprojection error -- well
    inside any sane budget -- while placing the camera 2.7 m *below the floor*
    looking upward, 9 m from where it actually is.

    The reprojection budget cannot catch that, because it is only ever
    measured over the points the solver chose to believe. What catches it is
    knowing something about the room that the algebra does not: the markers
    lie flat on the floor and the furniture, and the cameras that see them are
    mounted above. A camera below its own markers, or looking up at markers
    lying on the ground, is not a camera that could have taken this picture.

    Spec §5 requires rejecting a bad pose "rather than returning it silently",
    and spec §8's whole point is that a wrong pose corrupts every position the
    system will ever report. This is cheap insurance against the failure mode
    that the obvious check misses.
    """
    if not require_above_markers:
        return

    highest_marker = float(np.max(world_points[:, 2]))
    camera_height = float(pose.camera_position_world[2])
    if camera_height < highest_marker + MIN_HEIGHT_ABOVE_MARKERS_M:
        raise CalibrationError(
            f"{camera_name}: solved camera position is at z={camera_height:.3f} m, "
            f"which is not above the highest calibration marker "
            f"(z={highest_marker:.3f} m). The solve is self-consistent but "
            "physically impossible, which almost always means the image corners "
            "were paired with the wrong world points -- check corner ordering "
            "and marker identities. Pass require_above_markers=False only if "
            "this camera genuinely looks upward."
        )


def reprojection_residuals(
    pose: Pose,
    intrinsics: CameraIntrinsics,
    world_points: np.ndarray,
    image_points: np.ndarray,
) -> np.ndarray:
    """(N, 2) differences between where points land and where they were seen."""
    rvec, tvec = pose.to_rvec_tvec()
    projected, _ = cv2.projectPoints(
        np.asarray(world_points, dtype=float).reshape(-1, 1, 3),
        rvec.reshape(3, 1),
        tvec.reshape(3, 1),
        intrinsics.K,
        intrinsics.distortion,
    )
    return projected.reshape(-1, 2) - np.asarray(image_points, dtype=float).reshape(-1, 2)


def solve_camera_pose(
    world_points,
    image_points,
    intrinsics: CameraIntrinsics,
    *,
    camera_name: str = "camera",
    budget_px: float = DEFAULT_REPROJECTION_BUDGET_PX,
    use_ransac: bool | None = None,
    ransac_threshold_px: float = 3.0,
    refine: bool = True,
    min_inlier_fraction: float = DEFAULT_MIN_INLIER_FRACTION,
    require_above_markers: bool = True,
) -> CalibrationResult:
    """Solve where a camera is, from markers whose world positions are known.

    ``world_points`` is (N, 3) in metres in the world frame; ``image_points``
    is the matching (N, 2) in pixels. Marker corners are the usual source, and
    the two arrays must be in the same order -- a corner-ordering mismatch is
    the single most common way this step goes wrong, and it shows up as a
    reprojection error of tens of pixels rather than as anything subtler.

    Returns a :class:`CalibrationResult` only if the solve met ``budget_px``,
    kept at least ``min_inlier_fraction`` of the points, and produced a
    physically possible pose. Otherwise raises :class:`CalibrationError`,
    carrying the achieved error so the operator can tell "one marker is
    mis-measured" (one huge residual) from "the intrinsics are wrong"
    (everything moderately bad).

    The last two checks exist because **the reprojection budget alone is not
    sufficient**: a wrong set of correspondences can produce a pose that fits
    a subset of the points beautifully and is metres from the truth. See
    :func:`_check_plausible`.

    ``use_ransac`` defaults to on whenever there are enough points to afford
    discarding some, which handles the mis-measured-marker case by rejecting
    it rather than letting it drag the whole pose.
    """
    world = np.asarray(world_points, dtype=float).reshape(-1, 3)
    image = np.asarray(image_points, dtype=float).reshape(-1, 2)

    if world.shape[0] != image.shape[0]:
        raise CalibrationError(
            f"{camera_name}: {world.shape[0]} world points but {image.shape[0]} "
            "image points; these must correspond one-to-one and in the same order"
        )
    if world.shape[0] < 4:
        raise CalibrationError(
            f"{camera_name}: pose estimation needs at least 4 points, got "
            f"{world.shape[0]}. One marker provides 4 corners."
        )
    if not np.all(np.isfinite(world)) or not np.all(np.isfinite(image)):
        raise CalibrationError(f"{camera_name}: calibration points contain non-finite values")

    warnings: list[str] = []
    if world.shape[0] < RECOMMENDED_MIN_POINTS:
        warnings.append(
            f"only {world.shape[0]} points: solvable but noise-sensitive. "
            "Spec §8 step 3 asks for several markers in each camera's view."
        )

    # Coplanar points (all markers flat on one floor) are the normal case for
    # this procedure. SQPNP handles planar and non-planar configurations alike,
    # unlike the iterative solver, which needs a good initial guess for planar
    # input and can converge to a mirrored pose without one.
    centred = world - world.mean(axis=0)
    singular_values = np.linalg.svd(centred, compute_uv=False)
    spread = float(singular_values[2] / max(singular_values[0], 1e-12))
    if spread < 1e-6:
        warnings.append(
            "all calibration points are coplanar; this is expected for markers "
            "on the floor, but markers at two different heights give a better "
            "conditioned solve"
        )

    if use_ransac is None:
        use_ransac = world.shape[0] >= RECOMMENDED_MIN_POINTS

    object_points = world.reshape(-1, 1, 3)
    image_points_cv = image.reshape(-1, 1, 2)
    inlier_index = np.arange(world.shape[0])
    method = "SQPNP"

    if use_ransac:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            object_points,
            image_points_cv,
            intrinsics.K,
            intrinsics.distortion,
            reprojectionError=float(ransac_threshold_px),
            iterationsCount=500,
            confidence=0.999,
            flags=cv2.SOLVEPNP_SQPNP,
        )
        if not ok or inliers is None or len(inliers) < 4:
            # Fall through to the plain solve rather than failing here; the
            # budget check below is the real gate.
            use_ransac = False
        else:
            inlier_index = np.asarray(inliers, dtype=int).reshape(-1)
            method = "SQPNP+RANSAC"
            rejected = world.shape[0] - inlier_index.size
            if rejected:
                warnings.append(
                    f"RANSAC rejected {rejected} of {world.shape[0]} points as "
                    "outliers; check those markers' measured positions"
                )

    if not use_ransac:
        ok, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points_cv,
            intrinsics.K,
            intrinsics.distortion,
            flags=cv2.SOLVEPNP_SQPNP,
        )
        if not ok:
            raise CalibrationError(
                f"{camera_name}: solvePnP failed to find any pose. Check that the "
                "world/image correspondences are in the same order and that the "
                "intrinsics belong to this camera."
            )

    if refine:
        # Levenberg-Marquardt refinement over the inliers. Typically worth a
        # few tenths of a pixel, which matters against a 1 px budget.
        rvec, tvec = cv2.solvePnPRefineLM(
            world[inlier_index].reshape(-1, 1, 3),
            image[inlier_index].reshape(-1, 1, 2),
            intrinsics.K,
            intrinsics.distortion,
            np.asarray(rvec, dtype=float).reshape(3, 1),
            np.asarray(tvec, dtype=float).reshape(3, 1),
        )
        method += "+LM"

    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
    pose = Pose(orthonormalise(rotation), np.asarray(tvec, dtype=float).reshape(3))

    inlier_fraction = float(inlier_index.size) / float(world.shape[0])
    if inlier_fraction < min_inlier_fraction:
        raise CalibrationError(
            f"{camera_name}: the accepted pose fits only {inlier_index.size} of "
            f"{world.shape[0]} points ({inlier_fraction:.0%}), below the "
            f"{min_inlier_fraction:.0%} minimum. A pose fitted to a small subset "
            "can have an excellent reprojection error over that subset and still "
            "be completely wrong, so it is rejected. Check that image corners are "
            "paired with the correct world positions.",
            reprojection_rms_px=None,
            budget_px=float(budget_px),
        )

    _check_plausible(
        pose, world, camera_name, require_above_markers=require_above_markers
    )

    # Score against the inliers -- the points the pose was actually fitted to.
    residuals = reprojection_residuals(
        pose, intrinsics, world[inlier_index], image[inlier_index]
    )
    magnitudes = np.linalg.norm(residuals, axis=1)
    rms = float(np.sqrt(np.mean(magnitudes**2)))
    worst = float(np.max(magnitudes))

    if not np.isfinite(rms) or rms > budget_px:
        worst_at = int(np.argmax(magnitudes))
        raise CalibrationError(
            f"{camera_name}: reprojection RMS {rms:.3f} px exceeds the "
            f"{budget_px:.3f} px budget (worst point {worst_at}, {worst:.3f} px). "
            "Rejecting rather than returning a bad pose. Usual causes, in order: "
            "marker corners paired with the wrong world positions; intrinsics not "
            "calibrated for this camera; a marker's measured position is wrong; "
            "the printed marker size differs from the size given to the solver.",
            reprojection_rms_px=rms,
            budget_px=float(budget_px),
        )

    return CalibrationResult(
        camera_name=camera_name,
        pose=pose,
        reprojection_rms_px=rms,
        reprojection_max_px=worst,
        n_points=int(inlier_index.size),
        residuals_px=residuals,
        budget_px=float(budget_px),
        method=method,
        inlier_fraction=inlier_fraction,
        warnings=tuple(warnings),
    )


INTRINSIC_START_FOVS_DEG = (60, 80, 100, 120, 140)
"""Horizontal fields of view the lens fit is started from; the best fit is kept."""

MIN_TILT_FOR_FOCAL_DEG = 40.0
"""A calibration with no view tilted at least this far is warned about. See :func:`solve_intrinsics`."""


@dataclass(frozen=True)
class IntrinsicsSolution:
    """A lens calibration, with the evidence for and against it."""

    intrinsics: CameraIntrinsics
    rms_px: float
    per_view_rms_px: np.ndarray
    view_tilts_deg: np.ndarray
    """How far each view's board was tilted away from facing the camera."""
    warnings: tuple[str, ...] = ()

    @property
    def n_views(self) -> int:
        return int(len(self.per_view_rms_px))


def calibrate_intrinsics(
    object_points_per_view,
    image_points_per_view,
    image_size: tuple[int, int],
    *,
    budget_px: float = DEFAULT_REPROJECTION_BUDGET_PX,
) -> tuple[CameraIntrinsics, float]:
    """:func:`solve_intrinsics`, returning just ``(intrinsics, reprojection_rms_px)``."""
    solution = solve_intrinsics(object_points_per_view, image_points_per_view, image_size, budget_px=budget_px)
    return solution.intrinsics, solution.rms_px


def solve_intrinsics(
    object_points_per_view,
    image_points_per_view,
    image_size: tuple[int, int],
    *,
    budget_px: float = DEFAULT_REPROJECTION_BUDGET_PX,
    fix_k3: bool = True,
) -> IntrinsicsSolution:
    """Solve lens intrinsics from several views of a calibration target.

    Spec §8 step 2 -- run this before any pose estimation, once per physical
    camera. ``image_size`` is ``(width, height)``. Raises
    :class:`CalibrationError` if the fit misses the budget.

    **A small reprojection error does not certify a lens calibration**, and the
    ways it fails were measured, on rendered views of a ChArUco board through
    the synthetic room's 100-degree lens:

    - *``cv2.calibrateCamera`` stops before it has finished.* With the board
      held towards the edges of a wide lens, its default 30 iterations ended at
      focal lengths 23-30% too long -- rays 9-11 degrees wrong at the edges --
      at an RMS of 0.41-0.53 px, while the true lens fitted the same views
      *better*, at 0.29-0.30 px. Given 100 iterations it did get there, in
      18 s. :func:`_fit_lens` minimises the same error to convergence in under
      two.
    - *Some starting points do lead somewhere worse.* Started from a 60- or
      140-degree guess, a few fits settled at 0.4-1.1 px with the focal length
      up to 15 degrees of ray wrong. So the fit is started from several fields
      of view (:data:`INTRINSIC_START_FOVS_DEG`) and the best fit kept, which
      was right in every case measured (edge rays within 0.3-1.6 degrees).
    - *A third radial term trades against the focal length.* With ``k3`` free,
      views tilted up to 50 degrees gave edge errors of 1.2-2.3 degrees in two
      runs of three; with it fixed at zero, 0.15-0.6. Ordinary security-camera
      lenses do not need it; fisheyes need a different model altogether.
    - *Nearly flat-on views cannot separate focal length from distance.* Only
      foreshortening does, so a calibration with no strongly tilted view is
      warned about.
    """
    object_points = [np.asarray(view, dtype=np.float32).reshape(-1, 1, 3)
                     for view in object_points_per_view]
    image_points = [np.asarray(view, dtype=np.float32).reshape(-1, 1, 2)
                    for view in image_points_per_view]

    if len(object_points) != len(image_points):
        raise CalibrationError(
            f"{len(object_points)} object-point views but {len(image_points)} image views"
        )
    if len(object_points) < 3:
        raise CalibrationError(
            f"intrinsic calibration needs at least 3 views of the target, got "
            f"{len(object_points)}. Ten to twenty, at varied angles and distances, "
            "is the usual recommendation."
        )

    width, height = (int(v) for v in image_size)
    best = None
    for fov in INTRINSIC_START_FOVS_DEG:
        fit = _fit_lens(object_points, image_points, width, height, (width / 2.0) / np.tan(np.radians(fov / 2.0)),
                        fix_k3=fix_k3)
        if fit is not None and (best is None or fit[0] < best[0]):
            best = fit
    if best is None:
        raise CalibrationError("intrinsic calibration did not converge from any starting point")
    rms, camera_matrix, distortion, rotations, per_view = best

    if not np.isfinite(rms) or rms > budget_px:
        raise CalibrationError(
            f"intrinsic calibration RMS {rms:.3f} px exceeds the {budget_px:.3f} px "
            "budget. Usually too few views, all from similar angles, or a target "
            "whose printed square size does not match the size given to the solver.",
            reprojection_rms_px=float(rms),
            budget_px=float(budget_px),
        )

    intrinsics = CameraIntrinsics(
        fx=float(camera_matrix[0, 0]),
        fy=float(camera_matrix[1, 1]),
        cx=float(camera_matrix[0, 2]),
        cy=float(camera_matrix[1, 2]),
        width=width,
        height=height,
        distortion=np.asarray(distortion, dtype=float).reshape(-1)[:5],
    )
    tilts = np.array([np.degrees(np.arccos(min(1.0, abs(cv2.Rodrigues(r)[0][2, 2])))) for r in rotations])
    warnings = []
    if len(object_points) < 10:
        warnings.append(f"only {len(object_points)} views; ten to twenty is the usual recommendation")
    if tilts.max() < MIN_TILT_FOR_FOCAL_DEG:
        warnings.append(
            f"no view tilts the board more than {tilts.max():.0f} degrees; without strongly tilted views "
            "focal length and distance cannot be told apart. Add views tilted "
            f"{MIN_TILT_FOR_FOCAL_DEG:.0f} degrees or more, in different directions"
        )
    aspect = abs(intrinsics.fx / intrinsics.fy - 1.0)
    if aspect > 0.03:
        warnings.append(f"fx and fy differ by {aspect:.1%}; camera pixels are square, so the views are "
                        "probably too few or too alike")
    off_centre = max(abs(intrinsics.cx - (width - 1) / 2.0) / width,
                     abs(intrinsics.cy - (height - 1) / 2.0) / height)
    if off_centre > 0.08:
        warnings.append(f"the principal point is {off_centre:.0%} of the picture from its centre; "
                        "unusual for a fixed lens, and usually a sign of poor views")
    return IntrinsicsSolution(intrinsics, float(rms), np.asarray(per_view, dtype=float).reshape(-1), tilts,
                              tuple(warnings))


def _fit_lens(object_points, image_points, width: int, height: int, focal: float, *, fix_k3: bool):
    """One Levenberg-Marquardt fit of lens and board poses, started from ``focal``.

    Minimises the same reprojection error as ``cv2.calibrateCamera``, but with
    the exact derivatives ``cv2.projectPoints`` returns and a convergence test
    rather than OpenCV's cap of 30 iterations -- which, measured, stopped fits
    started from different places at different wrong answers, and at 100
    iterations took 18 s for twenty views where this takes under two.

    Returns ``(rms, camera_matrix, distortion, rotations, per_view_rms)`` or
    ``None`` if it could not start.
    """
    from scipy.optimize import least_squares

    n_lens = 8 if fix_k3 else 9  # fx fy cx cy k1 k2 p1 p2 [k3]
    start_matrix = np.array([[focal, 0.0, (width - 1) / 2.0], [0.0, focal, (height - 1) / 2.0], [0.0, 0.0, 1.0]])
    poses = []
    for obj, img in zip(object_points, image_points):
        try:
            ok, rotation, translation = cv2.solvePnP(obj, img, start_matrix, None, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            ok = False
        if not ok:
            ok, rotation, translation = cv2.solvePnP(obj, img, start_matrix, None)
        if not ok:
            return None
        poses.append(np.r_[rotation.ravel(), translation.ravel()])
    x0 = np.r_[focal, focal, (width - 1) / 2.0, (height - 1) / 2.0, np.zeros(n_lens - 4), np.concatenate(poses)]
    offsets = np.cumsum([0] + [2 * len(obj) for obj in object_points])
    last: dict = {}

    def unpack(x):
        matrix = np.array([[x[0], 0.0, x[2]], [0.0, x[1], x[3]], [0.0, 0.0, 1.0]])
        distortion = np.zeros(5)
        distortion[: n_lens - 4] = x[4:n_lens]
        return matrix, distortion

    def evaluate(x):
        if last.get("x") is not None and np.array_equal(last["x"], x):
            return last["residual"], last["jacobian"]
        matrix, distortion = unpack(x)
        residual = np.empty(offsets[-1])
        jacobian = np.zeros((offsets[-1], x.size))
        for n, (obj, img) in enumerate(zip(object_points, image_points)):
            pose = x[n_lens + 6 * n: n_lens + 6 * n + 6]
            projected, derivatives = cv2.projectPoints(obj, pose[:3], pose[3:], matrix, distortion)
            rows = slice(offsets[n], offsets[n + 1])
            residual[rows] = (projected - img).ravel()
            # projectPoints' derivative columns: rotation(3) translation(3) f(2) c(2) k1 k2 p1 p2 k3
            jacobian[rows, n_lens + 6 * n: n_lens + 6 * n + 6] = derivatives[:, 0:6]
            jacobian[rows, 0:4] = derivatives[:, 6:10]
            jacobian[rows, 4:n_lens] = derivatives[:, 10:10 + n_lens - 4]
        last.update(x=x.copy(), residual=residual, jacobian=jacobian)
        return residual, jacobian

    try:
        result = least_squares(lambda x: evaluate(x)[0], x0, jac=lambda x: evaluate(x)[1], method="lm",
                               x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=2000)
    except (ValueError, np.linalg.LinAlgError):
        return None
    squared = np.sum(result.fun.reshape(-1, 2) ** 2, axis=1)
    if not np.all(np.isfinite(squared)):
        return None
    matrix, distortion = unpack(result.x)
    rotations = [result.x[n_lens + 6 * n: n_lens + 6 * n + 3] for n in range(len(object_points))]
    per_view = [float(np.sqrt(np.mean(squared[offsets[n] // 2: offsets[n + 1] // 2])))
                for n in range(len(object_points))]
    return float(np.sqrt(np.mean(squared))), matrix, distortion, rotations, per_view


# -- marker geometry ------------------------------------------------------


DEFAULT_DRIFT_BUDGET_PX = 3.0
"""Movement of a permanent marker, in pixels, that means a camera has shifted.

Measured on rendered images of the synthetic room, two cameras (cam_se and
cam_ne), three noise seeds each. An undisturbed camera reads its permanent
marker back 0.4-0.55 px from where calibration put it; yawed by 0.25 degrees,
2.0-2.5 px; by 0.5 degrees, 4.4-5.4 px; by 1 degree, 8.9-9.7 px. So 3 px
catches a knock of half a degree or more, and misses knocks under about 0.3
degrees, which cost around a centimetre. (Re-measured after the renderer was
found to place textures half a texel off; before that the figures read
0.3-0.4, 2.4-2.9, 5.4 and 10-11 px, and the conclusion was the same.) See :func:`calibration_drift_px` for why the check is needed.
"""


def calibration_drift_px(camera: Camera, marker_corners_world, detected_corners_px) -> float:
    """How far a permanent marker has moved from where this camera expects it.

    The failure this exists to catch is silent, and measured to be serious. A
    camera knocked by one degree after calibration -- a duster, a door, a
    settling bracket -- puts triangulated positions off by about 5 cm. The rays
    from different cameras then disagree by only about 2.6 cm, well inside the
    tracker's 5 cm merge gate, so nothing downstream notices: the system goes on
    reporting confident, wrong coordinates.

    The permanent origin marker that spec §8 leaves on the wall makes the
    problem easy to see. Projected through the calibrated camera, its corners
    have a fixed expected position; the same one-degree knock moves them by
    9-10 px, some twenty times the 0.4-0.55 px of an undisturbed camera. Checking it every
    few minutes turns an invisible drift into an alarm. It only works for
    cameras that can see a permanent marker, so an installation should give
    every camera one.

    Returns the RMS distance between expected and detected corners, in pixels.
    """
    expected, in_front = camera.project(np.asarray(marker_corners_world, dtype=float).reshape(-1, 3))
    if not np.all(in_front):
        raise CalibrationError(
            f"{camera.name}: the permanent marker is behind the camera as calibrated -- "
            "the camera has moved far enough that it must be recalibrated"
        )
    detected = np.asarray(detected_corners_px, dtype=float).reshape(-1, 2)
    if detected.shape != expected.shape:
        raise ValueError(f"expected {expected.shape[0]} detected corners, got {detected.shape[0]}")
    return float(np.sqrt(np.mean(np.sum((expected - detected) ** 2, axis=1))))


def marker_corner_points(
    centre_xy,
    size_m: float,
    *,
    height_m: float = 0.0,
    yaw_deg: float = 0.0,
) -> np.ndarray:
    """World coordinates of a flat marker's 4 corners, in ArUco order.

    ArUco returns corners clockwise from the top-left **as printed** (TL, TR, BR,
    BL). For a
    marker lying face-up on the floor with zero yaw, that is the order used
    here: (-x, +y), (+x, +y), (+x, -y), (-x, -y) about the centre.

    ``size_m`` is the side length of the black square, measured on the actual
    printout. Spec §8 step 1 is blunt about this: a size error scales every
    distance in the system, so measure the print rather than trusting what was
    sent to the printer.
    """
    if size_m <= 0:
        raise ValueError(f"marker size must be positive, got {size_m}")
    half = float(size_m) / 2.0
    local = np.array(
        [
            [-half, +half],
            [+half, +half],
            [+half, -half],
            [-half, -half],
        ]
    )
    angle = np.radians(float(yaw_deg))
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    rotated = local @ rotation.T
    centre = np.asarray(centre_xy, dtype=float).reshape(2)
    corners = np.zeros((4, 3))
    corners[:, :2] = rotated + centre
    corners[:, 2] = float(height_m)
    return corners


@dataclass(frozen=True)
class MarkerLayout:
    """Where the calibration markers were physically placed.

    ``origin_marker_id`` is the permanent marker of spec §8 step 5: the one
    that stays on the wall after the others are lifted, and that defines the
    world origin so the item database survives a re-calibration. Every other
    marker position is measured relative to it.
    """

    marker_size_m: float
    placements: dict[int, dict] = field(default_factory=dict)
    """marker id -> ``{"centre_xy": (x, y), "height_m": z, "yaw_deg": a}``."""
    origin_marker_id: int | None = None

    def __post_init__(self) -> None:
        if self.marker_size_m <= 0:
            raise ValueError(f"marker_size_m must be positive, got {self.marker_size_m}")
        if self.origin_marker_id is not None and self.origin_marker_id not in self.placements:
            raise ValueError(
                f"origin_marker_id {self.origin_marker_id} is not among the placed "
                f"markers {sorted(self.placements)}"
            )

    def corners_world(self, marker_id: int) -> np.ndarray:
        """The (4, 3) world corners of one placed marker."""
        if marker_id not in self.placements:
            raise KeyError(
                f"marker {marker_id} is not in the layout; have {sorted(self.placements)}"
            )
        placement = self.placements[marker_id]
        return marker_corner_points(
            placement["centre_xy"],
            self.marker_size_m,
            height_m=float(placement.get("height_m", 0.0)),
            yaw_deg=float(placement.get("yaw_deg", 0.0)),
        )

    def correspondences(self, detections: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Pair detected marker corners with their measured world positions.

        ``detections`` maps marker id -> (4, 2) image corners, which is what
        ``cv2.aruco.ArucoDetector.detectMarkers`` produces. Markers that are
        detected but not in the layout are ignored: an unplaced marker in
        shot is a stray, not a measurement.
        """
        world_points: list[np.ndarray] = []
        image_points: list[np.ndarray] = []
        for marker_id, corners in sorted(detections.items()):
            if marker_id not in self.placements:
                continue
            world_points.append(self.corners_world(marker_id))
            image_points.append(np.asarray(corners, dtype=float).reshape(4, 2))
        if not world_points:
            raise CalibrationError(
                f"none of the detected markers {sorted(detections)} appear in the "
                f"layout {sorted(self.placements)}. Either the wrong ArUco "
                "dictionary was used, or the layout file does not describe this room."
            )
        return np.vstack(world_points), np.vstack(image_points)

    def to_dict(self) -> dict:
        return {
            "marker_size_m": self.marker_size_m,
            "origin_marker_id": self.origin_marker_id,
            "placements": {
                str(marker_id): {
                    "centre_xy": [float(v) for v in placement["centre_xy"]],
                    "height_m": float(placement.get("height_m", 0.0)),
                    "yaw_deg": float(placement.get("yaw_deg", 0.0)),
                }
                for marker_id, placement in self.placements.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MarkerLayout":
        return cls(
            marker_size_m=float(data["marker_size_m"]),
            placements={
                int(marker_id): {
                    "centre_xy": tuple(placement["centre_xy"]),
                    "height_m": float(placement.get("height_m", 0.0)),
                    "yaw_deg": float(placement.get("yaw_deg", 0.0)),
                }
                for marker_id, placement in data["placements"].items()
            },
            origin_marker_id=(
                int(data["origin_marker_id"])
                if data.get("origin_marker_id") is not None
                else None
            ),
        )
