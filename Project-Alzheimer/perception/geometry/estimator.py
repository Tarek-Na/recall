"""The one entry point the rest of the system calls: observations -> a position.

Spec §5 requires that multi-camera estimation is "the default rather than a
fallback", and this module is where that policy lives. Tracking and storage
never choose between triangulation and surface intersection themselves; they
hand over whatever observations they have and get back a
:class:`PositionFix` that says which method was used and how much to trust it.

Policy, in order:

1. **Two or more cameras saw it** -> triangulate. No height assumption, so the
   systematic error described in :mod:`perception.geometry.surfaces` does not
   arise at all.
2. **Triangulation was refused** (rays too close to parallel, or the point
   came out behind a camera) -> fall back to a single view, using the camera
   with the steepest viewing ray, because the support-plane error scales as
   ``1 / tan(elevation)``.
3. **Only one camera saw it** -> single view against the room's surface model.
4. **Nothing worked** -> raise. Spec §1: "I don't know where it is" must be a
   first-class answer, and a raise is how that travels up from here.

The fix carries ``surface_name`` in both paths, but it means different things
and the difference is recorded in ``method``: in the single-view path the
surface was *assumed* and the position depends on it entirely; in the
multi-view path the surface is merely the one nearest the independently
triangulated height, which is a cross-check and a way to say "on the kitchen
counter" rather than a load-bearing assumption.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import Camera
from .errors import DegenerateGeometryError, GeometryError
from .surfaces import (
    DEFAULT_MIN_ELEVATION_DEG,
    SupportSurface,
    SurfaceModel,
    resolve_pixel,
)
from .triangulation import DEFAULT_MIN_RAY_ANGLE_DEG, triangulate_observations

# How close a triangulated height must be to a surface to be called "on" it.
# Generous enough to cover a mug's height and calibration slop, tight enough
# that a table at 0.75 m and a floor at 0 m are never confused.
SURFACE_SNAP_TOLERANCE_M = 0.20

# How far outside every modelled surface's footprint a triangulated point may
# lie before it is refused as impossible. The surfaces' extents are the room.
ROOM_FOOTPRINT_MARGIN_M = 0.5

METHOD_MULTI_VIEW = "multi_view"
METHOD_SINGLE_VIEW = "single_view"


@dataclass(frozen=True)
class PositionFix:
    """A position estimate with everything storage §6 needs recorded about it.

    Spec §6: "which item, where, when, how confident, which cameras
    contributed, and which surface the estimate relied on (if any)". The item
    and the time belong to the layers above; this type carries the rest.
    """

    point_world: np.ndarray
    confidence: float
    method: str
    camera_names: tuple[str, ...]
    surface_name: str | None = None
    surface_assumed: bool = False
    """True if the position *depends* on the surface being right (single view).

    False when the surface is only a label attached to an independently
    triangulated height. The distinction matters when reading a stored record
    back: a single-view fix inherits every risk in §5's support-plane problem,
    a multi-view fix does not.
    """
    quality: dict = field(default_factory=dict)
    """Method-specific diagnostics, for the report and for debugging."""

    def __post_init__(self) -> None:
        point = np.asarray(self.point_world, dtype=float).reshape(3)
        point.flags.writeable = False
        object.__setattr__(self, "point_world", point)
        object.__setattr__(self, "confidence", float(np.clip(self.confidence, 0.0, 1.0)))
        object.__setattr__(self, "camera_names", tuple(self.camera_names))

    @property
    def n_cameras(self) -> int:
        return len(self.camera_names)

    @property
    def xy(self) -> np.ndarray:
        """Just the floor-plane position, which is what the robot navigates on."""
        return self.point_world[:2]

    def describe(self) -> str:
        """A human-readable line, in the register the spec asks answers to use."""
        where = (
            f"on the {self.surface_name}"
            if self.surface_name
            else f"at height {self.point_world[2]:.2f} m"
        )
        return (
            f"{where}, at ({self.point_world[0]:.2f}, {self.point_world[1]:.2f}) m "
            f"[{self.method} from {', '.join(self.camera_names)}], "
            f"confidence {self.confidence:.2f}"
        )


def nearest_surface(
    point_world,
    surface_model: SurfaceModel,
    *,
    tolerance_m: float = SURFACE_SNAP_TOLERANCE_M,
) -> SupportSurface | None:
    """Which surface a known 3D point appears to be resting on, if any.

    Used only to *label* a triangulated position. Returns ``None`` when the
    point is not close above any modelled surface -- an object being carried,
    or a surface missing from the configuration. Returning ``None`` is correct
    and useful there; snapping to the nearest surface regardless would invent
    a fact.
    """
    point = np.asarray(point_world, dtype=float).reshape(3)
    best: SupportSurface | None = None
    best_gap = float("inf")
    for surface in surface_model:
        if not surface.contains_xy(point):
            continue
        gap = point[2] - surface.height_m
        # Objects sit on top of surfaces. A little below allows for noise;
        # far below means the point is under the table, not on it.
        if -tolerance_m * 0.5 <= gap <= tolerance_m and gap < best_gap:
            best, best_gap = surface, gap
    return best


@dataclass
class PositionEstimator:
    """Turns per-camera pixel observations into a single world position.

    Holds the calibrated cameras and the room's surface model, so callers pass
    observations by camera name and never touch the geometry directly.
    """

    cameras: dict[str, Camera]
    surface_model: SurfaceModel
    pixel_noise_px: float = 2.0
    min_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG
    min_ray_angle_deg: float = DEFAULT_MIN_RAY_ANGLE_DEG
    surface_tolerance_m: float = SURFACE_SNAP_TOLERANCE_M

    def __post_init__(self) -> None:
        if not isinstance(self.cameras, dict):
            self.cameras = {camera.name: camera for camera in self.cameras}
        if not self.cameras:
            raise ValueError("PositionEstimator needs at least one calibrated camera")

    @property
    def camera_names(self) -> tuple[str, ...]:
        return tuple(self.cameras)

    def _resolve_camera(self, camera_or_name) -> Camera:
        if isinstance(camera_or_name, Camera):
            return camera_or_name
        try:
            return self.cameras[camera_or_name]
        except KeyError:
            raise KeyError(
                f"no calibrated camera named {camera_or_name!r}; "
                f"have {sorted(self.cameras)}"
            ) from None

    def estimate(self, observations) -> PositionFix:
        """Fuse observations of one object into a position.

        ``observations`` is an iterable of ``(camera_or_name, pixel)`` pairs,
        all of the *same* physical object at the *same* instant. Associating
        observations across cameras is the tracker's job, not this one's --
        feeding in two different objects produces a confident answer somewhere
        between them, which is exactly the failure this system must not make.

        Raises :class:`GeometryError` if no method produced a usable position.
        """
        pairs = [(self._resolve_camera(camera), np.asarray(pixel, dtype=float).reshape(2))
                 for camera, pixel in observations]
        if not pairs:
            raise ValueError("estimate() needs at least one observation")

        failures: list[str] = []

        if len(pairs) >= 2:
            try:
                return self._multi_view_fix(pairs)
            except (DegenerateGeometryError, ValueError) as error:
                failures.append(f"multi-view: {error}")

        # Single view, from the camera best placed for a surface intersection.
        ordered = sorted(pairs, key=lambda pair: -abs(pair[0].pixel_to_ray(pair[1]).elevation_deg))
        for camera, pixel in ordered:
            try:
                return self._single_view_fix(camera, pixel, degraded=len(pairs) > 1)
            except GeometryError as error:
                failures.append(f"single-view from {camera.name}: {error}")

        raise DegenerateGeometryError(
            "no usable position from "
            f"{len(pairs)} observation(s) [{', '.join(c.name for c, _ in pairs)}]. "
            + " | ".join(failures)
        )

    def _multi_view_fix(self, pairs) -> PositionFix:
        estimate = triangulate_observations(
            pairs, min_ray_angle_deg=self.min_ray_angle_deg
        )
        self._check_inside_room(estimate.point_world, pairs)
        surface = nearest_surface(
            estimate.point_world, self.surface_model, tolerance_m=self.surface_tolerance_m
        )
        return PositionFix(
            point_world=estimate.point_world,
            confidence=estimate.confidence,
            method=METHOD_MULTI_VIEW,
            camera_names=estimate.camera_names,
            surface_name=surface.name if surface else None,
            surface_assumed=False,
            quality={
                "ray_rms_distance_m": estimate.ray_rms_distance_m,
                "ray_max_distance_m": estimate.ray_max_distance_m,
                "max_pairwise_angle_deg": estimate.max_pairwise_angle_deg,
                "condition_number": estimate.condition_number,
                "reprojection_rms_px": estimate.reprojection_rms_px,
                "n_cameras": estimate.n_cameras,
            },
        )

    def _check_inside_room(self, point, pairs) -> None:
        """Refuse a triangulated point no object could occupy.

        The single-view path cannot produce one: it only ever lands on a
        modelled surface. Triangulation can, and when the rays close up tidily
        under the floor or outside the house, the rays were not of one object
        -- two different objects paired up, or a camera whose calibration has
        gone stale. Reporting that point would be the confident wrong answer;
        refusing it lets the estimator fall back to a single view, whose risks
        are at least recorded.
        """
        names = ", ".join(camera.name for camera, _ in pairs)
        floor = min(surface.height_m for surface in self.surface_model)
        if point[2] < floor - self.surface_tolerance_m:
            raise DegenerateGeometryError(
                f"rays from [{names}] meet {floor - point[2]:.2f} m below the floor; "
                "they cannot be of one object"
            )
        margin = ROOM_FOOTPRINT_MARGIN_M
        inside = any(
            surface.x_bounds[0] - margin <= point[0] <= surface.x_bounds[1] + margin
            and surface.y_bounds[0] - margin <= point[1] <= surface.y_bounds[1] + margin
            for surface in self.surface_model
        )
        if not inside:
            raise DegenerateGeometryError(
                f"rays from [{names}] meet at ({point[0]:.2f}, {point[1]:.2f}) m, outside every "
                "modelled surface; they cannot be of one object in this room"
            )

    def _single_view_fix(self, camera: Camera, pixel, *, degraded: bool = False) -> PositionFix:
        estimate = resolve_pixel(
            camera,
            pixel,
            self.surface_model,
            pixel_noise_px=self.pixel_noise_px,
            min_elevation_deg=self.min_elevation_deg,
        )
        return PositionFix(
            point_world=estimate.point_world,
            confidence=estimate.confidence,
            method=METHOD_SINGLE_VIEW,
            camera_names=(camera.name,),
            surface_name=estimate.surface.name,
            surface_assumed=True,
            quality={
                "surface_agreement": estimate.surface_agreement,
                "jitter_spread_m": estimate.jitter_spread_m,
                "ambiguity_spread_m": estimate.ambiguity_spread_m,
                "ray_elevation_deg": estimate.ray.elevation_deg,
                "alternative_surfaces": [
                    hit.surface.name for hit in estimate.alternatives
                ],
                # True when several cameras saw the object but triangulation
                # was refused, so the caller knows this is a degraded answer
                # rather than the best available in principle.
                "fell_back_from_multi_view": bool(degraded),
            },
        )

    def coverage_at(self, point_world) -> tuple[str, ...]:
        """Which configured cameras can see a given world point.

        Field of view only -- furniture occlusion is not modelled. Useful for
        planning camera placement: anywhere this returns fewer than two names
        is somewhere the system is forced onto the single-view path and its
        support-plane error.
        """
        point = np.asarray(point_world, dtype=float).reshape(3)
        return tuple(name for name, camera in self.cameras.items() if camera.sees(point))
