"""Horizontal support surfaces, and resolving one camera's ray against them.

This module is the spec's §5 "support-plane problem", which it calls the most
important thing in the document.

The problem
-----------
One camera cannot recover depth. Every point along a viewing ray projects to
the same pixel. To get a 3D position from a single view you must assume the
object rests on a known horizontal surface and intersect the ray with it.

If the assumed height is wrong, the horizontal error is large and
**systematic** -- not noise that averages away. An object on a 0.75 m table
assumed to be on the floor lands roughly ``0.75 / tan(theta)`` metres from its
true position, where ``theta`` is the ray's elevation angle. For an obliquely
mounted corner camera that is comfortably over a metre: the difference between
the right table and the wrong room.

What this module does about it
------------------------------
1. Models the room's real horizontal surfaces -- floor, tables, counters --
   with heights and extents, so an observation can be resolved against the
   most plausible one instead of being dumped on the floor by default.

2. Picks the **nearest** valid intersection along the ray. That is a physical
   argument, not a heuristic: if the ray meets the table top within the
   table's extent, the table is opaque, so the floor point behind it is not
   what the camera is looking at.

3. Makes the resulting ambiguity **visible in the confidence** rather than
   hiding it. The honest statement of the problem is not "which surface is
   it on" but "how sure can I be" -- and near a table edge, where a couple of
   pixels of detection noise flips the answer between a table top and the
   floor 1.5 m away, the correct output is a low confidence, not a coin flip
   reported as fact.

   :func:`resolve_pixel` measures that directly: it jitters the pixel by the
   detector's own noise level and counts how often the answer changes. No
   tuning constants pretending to be physics -- if the observation is robust
   to realistic noise, it scores high; if it is balanced on a table edge, it
   scores low.

The real fix is still a second camera. See
:mod:`perception.geometry.triangulation`, which needs no height assumption at
all, and spec §5's instruction that multi-camera estimation is the default
path rather than a fallback.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .camera import Camera, Ray
from .errors import DegenerateGeometryError, OutOfBoundsError

# Below this elevation a ray is treated as grazing and refused. At 8 degrees
# the support-plane error multiplier 1/tan(theta) is already ~7.1, so a 10 cm
# height error becomes a 71 cm horizontal error. Refusing is more useful than
# reporting that. Corner cameras at ~2.6 m still clear this comfortably across
# a 5x4 m room (the far floor corner sits at roughly 17 degrees).
DEFAULT_MIN_ELEVATION_DEG = 8.0

# Distance at which spread from pixel noise has halved the confidence. Set to
# the scale at which a wrong answer starts to matter to the person: a quarter
# of a metre is "the other end of the counter", still the right piece of
# furniture.
CONFIDENCE_SPREAD_SCALE_M = 0.25


@dataclass(frozen=True)
class SupportSurface:
    """A horizontal surface objects can rest on: floor, table, counter, shelf.

    Extents are axis-aligned in the world frame, which is a deliberate
    simplification: a rectangle slightly larger than the real furniture is
    both easy to measure with a tape and safe, because an over-large extent
    shows up as ambiguity rather than as a confident wrong answer.
    """

    name: str
    height_m: float
    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]

    def __post_init__(self) -> None:
        for label, bounds in (("x_bounds", self.x_bounds), ("y_bounds", self.y_bounds)):
            low, high = (float(bounds[0]), float(bounds[1]))
            if not np.isfinite(low) or not np.isfinite(high):
                raise ValueError(f"{self.name}: {label} must be finite, got {bounds}")
            if high <= low:
                raise ValueError(f"{self.name}: {label} must be increasing, got {bounds}")
            object.__setattr__(self, label, (low, high))
        object.__setattr__(self, "height_m", float(self.height_m))

    def contains_xy(self, point_world) -> bool:
        """True if a world point's x/y lie inside this surface's extent."""
        point = np.asarray(point_world, dtype=float).reshape(-1)
        return bool(
            self.x_bounds[0] <= point[0] <= self.x_bounds[1]
            and self.y_bounds[0] <= point[1] <= self.y_bounds[1]
        )

    def distance_to_edge_m(self, point_world) -> float:
        """How far inside the extent a point is. Negative if outside.

        A small value means a few pixels of noise could push the observation
        off this surface entirely, which is precisely the ambiguous case.
        """
        point = np.asarray(point_world, dtype=float).reshape(-1)
        return float(
            min(
                point[0] - self.x_bounds[0],
                self.x_bounds[1] - point[0],
                point[1] - self.y_bounds[0],
                self.y_bounds[1] - point[1],
            )
        )

    @property
    def area_m2(self) -> float:
        return float(
            (self.x_bounds[1] - self.x_bounds[0]) * (self.y_bounds[1] - self.y_bounds[0])
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "height_m": self.height_m,
            "x_bounds": list(self.x_bounds),
            "y_bounds": list(self.y_bounds),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SupportSurface":
        return cls(
            name=str(data["name"]),
            height_m=float(data["height_m"]),
            x_bounds=tuple(data["x_bounds"]),
            y_bounds=tuple(data["y_bounds"]),
        )


@dataclass(frozen=True)
class SurfaceHit:
    """One surface a ray could plausibly have come from."""

    surface: SupportSurface
    point_world: np.ndarray
    distance_m: float
    """Distance along the ray from the camera to the hit, in metres."""
    margin_m: float
    """Distance from the hit to the nearest edge of the surface."""

    def __post_init__(self) -> None:
        point = np.asarray(self.point_world, dtype=float).reshape(3)
        point.flags.writeable = False
        object.__setattr__(self, "point_world", point)


@dataclass(frozen=True)
class SingleViewEstimate:
    """A position from one camera, with the honesty attached.

    ``confidence`` folds together how reliably the surface choice survives
    detector noise and how tightly the position is pinned given that choice.
    ``alternatives`` lists the other surfaces that could explain the same
    pixel, so a caller can say "on the table, or possibly the floor beside it"
    rather than picking one silently.
    """

    point_world: np.ndarray
    surface: SupportSurface
    ray: Ray
    confidence: float
    surface_agreement: float
    """Fraction of noise-perturbed observations that chose the same surface."""
    jitter_spread_m: float
    """Positional scatter from pixel noise, given the chosen surface."""
    ambiguity_spread_m: float
    """Distance to where the observation would land on the runner-up surface.

    This is the spec's headline number: the error incurred when the supporting
    surface is misidentified. Zero when only one surface is plausible.
    """
    alternatives: tuple[SurfaceHit, ...] = ()

    def __post_init__(self) -> None:
        point = np.asarray(self.point_world, dtype=float).reshape(3)
        point.flags.writeable = False
        object.__setattr__(self, "point_world", point)

    @property
    def is_ambiguous(self) -> bool:
        """True when more than one surface plausibly explains the observation."""
        return bool(self.alternatives) and self.surface_agreement < 0.95

    def describe(self) -> str:
        """A one-line human summary, in the register the spec asks for."""
        text = (
            f"on the {self.surface.name} at "
            f"({self.point_world[0]:.2f}, {self.point_world[1]:.2f}) m, "
            f"confidence {self.confidence:.2f}"
        )
        if self.is_ambiguous:
            others = ", ".join(hit.surface.name for hit in self.alternatives)
            text += f" (could also be: {others})"
        return text


@dataclass(frozen=True)
class SurfaceModel:
    """Every horizontal surface in the room, as configured.

    Order does not matter; resolution is by distance along the ray.
    """

    surfaces: tuple[SupportSurface, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        surfaces = tuple(self.surfaces)
        if not surfaces:
            raise ValueError("SurfaceModel needs at least one surface (the floor)")
        names = [surface.name for surface in surfaces]
        duplicates = [name for name, count in Counter(names).items() if count > 1]
        if duplicates:
            raise ValueError(f"duplicate surface names: {duplicates}")
        object.__setattr__(self, "surfaces", surfaces)

    def __iter__(self):
        return iter(self.surfaces)

    def __len__(self) -> int:
        return len(self.surfaces)

    def __getitem__(self, name: str) -> SupportSurface:
        for surface in self.surfaces:
            if surface.name == name:
                return surface
        raise KeyError(f"no surface named {name!r}; have {[s.name for s in self.surfaces]}")

    def to_dict(self) -> dict:
        return {"surfaces": [surface.to_dict() for surface in self.surfaces]}

    @classmethod
    def from_dict(cls, data: dict) -> "SurfaceModel":
        return cls(tuple(SupportSurface.from_dict(item) for item in data["surfaces"]))

    @classmethod
    def floor_only(cls, x_bounds=(-50.0, 50.0), y_bounds=(-50.0, 50.0)) -> "SurfaceModel":
        """A room modelled as nothing but floor.

        The naive baseline. Useful for measuring what surface modelling buys,
        which is one of the figures spec §9 asks the report to contain.
        """
        return cls((SupportSurface("floor", 0.0, x_bounds, y_bounds),))


# -- ray/plane intersection ----------------------------------------------


def intersect_ray_with_plane(
    ray: Ray,
    height_m: float,
    *,
    min_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
) -> tuple[np.ndarray, float]:
    """Intersect a world-frame ray with the horizontal plane ``z = height_m``.

    Returns ``(point_world, distance_along_ray_m)``.

    Raises :class:`DegenerateGeometryError` when the ray is too close to
    parallel with the plane, or when the intersection lies behind the camera.
    Spec §5 requires these to raise rather than return a plausible-looking
    number, because a grazing intersection produces a finite, ordinary-looking
    coordinate that can be metres from the truth.
    """
    direction_z = float(ray.direction[2])
    elevation = abs(ray.elevation_deg)

    if elevation < min_elevation_deg:
        raise DegenerateGeometryError(
            f"ray from {ray.camera_name or 'camera'} meets the plane at z={height_m:.3f} m "
            f"at {elevation:.2f} deg elevation, below the {min_elevation_deg:.2f} deg limit. "
            f"A height error would be amplified {1.0 / max(np.tan(np.radians(max(elevation, 1e-6))), 1e-9):.1f}x "
            "horizontally, so no position is reported."
        )

    distance = (float(height_m) - float(ray.origin[2])) / direction_z

    if distance <= 0.0:
        raise DegenerateGeometryError(
            f"the plane at z={height_m:.3f} m lies behind camera "
            f"{ray.camera_name or '?'} along this ray (t={distance:.3f} m). "
            "The camera cannot be seeing anything there."
        )

    return ray.point_at(distance), distance


def intersect_ray_with_surface(
    ray: Ray,
    surface: SupportSurface,
    *,
    min_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
) -> SurfaceHit:
    """Intersect a ray with one bounded surface.

    Raises :class:`OutOfBoundsError` if the ray meets the surface's plane
    outside the surface's extent -- the arithmetic worked, but the answer is
    off the edge of the table.
    """
    point, distance = intersect_ray_with_plane(
        ray, surface.height_m, min_elevation_deg=min_elevation_deg
    )
    margin = surface.distance_to_edge_m(point)
    if margin < 0.0:
        raise OutOfBoundsError(
            f"ray meets the plane of {surface.name!r} at "
            f"({point[0]:.2f}, {point[1]:.2f}) m, which is {-margin:.2f} m "
            "outside its extent"
        )
    return SurfaceHit(surface=surface, point_world=point, distance_m=distance, margin_m=margin)


def candidate_hits(
    ray: Ray,
    surface_model: SurfaceModel,
    *,
    min_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
) -> list[SurfaceHit]:
    """Every surface this ray could have come from, nearest first.

    The nearest hit is the physically correct choice for an opaque surface:
    anything further along the ray is behind it and cannot be seen. Returning
    the rest as well is what lets the caller quantify the ambiguity instead of
    discarding it.
    """
    hits: list[SurfaceHit] = []
    for surface in surface_model:
        try:
            hits.append(
                intersect_ray_with_surface(
                    ray, surface, min_elevation_deg=min_elevation_deg
                )
            )
        except OutOfBoundsError:
            continue  # the ray misses this piece of furniture entirely
        except DegenerateGeometryError:
            # Grazing or behind-camera for this plane. Other surfaces at other
            # heights may still be fine, so keep going rather than failing the
            # whole resolution.
            continue
    hits.sort(key=lambda hit: hit.distance_m)
    return hits


# -- the full single-view estimate ---------------------------------------


def _confidence_from(surface_agreement: float, jitter_spread_m: float) -> float:
    """Fold surface stability and positional scatter into one [0, 1] number.

    Both factors have to be good. A rock-solid surface choice pinned only to
    within a metre is not a useful answer, and neither is a tight position on
    a surface chosen by a coin flip.
    """
    spread_factor = 1.0 / (1.0 + (jitter_spread_m / CONFIDENCE_SPREAD_SCALE_M) ** 2)
    return float(np.clip(surface_agreement * spread_factor, 0.0, 1.0))


def resolve_pixel(
    camera: Camera,
    pixel,
    surface_model: SurfaceModel,
    *,
    pixel_noise_px: float = 2.0,
    samples: int = 64,
    min_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
    rng: np.random.Generator | None = None,
) -> SingleViewEstimate:
    """Resolve one camera's pixel observation to a world position.

    The estimate comes from the nearest surface the viewing ray meets. Its
    confidence comes from re-resolving the pixel under ``pixel_noise_px`` of
    simulated detector noise and measuring two things:

    * how often that noise changes which surface wins (``surface_agreement``),
    * how far the position moves when it does not (``jitter_spread_m``).

    An observation in the middle of a table is unaffected by a couple of
    pixels and scores near 1.0. An observation on a table edge, where the
    alternative is the floor 1.5 m away, scores low -- which is the honest
    answer, and the one that stops the robot leading someone to the wrong
    side of the room.

    Raises :class:`DegenerateGeometryError` if no surface in the model can
    explain the pixel at all.
    """
    if pixel_noise_px < 0.0:
        raise ValueError(f"pixel_noise_px must be >= 0, got {pixel_noise_px}")
    if samples < 1:
        raise ValueError(f"samples must be >= 1, got {samples}")

    ray = camera.pixel_to_ray(pixel)
    hits = candidate_hits(ray, surface_model, min_elevation_deg=min_elevation_deg)
    if not hits:
        raise DegenerateGeometryError(
            f"no surface in the model explains pixel {tuple(np.ravel(pixel))} from "
            f"camera {camera.name!r}: the ray is either grazing every surface, "
            "pointing away from all of them, or landing beyond every extent. "
            f"Ray elevation {ray.elevation_deg:.1f} deg."
        )

    chosen = hits[0]
    alternatives = tuple(hits[1:])

    # Probe the neighbourhood with the detector's own noise. Zero noise or a
    # single sample means the caller wants the bare geometric answer.
    agreement = 1.0
    jitter_spread = 0.0
    if pixel_noise_px > 0.0 and samples > 1:
        generator = rng if rng is not None else np.random.default_rng(0)
        base = np.asarray(pixel, dtype=float).reshape(2)
        offsets = generator.normal(0.0, pixel_noise_px, size=(samples, 2))

        chosen_points: list[np.ndarray] = []
        surface_names: list[str] = []
        for offset in offsets:
            try:
                sample_hits = candidate_hits(
                    camera.pixel_to_ray(base + offset),
                    surface_model,
                    min_elevation_deg=min_elevation_deg,
                )
            except Exception:  # pragma: no cover - pixel_to_ray is total
                continue
            if not sample_hits:
                continue
            surface_names.append(sample_hits[0].surface.name)
            if sample_hits[0].surface.name == chosen.surface.name:
                chosen_points.append(sample_hits[0].point_world)

        if surface_names:
            agreement = surface_names.count(chosen.surface.name) / len(surface_names)
        if len(chosen_points) >= 2:
            stack = np.vstack(chosen_points)
            jitter_spread = float(
                np.sqrt(np.mean(np.sum((stack - stack.mean(axis=0)) ** 2, axis=1)))
            )

    # How wrong would we be if the runner-up were the truth? This is the
    # spec's "error when the supporting surface is misidentified".
    ambiguity_spread = 0.0
    if alternatives:
        ambiguity_spread = float(
            np.linalg.norm(alternatives[0].point_world - chosen.point_world)
        )

    return SingleViewEstimate(
        point_world=chosen.point_world,
        surface=chosen.surface,
        ray=ray,
        confidence=_confidence_from(agreement, jitter_spread),
        surface_agreement=agreement,
        jitter_spread_m=jitter_spread,
        ambiguity_spread_m=ambiguity_spread,
        alternatives=alternatives,
    )


def support_plane_error_m(height_error_m: float, elevation_deg_value: float) -> float:
    """The spec's ``height_error / tan(theta)``, as a callable.

    The horizontal position error produced by assuming the wrong support
    height. Used by the experiment that produces the report's justification
    for overlapping camera coverage.
    """
    elevation = float(elevation_deg_value)
    if abs(elevation) < 1e-6:
        return float("inf")
    return float(abs(height_error_m) / np.tan(np.radians(abs(elevation))))
