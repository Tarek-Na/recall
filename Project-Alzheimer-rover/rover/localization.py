"""Check a planar lidar scan against a Nav2 occupancy map at an estimated pose."""

from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Agreement:
    fraction: float
    beams: int


@dataclass(frozen=True)
class LocalizationPolicy:
    # Measured on seed A in results/LOCALIZATION_CHECK.md.
    min_fraction: float = 0.6027777777777777
    min_beams: int = 90
    tolerance_m: float = 0.10

    def __post_init__(self):
        if (isinstance(self.min_fraction, bool) or not isinstance(self.min_fraction, Real)
                or not 0 <= self.min_fraction <= 1):
            raise ValueError("min_fraction must be between 0 and 1")
        if (isinstance(self.min_beams, bool) or not isinstance(self.min_beams, Integral)
                or self.min_beams < 1):
            raise ValueError("min_beams must be a positive integer")
        if (isinstance(self.tolerance_m, bool) or not isinstance(self.tolerance_m, Real)
                or not np.isfinite(self.tolerance_m) or self.tolerance_m <= 0):
            raise ValueError("tolerance_m must be finite and positive")


def localized(agreement: Agreement, policy: LocalizationPolicy) -> bool:
    return bool(agreement.beams >= policy.min_beams and agreement.fraction >= policy.min_fraction)


def _distances(occupied, resolution):
    """Exact centre-to-centre distances, minimizing squared offsets one axis at a time."""
    height, width = occupied.shape
    xs, ys = np.arange(width), np.arange(height)
    dx2 = (xs[:, None] - xs) ** 2
    dy2 = (ys[:, None] - ys) ** 2
    horizontal = np.where(occupied[:, None, :], dx2, np.inf).min(axis=2)
    squared = (dy2[:, :, None] + horizontal).min(axis=1)
    return np.sqrt(squared) * resolution


@dataclass(frozen=True)
class ScanMap:
    resolution: float
    origin: tuple[float, float, float]
    distances: np.ndarray

    @classmethod
    def load(cls, yaml_path: str | Path) -> "ScanMap":
        path = Path(yaml_path)
        metadata = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("#")[0].partition(":")
            if sep:
                metadata[key.strip()] = value.strip().strip("'\"")
        resolution = float(metadata["resolution"])
        origin = tuple(map(float, metadata["origin"].strip("[]").split(",")))
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("map resolution must be finite and positive")
        if len(origin) != 3 or not np.isfinite(origin).all():
            raise ValueError("expected a finite map origin (x, y, yaw)")

        with (path.parent / metadata["image"]).open("rb") as pgm:
            if pgm.readline().strip() != b"P5":
                raise ValueError("expected a binary P5 map")
            width, height = map(int, pgm.readline().split())
            if width <= 0 or height <= 0 or pgm.readline().strip() != b"255":
                raise ValueError("expected a nonempty 8-bit map")
            pixels = np.frombuffer(pgm.read(), dtype=np.uint8).reshape(height, width)

        # PGM row zero is north. Store rows in increasing map Y.
        intensity = pixels[::-1] / 255.0
        probability = intensity if int(metadata.get("negate", 0)) else 1 - intensity
        occupied = probability > float(metadata.get("occupied_thresh", 0.65))
        return cls(resolution, origin, _distances(occupied, resolution))

    def agreement(self, ranges, angle_min, angle_increment, pose, *,
                  range_min, range_max, tolerance_m=0.10) -> Agreement:
        """Score valid returns at (x, y, yaw in radians), counting off-map returns as misses."""
        x, y, yaw = pose
        if not np.isfinite([x, y, yaw]).all():
            raise ValueError("pose must be finite")
        ranges = np.asarray(ranges, dtype=float)
        valid = np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)
        indices = np.flatnonzero(valid)
        beams = len(indices)
        if not beams:
            return Agreement(0.0, 0)

        ox, oy, rotation = self.origin
        c, s = np.cos(rotation), np.sin(rotation)
        angles = yaw - rotation + angle_min + indices * angle_increment
        lengths = ranges[indices]
        u = (c * (x - ox) + s * (y - oy) + lengths * np.cos(angles)) / self.resolution
        v = (c * (y - oy) - s * (x - ox) + lengths * np.sin(angles)) / self.resolution
        height, width = self.distances.shape
        inside = (0 <= u) & (u < width) & (0 <= v) & (v < height)
        distances = self.distances[v[inside].astype(int), u[inside].astype(int)]
        return Agreement(np.count_nonzero(distances <= tolerance_m) / beams, beams)
