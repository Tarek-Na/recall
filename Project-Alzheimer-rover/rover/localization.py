"""Check a planar lidar scan against a Nav2 occupancy map at an estimated pose."""

from dataclasses import dataclass, field
from math import radians
from numbers import Integral, Real
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Agreement:
    fraction: float
    beams: int


@dataclass(frozen=True)
class Alternative:
    pose: tuple[float, float, float] | None
    fraction: float


@dataclass(frozen=True)
class LocalizationPolicy:
    # Measured on seed A in results/LOCALIZATION_CHECK.md.
    min_fraction: float = 0.6027777777777777
    min_beams: int = 90
    tolerance_m: float = 0.10
    max_advantage: float = 0.21111111111111114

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
        if (isinstance(self.max_advantage, bool) or not isinstance(self.max_advantage, Real)
                or not 0 <= self.max_advantage <= 1):
            raise ValueError("max_advantage must be between 0 and 1")


def localized(agreement: Agreement, policy: LocalizationPolicy) -> bool:
    return bool(agreement.beams >= policy.min_beams and agreement.fraction >= policy.min_fraction)


def localized_globally(agreement: Agreement, alternative: Alternative,
                       policy: LocalizationPolicy) -> bool:
    return localized(agreement, policy) and bool(
        alternative.fraction - agreement.fraction <= policy.max_advantage)


def _valid_returns(ranges, range_min, range_max):
    ranges = np.asarray(ranges, dtype=float)
    indices = np.flatnonzero(np.isfinite(ranges) & (ranges >= range_min)
                             & (ranges <= range_max))
    return indices, ranges[indices]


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
    free: np.ndarray | None = field(default=None, repr=False)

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
        free = probability < float(metadata.get("free_thresh", 0.25))
        return cls(resolution, origin, _distances(occupied, resolution), free)

    def agreement(self, ranges, angle_min, angle_increment, pose, *,
                  range_min, range_max, tolerance_m=0.10) -> Agreement:
        """Score valid returns at (x, y, yaw in radians), counting off-map returns as misses."""
        x, y, yaw = pose
        if not np.isfinite([x, y, yaw]).all():
            raise ValueError("pose must be finite")
        indices, lengths = _valid_returns(ranges, range_min, range_max)
        beams = len(indices)
        if not beams:
            return Agreement(0.0, 0)

        ox, oy, rotation = self.origin
        c, s = np.cos(rotation), np.sin(rotation)
        angles = yaw - rotation + angle_min + indices * angle_increment
        u = (c * (x - ox) + s * (y - oy) + lengths * np.cos(angles)) / self.resolution
        v = (c * (y - oy) - s * (x - ox) + lengths * np.sin(angles)) / self.resolution
        height, width = self.distances.shape
        inside = (0 <= u) & (u < width) & (0 <= v) & (v < height)
        distances = self.distances[v[inside].astype(int), u[inside].astype(int)]
        return Agreement(np.count_nonzero(distances <= tolerance_m) / beams, beams)

    def better_elsewhere(self, ranges, angle_min, angle_increment, pose, *,
                         range_min, range_max, tolerance_m=0.10, away_m=0.30,
                         away_rad=radians(20)) -> Alternative:
        """Return the best sampled alternative, or (None, 0) without a candidate or returns."""
        x, y, yaw = pose
        if not np.isfinite([x, y, yaw]).all():
            raise ValueError("pose must be finite")
        indices, lengths = _valid_returns(ranges, range_min, range_max)
        if not len(indices):
            return Alternative(None, 0.0)

        ox, oy, rotation = self.origin
        c, s = np.cos(rotation), np.sin(rotation)
        cell = self.resolution
        px = (c * (x - ox) + s * (y - oy)) / cell - 0.5
        py = (c * (y - oy) - s * (x - ox)) / cell - 0.5
        heading = yaw - rotation
        allowed = self.distances >= 0.10
        if self.free is not None:
            allowed &= self.free
        height, width = allowed.shape
        stride = max(1, round(0.15 / cell))
        rows, cols = np.nonzero(allowed[::stride, ::stride])
        rows, cols = rows * stride, cols * stride
        if not len(rows):
            rows, cols = np.nonzero(allowed)
        if not len(rows):
            return Alternative(None, 0.0)

        def separated(cols, rows, headings):
            turn = (headings - heading + np.pi) % (2 * np.pi) - np.pi
            return ((np.hypot(cols - px, rows - py) * cell >= away_m)
                    | (np.abs(turn) >= away_rad))

        # A false border lets a single flat lookup count off-map endpoints as misses.
        # Clip offsets beyond the entire map before adding them to cell indices.
        matches = np.pad(self.distances <= tolerance_m, ((height, height), (width, width)))
        pitch = matches.shape[1]
        lookup = matches.ravel()
        angles = angle_min + indices * angle_increment
        lengths = lengths / cell

        def offsets(headings, beams):
            directions = headings[:, None] + angles[beams]
            dx = np.floor(0.5 + lengths[beams] * np.cos(directions))
            dy = np.floor(0.5 + lengths[beams] * np.sin(directions))
            return (np.clip(dy, -height, height) * pitch
                    + np.clip(dx, -width, width)).astype(np.int32)

        def centres(cols, rows):
            return ((rows + height) * pitch + cols + width).astype(np.int32)

        def score_grid(cols, rows, headings, beams):
            shifts = offsets(headings, beams)
            bases = centres(cols, rows)
            scores = np.empty((len(headings), len(rows)), dtype=int)
            # Bound each lookup to about 2.3 million beam endpoints.
            size = max(1, 2_300_000 // shifts.size)
            for start in range(0, len(rows), size):
                chunk = slice(start, start + size)
                hits = lookup[shifts[:, None, :] + bases[chunk, None]]
                scores[:, chunk] = hits.sum(axis=2)
            scores[~separated(cols, rows, headings[:, None])] = -1
            return scores

        headings = np.arange(72) * radians(5)
        beams = np.linspace(0, len(indices) - 1, min(60, len(indices)), dtype=int)
        scores = score_grid(cols, rows, headings, beams)

        # Suppress neighbouring peaks so a single broad match cannot take every slot.
        best = Alternative(None, 0.0)
        delta = np.arange(-stride, stride + 1)
        for _ in range(5):
            h, i = np.unravel_index(scores.argmax(), scores.shape)
            if scores[h, i] < 0:
                break
            col, row, angle = cols[i], rows[i], headings[h]
            nearby = (np.abs(cols - col) <= stride) & (np.abs(rows - row) <= stride)
            scores[np.ix_((h + np.arange(-1, 2)) % len(headings), nearby)] = -1
            u, v = np.meshgrid(col + delta, row + delta)
            inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            u, v = u[inside], v[inside]
            free = allowed[v, u]
            u, v = u[free], v[free]
            fine = angle + np.arange(-5, 6) * radians(0.5)
            counts = score_grid(u, v, fine, slice(None))
            j, k = np.unravel_index(counts.argmax(), counts.shape)
            if best.pose is None or counts[j, k] > best.fraction * len(indices):
                mx, my = (u[k] + 0.5) * cell, (v[k] + 0.5) * cell
                candidate = (ox + c * mx - s * my, oy + s * mx + c * my,
                             (fine[j] + rotation + np.pi) % (2 * np.pi) - np.pi)
                score = self.agreement(ranges, angle_min, angle_increment, candidate,
                                       range_min=range_min, range_max=range_max,
                                       tolerance_m=tolerance_m)
                if best.pose is None or score.fraction > best.fraction:
                    best = Alternative(candidate, score.fraction)
                if best.fraction == 1.0:
                    break
        return best
