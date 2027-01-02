"""Detect nearby returns in space that lidar recently saw through."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np


NEAR_M = 1.0          # Leave room for feet below the scan and time to stop.
MIN_AGE_S = 0.25      # A walker at 0.6 m/s can move 15 cm in this time.
MAX_AGE_S = 0.6       # Limit accumulated odometry error.
BEYOND_M = 0.12       # Well beyond the 1 cm range noise.
HALF_ANGLE = math.radians(3)  # Cover yaw error and gaps between beams.
HOLD_S = 2.0          # Wait through gaps between steps.


@dataclass
class _Scan:
    stamp: float
    pose: tuple
    ranges: np.ndarray
    start: float
    step: float

    @property
    def period(self):
        """Number of distinct bearings in a full circle, or None for a partial scan."""
        # Allow float32 angle metadata and scans that repeat the end bearing.
        if self.ranges.size * abs(self.step) >= math.tau - 1e-6:
            return round(math.tau / abs(self.step))
        return None

    def sees_through(self, world_x, world_y):
        x, y, yaw = self.pose
        dx, dy = world_x - x, world_y - y
        bearing = np.arctan2(dy, dx) - yaw
        delta = (bearing - self.start) * math.copysign(1, self.step) % math.tau
        step = abs(self.step)
        count = self.ranges.size
        period = self.period
        if period is None:
            delta = np.where(delta >= math.tau - step / 2, delta - math.tau, delta)
        covered = (period is not None) | (delta <= (count - 0.5) * step)

        # Gather the angular neighbourhood of every candidate at once. Wrap
        # across the seam, including both samples if the end bearing repeats.
        centre = np.rint(delta / step).astype(int)
        width = math.ceil(HALF_ANGLE / step)
        indices = centre[:, None] + np.arange(-width, width + 1)
        if period is not None:
            indices %= period
            if count > period:
                indices = np.column_stack((indices, np.full(centre.size, period)))
        else:
            indices = np.clip(indices, 0, count - 1)
        error = np.abs(delta[:, None] - indices * step)
        nearby = np.minimum(error, math.tau - error) <= HALF_ANGLE + 1e-12
        clear = self.ranges[indices] >= np.hypot(dx, dy)[:, None] + BEYOND_M
        return covered & nearby.any(axis=1) & np.all(~nearby | clear, axis=1)


class MovementGuard:
    def __init__(self):
        self._history = deque()
        self._until = None
        self._now = None

    def holding(self, now):
        if self._now is not None and now < self._now:
            self._history.clear()
            self._until = None
        self._now = now
        return self._until is not None and now < self._until

    def scan(self, stamp, pose, ranges, angle_min, angle_increment, range_min, range_max):
        history = self._history
        if history and stamp < history[-1].stamp:
            history.clear()
            self._until = self._now = None
        if history and stamp == history[-1].stamp:
            return
        while history and stamp - history[0].stamp > MAX_AGE_S + 1e-12:
            history.popleft()

        ranges = np.asarray(ranges, dtype=float)
        if (pose is None or ranges.ndim != 1 or not ranges.size
                or not all(map(math.isfinite, (*pose, stamp, angle_min, angle_increment, range_min, range_max)))
                or angle_increment == 0 or not 0 <= range_min < range_max):
            return
        valid = (ranges >= range_min) & (ranges <= range_max)
        # Invalid readings block evidence of free space. Positive infinity is a no-return.
        free = np.where(valid | np.isposinf(ranges), ranges, np.nan)
        current = _Scan(stamp, pose, free, angle_min, angle_increment)
        candidates = np.flatnonzero(valid & (ranges <= NEAR_M))
        if candidates.size >= 2:
            x, y, yaw = pose
            angles = yaw + angle_min + candidates * angle_increment
            distances = ranges[candidates]
            world_x = x + distances * np.cos(angles)
            world_y = y + distances * np.sin(angles)
            votes = np.zeros(distances.size, dtype=int)
            for old in history:
                if stamp - old.stamp >= MIN_AGE_S - 1e-12:
                    votes += old.sees_through(world_x, world_y)
            arriving = candidates[votes >= 2]
            # A full scan can repeat the first bearing at its last index.
            # Count that bearing once when checking adjacency across the seam.
            period = current.period
            if period is not None and arriving.size >= 2:
                arriving = np.unique(arriving % period)
                arriving = np.append(arriving, arriving[0] + period)
            if np.any(np.diff(arriving) == 1):
                self._until = stamp + HOLD_S
        history.append(current)
