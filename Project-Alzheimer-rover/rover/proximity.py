"""Lidar clearance for a rectangular rover. Times are simulated seconds."""
import math

import numpy as np


STOP = (0.0, 0.0, 0.0)
STEPS = np.arange(1, 11) / 10


def _clearance(x, y):
    dx = np.abs(x) - 0.105
    dy = np.abs(y) - 0.085
    outside_x, outside_y = np.maximum(dx, 0), np.maximum(dy, 0)
    squared = np.min(outside_x * outside_x + outside_y * outside_y)
    # At zero clearance, distinguish backing out from driving deeper into a return.
    return math.sqrt(squared) if squared else np.min(np.maximum(dx, dy))


class ProximityGuard:
    def __init__(self, margin_m=0.05):
        if not math.isfinite(margin_m) or margin_m < 0:
            raise ValueError("invalid margin")
        self.margin_m = margin_m
        self.stamp = None
        self.clearance = None
        # Rows are odometry x, y, and the original observation time.
        self._near = np.empty((0, 3))

    def scan(self, stamp, pose, ranges, angle_min, angle_increment, range_min, range_max):
        self.clearance = None
        ranges = np.asarray(ranges, dtype=float)
        if (pose is None or ranges.ndim != 1 or not ranges.size
                or not all(map(math.isfinite, (*pose, stamp, angle_min, angle_increment, range_min, range_max)))
                or angle_increment == 0 or not 0 <= range_min < range_max):
            return
        if self.stamp is not None and stamp < self.stamp:
            self._near = np.empty((0, 3))
            self.stamp = None
            return
        self.stamp = stamp
        valid = np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)
        angles = angle_min + np.flatnonzero(valid) * angle_increment
        distances = ranges[valid]
        x, y = distances * np.cos(angles), distances * np.sin(angles)

        ox, oy, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        old = self._near[stamp - self._near[:, 2] <= 1.0]
        dx, dy = old[:, 0] - ox, old[:, 1] - oy
        px, py = c * dx + s * dy, -s * dx + c * dy
        # Match the closest beam, including across the +/- pi seam. An invalid
        # beam cannot clear a point, even when its predicted range is too short.
        delta = (np.arctan2(py, px) - angle_min) * math.copysign(1, angle_increment) % math.tau
        step = abs(angle_increment)
        beam = np.rint(delta / step).astype(int)
        index = np.minimum(beam, ranges.size - 1)
        index[delta > math.tau - step / 2] = 0
        error = np.abs(delta - index * step)
        covered = np.minimum(error, math.tau - error) <= step / 2
        seen = covered & valid[index] & (ranges[index] >= np.hypot(px, py) - 1e-12)
        keep = ~seen
        near = distances <= 0.20
        fresh = np.column_stack((ox + c * x[near] - s * y[near], oy + s * x[near] + c * y[near],
                                 np.full(near.sum(), stamp)))
        self._near = np.concatenate((old[keep], fresh))
        self._x = np.concatenate((x, px[keep]))
        self._y = np.concatenate((y, py[keep]))
        if self._x.size:
            self._present = _clearance(self._x, self._y)
            self.clearance = max(0.0, self._present)

    def limit(self, command, now):
        if (self.clearance is None or not 0 <= now - self.stamp <= 0.5
                or not all(map(math.isfinite, command))):
            return STOP
        required = min(self._present, self.margin_m)
        vx, vy, wz = command
        for scale in (1, 0.5, 0.25):
            # Integrate a constant body-frame twist exactly at each step.
            t = STEPS * scale
            yaw = t * wz
            c, s = np.cos(yaw), np.sin(yaw)
            along = s / wz if wz else t
            across = (1 - c) / wz if wz else 0
            dx = self._x - (vx * along - vy * across)[:, None]
            dy = self._y - (vy * along + vx * across)[:, None]
            x = c[:, None] * dx + s[:, None] * dy
            y = c[:, None] * dy - s[:, None] * dx
            if _clearance(x, y) >= required - 1e-12:
                return vx * scale, vy * scale, wz * scale
        return STOP
