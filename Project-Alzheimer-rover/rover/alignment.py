"""Planar rigid calibration from the perception marker frame to a SLAM map."""
from dataclasses import dataclass
import math

import numpy as np

from .planner import Goal


@dataclass(frozen=True)
class MapAlignment:
    yaw_rad: float
    translation_m: tuple[float, float]
    max_error_m: float

    @classmethod
    def fit(cls, world_xy, map_xy, *, tolerance_m):
        """Fit a rotation and translation, never a scale or mirror.

        Use at least three well spread, non-collinear paired landmarks. Each
        must fit within the caller's stated error budget.
        """
        a, b = [np.asarray(points, dtype=float) for points in (world_xy, map_xy)]
        if (a.ndim != 2 or a.shape != b.shape or a.shape[1] != 2 or len(a) < 3
                or not np.isfinite(a).all() or not np.isfinite(b).all()
                or not math.isfinite(tolerance_m) or tolerance_m <= 0):
            raise ValueError("Expected paired finite XY landmarks and a positive tolerance")
        ac, bc = a - a.mean(axis=0), b - b.mean(axis=0)
        for points in (ac, bc):
            if np.linalg.svd(points, compute_uv=False)[-1] <= tolerance_m * math.sqrt(len(points)):
                raise ValueError("Landmarks do not constrain both directions within tolerance")
        u, _, vt = np.linalg.svd(ac.T @ bc)
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            raise ValueError("Mirrored landmarks or inconsistent axis conventions")
        offset = b.mean(axis=0) - rotation @ a.mean(axis=0)
        error = np.linalg.norm(a @ rotation.T + offset - b, axis=1).max()
        if error > tolerance_m:
            raise ValueError(f"Landmark error {error:.4f} m exceeds tolerance")
        return cls(math.atan2(rotation[1, 0], rotation[0, 0]), tuple(map(float, offset)), float(error))

    def pose(self, goal: Goal):
        """Return a map-frame pose for a previously planned stand-off goal."""
        x, y = goal.xy
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        dx, dy = self.translation_m
        yaw = math.remainder(goal.yaw_rad + self.yaw_rad, math.tau)
        return dict(frame_id="map", x=dx+c*x-s*y, y=dy+s*x+c*y,
                    qz=math.sin(yaw/2), qw=math.cos(yaw/2))
