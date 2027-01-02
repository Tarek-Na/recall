"""Low obstacles from optical-axis depth in metres, with planar odometry."""
import math

import numpy as np


CELL_M = 0.02
# Keep obstacles through long detours. An obstacle that moves away unseen can
# block the route for up to 2 min. Real odometry drift over that time is untested.
MEMORY_S = 120.0
BEAMS = 360
ANGLE_MIN = -math.pi
ANGLE_STEP = math.tau / BEAMS


class FloorObstacles:
    def __init__(self):
        self.cells = {}  # (odom grid x, y) -> last obstacle observation in seconds

    def observe(self, depth, intrinsics, mount, pose, stamp):
        """Update from fx, fy, cx, cy and mount x, y, height, downward pitch.

        Pose is odom x, y, yaw. Return whether the frame contained usable depth.
        """
        fx, fy, cx, cy = intrinsics
        if (depth.ndim != 2 or min(fx, fy) <= 0
                or not all(map(math.isfinite, (*intrinsics, *mount, *pose, stamp)))):
            return False
        valid = np.isfinite(depth) & (depth >= 0.2) & (depth <= 4.0)
        if not valid.any():
            return False

        mx, my, height, pitch = mount
        v, u = np.nonzero(valid)
        d = depth[v, u]
        down = (v - cy) * d / fy
        c, s = math.cos(pitch), math.sin(pitch)
        x = mx + c * d - s * down
        y = my - (u - cx) * d / fx
        z = height - s * d - c * down
        near = np.hypot(x, y) <= 1.5
        obstacle = near & (z >= 0.025) & (z <= 0.15)
        floor = near & (abs(z) <= 0.015)

        ox, oy, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        xy = np.column_stack((ox + c * x - s * y, oy + s * x + c * y))
        grid = np.rint(xy / CELL_M).astype(int)
        if self.cells:
            # Even a single obstacle return vetoes clearing in its cell.
            occupied = set(map(tuple, np.unique(grid[obstacle], axis=0)))
            seen, counts = np.unique(grid[floor], axis=0, return_counts=True)
            for cell in map(tuple, seen[counts >= 3]):
                if cell not in occupied:
                    self.cells.pop(cell, None)

        if obstacle.any():
            # Require spatial support in the image, even across grid boundaries.
            mask = np.zeros(depth.shape, dtype=bool)
            mask[v, u] = obstacle
            windows = np.lib.stride_tricks.sliding_window_view(np.pad(mask, 1), (3, 3))
            supported = obstacle & (windows.sum(axis=(-1, -2))[v, u] >= 3)
            for cell in np.unique(grid[supported], axis=0):
                self.cells[tuple(cell)] = stamp
        return True

    def scan(self, pose, stamp):
        """Nearest cell centre per bearing, starting at -pi in base_link."""
        ranges = np.full(BEAMS, np.inf)
        self.cells = {cell: t for cell, t in self.cells.items() if stamp - t < MEMORY_S}
        if self.cells:
            x, y, yaw = pose
            dx, dy = (np.asarray(list(self.cells)) * CELL_M).T
            dx, dy = dx - x, dy - y
            angle = np.arctan2(dy, dx) - yaw
            index = np.rint((angle - ANGLE_MIN) / ANGLE_STEP).astype(int) % BEAMS
            np.minimum.at(ranges, index, np.hypot(dx, dy))
        return ranges
