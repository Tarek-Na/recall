"""Choose a replacement stand-off using only the robot's map and estimated pose."""

import math
from copy import copy

import numpy as np

from .planner import Goal, choose_goal, reachable


def _overlap(grid, sums, origin, resolution, margin):
    """Mark room cells whose expanded bounds overlap a blocked costmap cell."""

    def bounds(count, offset, edge_count):
        edges = offset + np.arange(edge_count) * resolution
        room_edges = np.arange(count + 1) * grid.cell_m
        lo = np.searchsorted(edges[1:], room_edges[:-1] - margin, side="right")
        hi = np.searchsorted(edges[:-1], room_edges[1:] + margin, side="left")
        return lo, hi

    left, right = bounds(grid.nx, origin[0], sums.shape[1])
    bottom, top = bounds(grid.ny, origin[1], sums.shape[0])
    # Nav2 stores rows by y, whereas Grid indexes x first.
    def column_counts(columns):
        return sums[top, columns[:, None]] - sums[bottom, columns[:, None]]

    return column_counts(right) > column_counts(left)


class GoalChange:
    """One monitor per trip. Only goals actually sent count against the limit."""

    def __init__(self, grid, item_xy, radius_m, policy):
        self.grid = grid
        self.item_xy = item_xy
        self.radius_m = radius_m
        self.policy = policy
        self.goals = []

    def sent(self, goal, stamp_ns):
        self.goals.append(goal)
        self._last_ns = stamp_ns - 1
        self._clear()

    def _clear(self):
        self._since_ns = None
        self._samples = 0
        self._map = None
        self._tried = False

    def observe(self, stamp_ns, costs, origin, resolution):
        if not self.goals or stamp_ns <= self._last_ns:
            return
        self._last_ns = stamp_ns
        x, y = self.goals[-1].xy
        col = math.floor((x - origin[0]) / resolution)
        row = math.floor((y - origin[1]) / resolution)
        if not (0 <= row < costs.shape[0] and 0 <= col < costs.shape[1]
                and costs[row, col] >= 99):
            self._clear()
            return
        if self._since_ns is None:
            self._since_ns = stamp_ns
        self._samples += 1
        self._map = (costs >= 99, origin, resolution)

    def ready(self, *, failed=False):
        if len(self.goals) >= 4 or self._map is None:
            return False
        return failed or (not self._tried and self._samples >= 3
                          and self._last_ns - self._since_ns >= 3_000_000_000)

    def alternative(self, start_xy, *, failed=False):
        """Try once per continuous blockage, or on a terminal Nav2 failure."""
        if not self.ready(failed=failed):
            return None
        self._tried = True
        # Count blocked cells over whole rectangles, including small costmap
        # cells that fall between room cell centres.
        blocked, origin, resolution = self._map
        sums = np.pad(blocked, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
        travel = copy(self.grid)
        travel.free = self.grid.free & ~_overlap(self.grid, sums, origin, resolution, margin=0)
        if not travel.free.any():
            return None
        start = travel.cell(start_xy)
        if not travel.is_free(start):
            # The estimate can be inside inflation. Start from the closest
            # free centre without opening a passage through the obstacle.
            distance = np.hypot(travel.x - start_xy[0], travel.y - start_xy[1])
            start = np.unravel_index(np.argmin(np.where(travel.free, distance, np.inf)),
                                     distance.shape)
        candidates = reachable(travel, start)
        # The lidar and floor guards need more clearance at rest than Nav2.
        candidates &= ~_overlap(self.grid, sums, origin, resolution, margin=0.05)
        goal = choose_goal(travel, candidates, self.item_xy, self.radius_m, self.policy)
        return goal if isinstance(goal, Goal) else None
