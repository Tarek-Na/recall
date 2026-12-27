"""Where to stop near the item, and how to get there.

The robot never goes *to* the item: the item lies on a table, a chair or the
floor, and the robot points to an area. It stops at a free floor spot at least
``min_standoff_m`` from the reported position (and never closer than the
search radius, which is how unsure the position is), at most
``max_standoff_m`` away, as close as it can, facing the item.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .world import Grid

_STEPS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


@dataclass(frozen=True)
class StandoffPolicy:
    min_standoff_m: float = 0.25
    """Never stop closer to the reported spot than this (the robot must not run over a floor item)."""
    max_standoff_m: float = 1.0
    """Beyond this, "around here" no longer points anywhere useful."""


@dataclass(frozen=True)
class Goal:
    xy: tuple[float, float]
    yaw_rad: float
    distance_to_item_m: float
    cell: tuple[int, int]


def _neighbours(grid: Grid, cell):
    i, j = cell
    for di, dj in _STEPS:
        n = (i + di, j + dj)
        if not grid.is_free(n):
            continue
        # No corner cutting: a diagonal step needs both side cells free.
        if di and dj and not (grid.is_free((i + di, j)) and grid.is_free((i, j + dj))):
            continue
        yield n, (math.sqrt(2.0) if di and dj else 1.0)


def reachable(grid: Grid, start_cell) -> np.ndarray:
    """Every free cell the robot can drive to from ``start_cell``."""
    seen = np.zeros_like(grid.free)
    if not grid.is_free(start_cell):
        return seen
    seen[start_cell] = True
    queue = deque([start_cell])
    while queue:
        cell = queue.popleft()
        for n, _ in _neighbours(grid, cell):
            if not seen[n]:
                seen[n] = True
                queue.append(n)
    return seen


def choose_goal(grid: Grid, reach: np.ndarray, item_xy, radius_m: float,
                policy: StandoffPolicy = StandoffPolicy()) -> Goal | str:
    """The closest reachable stand-off spot, or the reason there is none."""
    nearest = max(float(radius_m), policy.min_standoff_m)
    if nearest > policy.max_standoff_m:
        return "the search area is wider than the robot can usefully point to"
    distance = np.hypot(grid.x - item_xy[0], grid.y - item_xy[1])
    candidates = reach & (distance >= nearest) & (distance <= policy.max_standoff_m)
    if not candidates.any():
        return "no free floor spot near the item that the robot can reach"
    masked = np.where(candidates, distance, np.inf)
    cell = tuple(int(v) for v in np.unravel_index(np.argmin(masked), masked.shape))
    x, y = grid.centre(cell)
    yaw = math.atan2(item_xy[1] - y, item_xy[0] - x)
    return Goal((x, y), yaw, float(masked[cell]), cell)


def astar(grid: Grid, start_cell, goal_cell) -> list[tuple[int, int]] | None:
    """Shortest 8-connected path over free cells, or None."""
    if not (grid.is_free(start_cell) and grid.is_free(goal_cell)):
        return None

    def h(c):
        dx, dy = abs(c[0] - goal_cell[0]), abs(c[1] - goal_cell[1])
        return (dx + dy) + (math.sqrt(2.0) - 2.0) * min(dx, dy)

    open_heap = [(h(start_cell), 0.0, start_cell)]
    came_from = {start_cell: None}
    cost = {start_cell: 0.0}
    while open_heap:
        _, g, cell = heapq.heappop(open_heap)
        if cell == goal_cell:
            path = []
            while cell is not None:
                path.append(cell)
                cell = came_from[cell]
            return path[::-1]
        if g > cost[cell]:
            continue
        for n, step in _neighbours(grid, cell):
            ng = g + step
            if ng < cost.get(n, math.inf):
                cost[n] = ng
                came_from[n] = cell
                heapq.heappush(open_heap, (ng + h(n), ng, n))
    return None
