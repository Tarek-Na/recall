"""The room as the robot sees it: walls, furniture, and a grid of where it may drive.

One room only (prototype). Read from the perception project's room file, so the
robot and the cameras share one world frame: metres, Z up, origin at the
floor marker. Every surface except the floor is furniture the robot cannot
enter -- it is 15 cm tall and cannot reach a table top.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_ROOM_FILE = Path(__file__).resolve().parents[2] / "Project-Alzheimer" / "config" / "room.example.json"

# MentorPi M1: about 0.21 x 0.17 m. Half its diagonal is 0.135 m.
ROBOT_RADIUS_M = 0.14
SAFETY_MARGIN_M = 0.05
CELL_M = 0.025


@dataclass(frozen=True)
class Furniture:
    name: str
    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]

    def contains(self, x: float, y: float) -> bool:
        return self.x_bounds[0] <= x <= self.x_bounds[1] and self.y_bounds[0] <= y <= self.y_bounds[1]

    def distance(self, x, y):
        """Distance from points to this rectangle (0 inside). Works on arrays."""
        dx = np.maximum(np.maximum(self.x_bounds[0] - x, 0.0), x - self.x_bounds[1])
        dy = np.maximum(np.maximum(self.y_bounds[0] - y, 0.0), y - self.y_bounds[1])
        return np.hypot(dx, dy)


@dataclass(frozen=True)
class Room:
    name: str
    width_m: float
    depth_m: float
    furniture: tuple[Furniture, ...]

    def furniture_at(self, x: float, y: float) -> Furniture | None:
        for piece in self.furniture:
            if piece.contains(x, y):
                return piece
        return None


def load_room(path: str | Path = DEFAULT_ROOM_FILE) -> Room:
    data = json.loads(Path(path).read_text())
    room = data["room"]
    furniture = tuple(
        Furniture(s["name"], tuple(s["x_bounds"]), tuple(s["y_bounds"]))
        for s in data["surfaces"] if s["name"] != "floor"
    )
    return Room(room["name"], float(room["width_m"]), float(room["depth_m"]), furniture)


class Grid:
    """Occupancy grid with obstacles grown by the robot's radius plus a margin.

    A cell is free when the robot's centre may stand there: every wall and
    piece of furniture is at least ``inflation_m`` away from the cell centre.
    """

    def __init__(self, room: Room, cell_m: float = CELL_M,
                 inflation_m: float = ROBOT_RADIUS_M + SAFETY_MARGIN_M) -> None:
        self.room, self.cell_m, self.inflation_m = room, float(cell_m), float(inflation_m)
        self.nx = int(round(room.width_m / cell_m))
        self.ny = int(round(room.depth_m / cell_m))
        xs = (np.arange(self.nx) + 0.5) * cell_m
        ys = (np.arange(self.ny) + 0.5) * cell_m
        self.x, self.y = np.meshgrid(xs, ys, indexing="ij")  # shape (nx, ny)
        wall = np.minimum.reduce([self.x, room.width_m - self.x, self.y, room.depth_m - self.y])
        clearance = wall
        for piece in room.furniture:
            clearance = np.minimum(clearance, piece.distance(self.x, self.y))
        self.clearance = clearance
        self.free = clearance >= inflation_m

    def without_disc(self, xy, radius_m: float) -> "Grid":
        """A copy in which a disc around ``xy`` is off limits too (an item on the floor)."""
        copy = object.__new__(Grid)
        copy.__dict__.update(self.__dict__)
        copy.free = self.free & (np.hypot(self.x - xy[0], self.y - xy[1]) >= radius_m)
        return copy

    def cell(self, xy) -> tuple[int, int]:
        i = int(np.floor(xy[0] / self.cell_m))
        j = int(np.floor(xy[1] / self.cell_m))
        return min(max(i, 0), self.nx - 1), min(max(j, 0), self.ny - 1)

    def centre(self, cell) -> tuple[float, float]:
        return (cell[0] + 0.5) * self.cell_m, (cell[1] + 0.5) * self.cell_m

    def nearest_free(self, xy) -> tuple[int, int] | None:
        """The free cell to start from when standing at ``xy``.

        A real robot stops a few centimetres off target, possibly inside the
        safety margin. That is not a collision, so it may leave: the closest
        free cell within the margin counts as its start. Standing closer to
        an obstacle than the robot's own radius, or further from free floor
        than the margin, is still refused.
        """
        here = self.cell(xy)
        if self.is_free(here):
            return here
        if self.clearance[here] < ROBOT_RADIUS_M:
            return None
        distance = np.where(self.free, np.hypot(self.x - xy[0], self.y - xy[1]), np.inf)
        i, j = np.unravel_index(np.argmin(distance), distance.shape)
        return (int(i), int(j)) if distance[i, j] <= SAFETY_MARGIN_M + self.cell_m else None

    def is_free(self, cell) -> bool:
        i, j = cell
        return 0 <= i < self.nx and 0 <= j < self.ny and bool(self.free[i, j])
