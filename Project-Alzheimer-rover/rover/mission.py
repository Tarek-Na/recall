"""Take a search area, drive near it, say "around here". Or refuse.

The input is the assistant's search area (``assistant/area.py``), as that
dataclass or a plain dict: ``item_id``, ``centre_xy``, ``radius_m``,
``surface_name``, ``age_seconds``, optionally ``display_name``. A position
without its age is refused: the rule across the whole system.

The drive is kinematic and holonomic (mecanum wheels can move sideways), at a
slow speed. A person within ``stop_distance_m`` stops the robot until they
move away; after ``max_wait_s`` the mission ends as BLOCKED rather than
squeezing past.
"""

from __future__ import annotations

import math
import time
from numbers import Real
from dataclasses import dataclass, field
from typing import Callable

from .planner import Goal, StandoffPolicy, astar, choose_goal, reachable
from .world import Grid, Room

ARRIVED = "arrived"
REFUSED = "refused"
BLOCKED = "blocked"
CANCELLED = "cancelled"
TARGET_LOST = "target_lost"
WAIT_FOR_TARGET = "wait_for_target"

# Clearance kept around the reported item spot while driving, beyond the
# stand-off, so a straight move between grid cells cannot clip it.
_KEEP_OUT_PAD_M = 0.01


@dataclass(frozen=True)
class MissionConfig:
    standoff: StandoffPolicy = field(default_factory=StandoffPolicy)
    max_speed_mps: float = 0.2
    stop_distance_m: float = 0.5
    max_wait_s: float = 120.0
    dt_s: float = 0.1
    max_age_s: float = 10.0
    max_duration_s: float = 600.0
    max_yaw_rate_rps: float = 1.0

    def __post_init__(self):
        for value in (self.dt_s, self.max_speed_mps, self.stop_distance_m,
                      self.max_wait_s, self.max_age_s, self.max_duration_s, self.max_yaw_rate_rps):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Mission limits must be finite and positive")


class SimulatedPerson:
    """Anonymous: only a position over time."""

    def __init__(self, position_at: Callable[[float], tuple[float, float]]) -> None:
        self.position = position_at


@dataclass
class MissionResult:
    status: str
    reason: str | None = None
    goal: Goal | None = None
    path: list = field(default_factory=list)
    trajectory: list = field(default_factory=list)
    """(t, x, y) per control step, including steps spent waiting."""
    phrase: str | None = None
    waited_s: float = 0.0
    duration_s: float = 0.0
    headings: list = field(default_factory=list)
    yaw_rad: float | None = None


def phrase(display_name: str, surface_name: str | None) -> str:
    """What the robot says on arrival. No pronouns: "glasses" is plural, "phone" singular."""
    name = display_name.strip()
    lower = name.lower()
    if lower.startswith("the "):
        subject = "The " + name[4:]
    elif lower.startswith("your "):
        subject = "Your " + name[5:]
    else:
        subject = "Your " + name
    where = f", on the {surface_name.replace('_', ' ')}" if surface_name else ""
    return f"{subject} should be around here{where}."


def _field(area, name, default=None):
    if isinstance(area, dict):
        return area.get(name, default)
    return getattr(area, name, default)


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


class Mission:
    def __init__(self, room: Room, config: MissionConfig = MissionConfig(), grid: Grid | None = None,
                 *, now=time.time) -> None:
        self.now = now
        self.room, self.config = room, config
        self.grid = grid or Grid(room)

    def run(self, area, start_xy, person: SimulatedPerson | None = None, *,
            start_yaw_rad: float = 0.0,
            keep_going: Callable[[float], bool] | None = None,
            check_target: Callable[[float, bool], str | None] | None = None) -> MissionResult:
        """Check the target before each step and again before speaking on arrival.

        The callback receives elapsed seconds and an arrival flag. A reason
        stops the trip at its current position. None permits it to continue.
        WAIT_FOR_TARGET holds position and retries, including at arrival.
        """
        if not _finite(start_yaw_rad):
            return MissionResult(REFUSED, "invalid start heading")
        planned = self.plan(area, start_xy)
        if isinstance(planned, MissionResult):
            return planned
        goal, path, grid = planned
        # Starting inside the safety margin, leave it before following the path.
        first = 0 if path[0] != grid.cell(start_xy) else 1
        waypoints = [tuple(start_xy)] + [grid.centre(c) for c in path[first:]]
        if len(path) == 1 and waypoints[0] != goal.xy:
            waypoints.append(goal.xy)
        trajectory, headings, waited, status, reason = self._drive(
            waypoints, start_yaw_rad, goal.yaw_rad, person, keep_going, check_target)
        name = _field(area, "display_name") or _field(area, "item_id", "item").split("_")[0]
        return MissionResult(
            status=status,
            reason=reason,
            goal=goal, path=path, trajectory=trajectory,
            headings=headings, yaw_rad=headings[-1],
            phrase=phrase(name, _field(area, "surface_name")) if status == ARRIVED else None,
            waited_s=waited, duration_s=trajectory[-1][0],
        )

    def plan(self, area, start_xy, *, with_path: bool = True):
        """(goal, path, grid) for a search area, or a REFUSED result. No motion."""
        age = _field(area, "age_seconds")
        if age is None:
            return MissionResult(REFUSED, "the position has no age; a position without its age is never acted on")
        centre = _field(area, "centre_xy")
        radius = _field(area, "radius_m")
        if centre is None or radius is None:
            return MissionResult(REFUSED, "the search area has no centre or radius")
        if not _finite(age) or not 0 <= age <= self.config.max_age_s:
            return MissionResult(REFUSED, "invalid or stale position age")
        seen = _field(area, "last_seen_at")
        if seen is not None and (not _finite(seen) or not 0 <= self.now() - seen <= self.config.max_age_s):
            return MissionResult(REFUSED, "position expired in transit or clocks disagree")
        if _field(area, "surface_assumed", False) is not False:
            return MissionResult(REFUSED, "the surface is uncertain")
        if not _finite(radius) or radius <= 0:
            return MissionResult(REFUSED, "invalid radius")
        item = _field(area, "item_id")
        if not isinstance(item, str) or not item.strip():
            return MissionResult(REFUSED, "missing item identity")
        for key in ("display_name", "surface_name"):
            value = _field(area, key)
            if value is not None and not isinstance(value, str):
                return MissionResult(REFUSED, "invalid name")
        for point in (centre, start_xy):
            try:
                x, y = point
            except (TypeError, ValueError):
                return MissionResult(REFUSED, "invalid coordinates")
            if (isinstance(point, dict) or not _finite(x) or not _finite(y)
                    or not 0 <= x <= self.room.width_m or not 0 <= y <= self.room.depth_m):
                return MissionResult(REFUSED, "coordinates outside the room")
        centre = (float(centre[0]), float(centre[1]))

        nearest = max(float(radius), self.config.standoff.min_standoff_m)
        grid = self.grid.without_disc(centre, nearest + _KEEP_OUT_PAD_M)
        start_cell = self.grid.nearest_free(start_xy)
        if start_cell is None:
            return MissionResult(REFUSED, "the robot's start position is not free floor")
        if not grid.is_free(start_cell):
            return MissionResult(REFUSED, "the robot is already inside the search area")

        goal = choose_goal(grid, reachable(grid, start_cell), centre, radius, self.config.standoff)
        if isinstance(goal, str):
            return MissionResult(REFUSED, goal)
        if not with_path:
            return goal, None, grid
        path = astar(grid, start_cell, goal.cell)
        if path is None:  # cannot happen if reachability is right; refuse rather than guess
            return MissionResult(REFUSED, "no path to the stand-off spot")
        return goal, path, grid

    def _drive(self, waypoints, yaw, goal_yaw, person, keep_going, check_target):
        cfg = self.config
        t = 0.0
        waited_steps = person_wait = target_wait = 0
        partial_wait = 0.0
        x, y = waypoints[0]
        trajectory = [(0.0, x, y)]
        headings = [yaw]
        index = 1
        step_len = cfg.max_speed_mps * cfg.dt_s
        turn_limit = cfg.max_yaw_rate_rps * cfg.dt_s
        while True:
            if t >= cfg.max_duration_s:
                status, reason = BLOCKED, "trip took too long"
                break
            at_goal = index == len(waypoints)
            turn = math.remainder(goal_yaw - yaw, math.tau)
            arriving = at_goal and turn == 0.0
            if keep_going is not None and (not arriving or check_target is not None) and not keep_going(t):
                status, reason = CANCELLED, "mission cancelled"
                break
            reason = check_target(t, arriving) if check_target is not None else None
            if reason == WAIT_FOR_TARGET:
                target_wait += 1
            else:
                target_wait = 0
                if reason is not None:
                    status = TARGET_LOST
                    break
                if arriving:
                    status = ARRIVED
                    break

            next_t = round(t + cfg.dt_s, 9)
            if next_t <= t:
                next_t = t + cfg.dt_s
            if next_t > cfg.max_duration_s:
                if target_wait:
                    partial_wait = cfg.max_duration_s - t
                trajectory.append((cfg.max_duration_s, x, y))
                headings.append(yaw)
                status, reason = BLOCKED, "trip took too long"
                break
            t = next_t
            if target_wait:
                waited_steps += 1
                trajectory.append((t, x, y))
                headings.append(yaw)
                if t < cfg.max_duration_s and target_wait * cfg.dt_s >= cfg.max_wait_s:
                    status, reason = TARGET_LOST, "Target confirmation timed out"
                    break
                continue

            # A turn uses the same proximity check with an unchanged position.
            nx, ny, ni = x, y, index
            budget = step_len
            while budget > 1e-12 and ni < len(waypoints):
                tx, ty = waypoints[ni]
                d = math.hypot(tx - nx, ty - ny)
                if d <= budget:
                    nx, ny, budget, ni = tx, ty, budget - d, ni + 1
                else:
                    nx += (tx - nx) * budget / d
                    ny += (ty - ny) * budget / d
                    budget = 0.0
            blocked = False
            if person is not None:
                try:
                    px, py = person.position(t)
                except (TypeError, ValueError, OSError):
                    status, reason = BLOCKED, "person in the way or invalid proximity data"
                    break
                if not _finite(px) or not _finite(py):
                    status, reason = BLOCKED, "person in the way or invalid proximity data"
                    break
                blocked = min(math.dist((x, y), (px, py)),
                              math.dist((nx, ny), (px, py))) <= cfg.stop_distance_m
            if blocked:
                waited_steps += 1
                person_wait += 1
            else:
                person_wait = 0
                if at_goal:
                    yaw = goal_yaw if abs(turn) <= turn_limit else yaw + math.copysign(turn_limit, turn)
                elif (nx, ny) != (x, y):
                    yaw = math.atan2(ny - y, nx - x)
                x, y, index = nx, ny, ni
            trajectory.append((t, x, y))
            headings.append(yaw)
            if t < cfg.max_duration_s and person_wait * cfg.dt_s >= cfg.max_wait_s:
                status, reason = BLOCKED, "person in the way or invalid proximity data"
                break
        return trajectory, headings, waited_steps * cfg.dt_s + partial_wait, status, reason
