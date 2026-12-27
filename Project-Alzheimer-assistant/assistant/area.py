"""Where the robot should search: an area, never a bare point.

The perception server gives a position. This module turns it into a *search
area*: a centre on the floor plan and a radius around it. The robot (a
separate project) drives to a free spot near that area, never onto it -- the
item is on a table or a chair the robot cannot enter -- and says "it should be
around here".

The radius starts small, on purpose, and is a setting
(:attr:`AreaPolicy.radius_m`) so it can be widened as we measure how far off
real positions are. The default is built from what is measured in the
perception repository's ``results/RESULTS.md``:

* multi-view position error at 2 px of pixel noise: p95 2.1 cm;
* the store writes a new row only when an item moves 15 cm
  (``DEFAULT_MOVEMENT_THRESHOLD_M``), so a stored position can be up to 15 cm
  behind a nudged item without being wrong by the store's rules.

15 cm + a few cm of error gives the 0.20 m default. Below 0.15 m the area can
miss an item that was only nudged; ``experiments/area_coverage.py`` measures it.

No area is given when the evidence is weak -- the rule of the whole system is
that a confident wrong location is worse than none:

* the item has never been seen, or was seen and then went;
* it is not currently visible (the last sighting may be stale);
* its position rests on an *assumed* surface. A single camera guessing the
  wrong surface is off by a median 0.58 m and a p95 of 2.09 m (measured), far
  beyond any small search area.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from perception.storage.store import ItemStatus

DEFAULT_RADIUS_M = 0.20

# Reasons no area is given. The reply layer turns these into words.
NO_POSITION = "no_position"
GONE = "gone"
NOT_CURRENT = "not_current"
SURFACE_ASSUMED = "surface_assumed"


@dataclass(frozen=True)
class AreaPolicy:
    radius_m: float = DEFAULT_RADIUS_M
    """Search radius around the reported position, in metres."""
    require_visible: bool = True
    """Only give an area for an item the cameras can see now."""
    allow_assumed_surface: bool = False
    """Give an area for a single-camera position that depends on a guessed surface."""

    def __post_init__(self) -> None:
        if not np.isfinite(self.radius_m) or self.radius_m <= 0:
            raise ValueError("the search radius must be a positive number of metres")


@dataclass(frozen=True)
class SearchArea:
    """A place for the robot to go near. World frame, metres, Z up."""

    item_id: str
    centre_xy: tuple[float, float]
    height_m: float
    radius_m: float
    surface_name: str | None
    age_seconds: float
    """Always carried with the position, as everywhere in this system."""
    surface_assumed: bool = False
    display_name: str | None = None
    last_seen_at: float | None = None
    """What to call the item out loud, e.g. "your reading glasses"."""


@dataclass(frozen=True)
class NoArea:
    item_id: str
    reason: str


def search_area(status: ItemStatus, policy: AreaPolicy = AreaPolicy()) -> SearchArea | NoArea:
    """Where to search for an item, or why there is nowhere to send the robot."""
    if status.position_world is None:
        return NoArea(status.item_id, NO_POSITION)
    if (status.age_seconds is None or not np.isfinite(status.age_seconds)
            or status.age_seconds < 0 or not np.isfinite(status.position_world).all()):
        return NoArea(status.item_id, NOT_CURRENT)
    if status.disappeared_at is not None:
        return NoArea(status.item_id, GONE)
    if policy.require_visible and status.status != "visible":
        return NoArea(status.item_id, NOT_CURRENT)
    if status.surface_assumed and not policy.allow_assumed_surface:
        return NoArea(status.item_id, SURFACE_ASSUMED)
    x, y, z = (float(v) for v in status.position_world)
    return SearchArea(
        item_id=status.item_id,
        centre_xy=(x, y),
        height_m=z,
        radius_m=policy.radius_m,
        surface_name=status.surface_name,
        age_seconds=float(status.age_seconds),
        surface_assumed=status.surface_assumed,
        display_name=status.display_name,
        last_seen_at=status.last_seen_at,
    )
