import math

import numpy as np
import pytest

from rover import StandoffPolicy
from rover import goal_change
from rover.goal_change import GoalChange
from rover.planner import choose_goal
from rover.world import Grid, Room


SECOND = 1_000_000_000
ITEM = (1.0, 1.0)
START = (0.4, 1.0)
ORIGIN = (-0.013, 0.021)
RESOLUTION = 0.05


@pytest.fixture
def change():
    grid = Grid(Room("room", 2, 2, ())).without_disc(ITEM, 0.31)
    policy = StandoffPolicy(max_standoff_m=0.6)
    monitor = GoalChange(grid, ITEM, 0.30, policy)
    monitor.sent(choose_goal(grid, grid.free, ITEM, 0.30, policy), 10 * SECOND)
    return monitor


def observe(monitor, seconds, cost=99, *, costs=None):
    if costs is None:
        costs = np.zeros((40, 41), dtype=int)
    x, y = monitor.goals[-1].xy
    col = math.floor((x - ORIGIN[0]) / RESOLUTION)
    row = math.floor((y - ORIGIN[1]) / RESOLUTION)
    costs[row, col] = cost
    monitor.observe(int(seconds * SECOND), costs, ORIGIN, RESOLUTION)


def test_three_fresh_samples_and_three_simulated_seconds(change):
    for seconds in (9, 10, 10, 13, 12):
        observe(change, seconds)
    assert change.alternative(START) is None
    observe(change, 14, 100)
    assert change.alternative(START) is not None


@pytest.mark.parametrize("clear", [-1, 0, 98])
def test_crossing_and_clear_reset_the_timer(change, clear):
    for seconds in (10, 11, 12.99):
        observe(change, seconds)
    assert change.alternative(START) is None
    observe(change, 13, clear)
    assert change.alternative(START, failed=True) is None
    for seconds in (14, 15, 16):
        observe(change, seconds)
    assert change.alternative(START) is None
    observe(change, 17)
    assert change.alternative(START) is not None


def test_failed_goal_uses_only_current_blockage(change):
    observe(change, 9)
    assert change.alternative(START, failed=True) is None
    observe(change, 10)
    assert change.alternative(START) is None
    assert change.alternative(START, failed=True) is not None


def test_offset_map_barrier_inflated_start_and_extra_clearance(change):
    costs = np.full((40, 41), -1)
    costs[:, 16] = 100  # A full barrier between the start and the item.
    costs[19, 8] = 99  # The robot itself is inside inflation.
    observe(change, 10, costs=costs)
    goal = change.alternative(START, failed=True)
    assert goal is not None
    x, y = goal.xy
    assert change.grid.is_free(goal.cell)
    # Even the right edge of the room cell must leave 5 cm to the barrier.
    assert x + change.grid.cell_m / 2 + 0.05 <= ORIGIN[0] + 16 * RESOLUTION
    assert 0.30 <= math.dist(ITEM, goal.xy) <= 0.6
    assert goal.yaw_rad == pytest.approx(math.atan2(ITEM[1] - y, ITEM[0] - x))
    assert goal.distance_to_item_m == pytest.approx(math.dist(ITEM, goal.xy))
    # The closest eligible column is just to the left of the clearance band.
    assert x + change.grid.cell_m * 1.5 + 0.05 > ORIGIN[0] + 16 * RESOLUTION


def test_fine_costmap_barrier_between_room_cell_centres(change):
    costs = np.zeros((200, 200), dtype=int)
    costs[:, 60] = 99
    x, y = change.goals[-1].xy
    costs[int(y / 0.01), int(x / 0.01)] = 100
    change.observe(10 * SECOND, costs, (0, 0), 0.01)
    goal = change.alternative(START, failed=True)
    assert goal is not None
    assert goal.xy[0] < 0.55


def test_no_spot_within_limit_only_search_once_per_blockage(change, monkeypatch):
    costs = np.zeros((40, 41), dtype=int)
    costs[:, 7:] = 100
    for seconds in (10, 11, 13):
        observe(change, seconds, costs=costs)
    assert change.alternative((0.3, 1.0)) is None
    with monkeypatch.context() as patch:
        patch.setattr(goal_change, "reachable", lambda *_: pytest.fail("repeated search"))
        observe(change, 14)
        assert change.alternative(START) is None
    observe(change, 15, 0)
    for seconds in (16, 17, 19):
        observe(change, seconds)
    assert change.alternative(START) is not None


def test_three_changes_and_fresh_evidence_per_goal(change):
    for seconds in (10, 11, 12):
        observe(change, seconds)
        goal = change.alternative(START, failed=True)
        assert goal is not None
        change.sent(goal, (seconds + 1) * SECOND)
        assert change.alternative(START, failed=True) is None
    for seconds in (13, 14, 16):
        observe(change, seconds)
    assert change.alternative(START) is None
    assert change.alternative(START, failed=True) is None
    assert len(change.goals) == 4
