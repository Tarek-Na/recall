import math
from dataclasses import dataclass

import numpy as np
import pytest

from rover import Mission, MissionConfig, SimulatedPerson, load_room
from rover.mission import ARRIVED, BLOCKED, CANCELLED, REFUSED, TARGET_LOST, WAIT_FOR_TARGET, phrase
from rover.planner import StandoffPolicy
from rover.world import Furniture, Grid, Room

DOCK = (3.2, 2.4)


@pytest.fixture(scope="module")
def room():
    return load_room()


@pytest.fixture(scope="module")
def mission(room):
    return Mission(room)


def area(xy, radius=0.2, surface="coffee_table", age=5.0, **extra):
    d = {"item_id": "glasses_reading", "centre_xy": xy, "radius_m": radius,
         "surface_name": surface, "age_seconds": age}
    d.update(extra)
    return d


def centre(piece):
    return ((piece.x_bounds[0] + piece.x_bounds[1]) / 2, (piece.y_bounds[0] + piece.y_bounds[1]) / 2)


def test_the_example_room_has_furniture(room):
    names = {piece.name for piece in room.furniture}
    assert {"coffee_table", "dining_table", "sideboard", "kitchen_counter"} <= names
    assert "floor" not in names


@pytest.mark.parametrize("name", ["coffee_table", "dining_table", "sideboard", "kitchen_counter"])
def test_an_item_on_every_surface_gets_a_safe_reachable_goal(room, mission, name):
    piece = next(p for p in room.furniture if p.name == name)
    item = centre(piece)
    result = mission.run(area(item, surface=name), start_xy=DOCK)
    assert result.status == ARRIVED, result.reason
    gx, gy = result.goal.xy
    assert room.furniture_at(gx, gy) is None
    d = math.hypot(gx - item[0], gy - item[1])
    assert 0.25 <= d <= 1.0
    # facing the item
    bearing = math.atan2(item[1] - gy, item[0] - gx)
    assert abs(math.remainder(bearing - result.goal.yaw_rad, 2 * math.pi)) < 1e-9
    # ends where it was sent
    assert math.dist(result.trajectory[-1][1:3], result.goal.xy) < 1e-6


def test_the_goal_respects_the_search_radius(room, mission):
    item = centre(next(p for p in room.furniture if p.name == "coffee_table"))
    result = mission.run(area(item, radius=0.6), start_xy=DOCK)
    assert result.status == ARRIVED
    assert math.dist(result.goal.xy, item) >= 0.6


def test_a_floor_item_is_never_driven_over(room, mission):
    item = (3.0, 3.0)
    result = mission.run(area(item, surface="floor"), start_xy=DOCK)
    assert result.status == ARRIVED
    closest = min(math.dist(p[1:3], item) for p in result.trajectory)
    assert closest >= 0.25 - 1e-9


def test_the_path_never_enters_furniture_or_walls(room, mission):
    grid = mission.grid
    for piece in room.furniture:
        result = mission.run(area(centre(piece), surface=piece.name), start_xy=DOCK)
        assert all(grid.is_free(cell) for cell in result.path)
        # every point actually driven keeps clear of furniture and walls
        for _, x, y in result.trajectory:
            assert all(p.distance(x, y) >= 0.14 for p in room.furniture)
            assert min(x, room.width_m - x, y, room.depth_m - y) >= 0.14


def test_a_missing_age_refuses_without_moving(mission):
    for bad in (area((1.2, 3.1), age=None), {k: v for k, v in area((1.2, 3.1)).items() if k != "age_seconds"}):
        result = mission.run(bad, start_xy=DOCK)
        assert result.status == REFUSED
        assert "age" in result.reason
        assert result.trajectory == [] and result.phrase is None


def test_an_area_wider_than_the_robot_can_point_to_refuses(mission):
    result = mission.run(area((1.2, 3.1), radius=1.5), start_xy=DOCK)
    assert result.status == REFUSED and result.trajectory == []


def test_a_boxed_in_item_refuses():
    # An item in the middle of a big table: every spot within 1 m is furniture.
    room = Room("box", 5.0, 4.0, (Furniture("big_table", (1.0, 4.0), (0.8, 3.2)),))
    result = Mission(room).run(area((2.5, 2.0), surface="big_table"), start_xy=(0.4, 0.4))
    assert result.status == REFUSED
    assert "no free floor spot" in result.reason
    assert result.trajectory == []


def test_an_unreachable_spot_refuses():
    # A wall of furniture splits the room; the item's side cannot be reached.
    room = Room("split", 5.0, 4.0, (Furniture("divider", (2.4, 2.6), (0.0, 4.0)),))
    result = Mission(room).run(area((4.0, 2.0), surface="floor"), start_xy=(1.0, 2.0))
    assert result.status == REFUSED


def test_it_stops_for_a_person_and_goes_on_when_they_leave(room):
    mission = Mission(room)
    item = centre(next(p for p in room.furniture if p.name == "coffee_table"))
    free_run = mission.run(area(item), start_xy=DOCK)
    # A person stands on the route for the first 20 s, then walks away.
    midpoint = free_run.trajectory[len(free_run.trajectory) // 3][1:3]
    person = SimulatedPerson(lambda t: midpoint if t < 20.0 else (4.8, 3.8))
    result = mission.run(area(item), start_xy=DOCK, person=person)
    assert result.status == ARRIVED
    assert result.waited_s > 0
    for t, x, y in result.trajectory:
        p = person.position(t)
        assert math.dist((x, y), p) > MissionConfig().stop_distance_m - 1e-9 or result_is_stationary(result, t)
    assert result.duration_s >= free_run.duration_s + result.waited_s - 0.2


def result_is_stationary(result, t):
    """True if the rover did not move during the step ending at time t."""
    times = [s[0] for s in result.trajectory]
    k = times.index(t)
    return k == 0 or result.trajectory[k][1:3] == result.trajectory[k - 1][1:3]


def test_a_person_who_never_moves_leaves_the_rover_waiting_not_pushing(room):
    mission = Mission(room, MissionConfig(max_wait_s=30.0))
    item = centre(next(p for p in room.furniture if p.name == "coffee_table"))
    free_run = mission.run(area(item), start_xy=DOCK)
    midpoint = free_run.trajectory[len(free_run.trajectory) // 3][1:3]
    result = mission.run(area(item), start_xy=DOCK, person=SimulatedPerson(lambda t: midpoint))
    assert result.status == BLOCKED
    assert result.phrase is None
    assert all(math.dist(p[1:3], midpoint) >= 0.5 - 1e-9 for p in result.trajectory[1:])


def test_it_never_goes_faster_than_the_limit(room):
    mission = Mission(room)
    result = mission.run(area((1.2, 3.1)), start_xy=DOCK)
    for (t0, x0, y0), (t1, x1, y1) in zip(result.trajectory, result.trajectory[1:]):
        assert math.hypot(x1 - x0, y1 - y0) <= MissionConfig().max_speed_mps * (t1 - t0) + 1e-9


@pytest.mark.parametrize("name, surface, expected", [
    ("your reading glasses", "coffee_table", "Your reading glasses should be around here, on the coffee table."),
    ("the TV remote", "sideboard", "The TV remote should be around here, on the sideboard."),
    ("wallet", None, "Your wallet should be around here."),
    ("your door keys", "floor", "Your door keys should be around here, on the floor."),
])
def test_the_phrase(name, surface, expected):
    assert phrase(name, surface) == expected


def test_the_phrase_has_no_pronouns():
    for name in ("your glasses", "your keys", "your phone"):
        words = set(phrase(name, "dining_table").lower().rstrip(".").replace(",", "").split())
        assert not words & {"it", "they", "them", "its", "their"}


def test_arrival_says_the_phrase(room, mission):
    result = mission.run(area((1.2, 3.1), display_name="your reading glasses"), start_xy=DOCK)
    assert result.phrase == "Your reading glasses should be around here, on the coffee table."


def test_a_dataclass_area_is_accepted(mission):
    @dataclass(frozen=True)
    class SearchArea:
        item_id: str
        centre_xy: tuple
        height_m: float
        radius_m: float
        surface_name: str
        age_seconds: float
    result = mission.run(SearchArea("phone_mobile", (2.0, 1.3), 0.75, 0.2, "dining_table", 3.0), start_xy=DOCK)
    assert result.status == ARRIVED
    assert result.phrase == "Your phone should be around here, on the dining table."


def test_a_start_inside_furniture_refuses(mission):
    assert mission.run(area((1.2, 3.1)), start_xy=(1.2, 3.1)).status == REFUSED


def test_grid_inflation_matches_the_robot():
    room = load_room()
    grid = Grid(room)
    assert grid.inflation_m == pytest.approx(0.19)
    assert not grid.free[grid.cell((0.1, 2.0))]  # too close to the west wall
    assert grid.free[grid.cell(DOCK)]


@pytest.mark.parametrize("bad", [
    {"age_seconds": -1}, {"age_seconds": float("nan")}, {"age_seconds": 11},
    {"radius_m": 0}, {"radius_m": float("inf")}, {"surface_assumed": True},
    {"centre_xy": (float("nan"), 2)}, {"centre_xy": (-0.01, 2)},
    {"centre_xy": (1,)}, {"age_seconds": True}, {"item_id": None},
])
def test_invalid_search_inputs_never_drive(mission, bad):
    request = area((1.2, 3.1))
    request.update(bad)
    result = mission.run(request, DOCK)
    assert result.status == REFUSED and not result.path and not result.phrase


def test_cancellation_before_departure_and_during_motion(mission):
    request = area((1.2, 3.1))
    for deadline in (0, 1):
        result = mission.run(request, DOCK, keep_going=lambda t: t < deadline)
        assert result.status == "cancelled" and result.phrase is None
        assert result.duration_s <= deadline
        assert result.trajectory[-1][1:] != result.goal.xy


def test_stop_if_occupancy_sensor_reports_invalid_data(mission):
    result = mission.run(area((1.2, 3.1)), DOCK, person=SimulatedPerson(lambda t: (float("nan"), 0)))
    assert result.status == BLOCKED
    assert result.phrase is None
    assert all((x, y) == DOCK for _, x, y in result.trajectory)


@pytest.mark.parametrize("target_first", [False, True])
def test_person_and_target_have_independent_wait_budgets(room, target_first):
    mission = Mission(room, MissionConfig(dt_s=1.0, max_wait_s=120.0))

    def check_target(t, arriving):
        if (t < 119 if target_first else t == 119):
            return WAIT_FOR_TARGET

    def position(t):
        blocked = t == 120 if target_first else t <= 119
        return DOCK if blocked else (4.8, 3.8)

    result = mission.run(area((1.2, 3.1)), DOCK, SimulatedPerson(position),
                         check_target=check_target)
    assert result.status == ARRIVED, result.reason
    assert result.waited_s == 120


def test_confirmation_resets_target_wait_even_while_person_blocks(room):
    mission = Mission(room, MissionConfig(dt_s=1.0, max_wait_s=2.0))
    person = SimulatedPerson(lambda t: DOCK if t == 2 else (4.8, 3.8))
    result = mission.run(area((1.2, 3.1)), DOCK, person,
                         check_target=lambda t, arriving: WAIT_FOR_TARGET if t in (0, 2) else None)
    assert result.status == ARRIVED
    assert result.waited_s == 3


def test_intermittent_blockage_hits_trip_limit(room):
    mission = Mission(room, MissionConfig(dt_s=0.1, max_wait_s=1.0, max_duration_s=0.55))
    person = SimulatedPerson(lambda t: DOCK if t in (0.1, 0.3, 0.5) else (4.8, 3.8))
    result = mission.run(area((1.2, 3.1)), DOCK, person)
    assert result.status == BLOCKED and result.reason == "trip took too long"
    assert result.duration_s == result.trajectory[-1][0] == 0.55
    assert result.phrase is None
    assert result.waited_s == pytest.approx(0.3)
    assert result.trajectory[-1][1:] == result.trajectory[-2][1:] != DOCK


def test_half_turn_before_arrival(room):
    cfg = MissionConfig(max_yaw_rate_rps=0.5)
    mission = Mission(room, cfg)
    request = area((1.2, 3.1))
    goal, _, _ = mission.plan(request, DOCK)
    start_yaw = goal.yaw_rad - math.pi
    checks = []
    result = mission.run(request, goal.xy, start_yaw_rad=start_yaw,
                         check_target=lambda t, arriving: checks.append((t, arriving)))
    assert result.status == ARRIVED
    assert len(result.headings) == len(result.trajectory)
    assert result.headings[0] == start_yaw
    assert result.yaw_rad == result.headings[-1] == pytest.approx(goal.yaw_rad, abs=1e-6)
    assert result.duration_s >= math.pi / cfg.max_yaw_rate_rps
    assert all(step[1:] == goal.xy for step in result.trajectory)
    assert checks == [(step[0], False) for step in result.trajectory[:-1]] + [(result.duration_s, True)]
    for before, after in zip(result.headings, result.headings[1:]):
        change = abs(math.remainder(after - before, math.tau))
        assert change <= cfg.max_yaw_rate_rps * cfg.dt_s + 1e-9


def test_turn_waits_for_person_and_target_then_can_be_cancelled(mission):
    request = area((1.2, 3.1))
    goal, _, _ = mission.plan(request, DOCK)
    person = SimulatedPerson(lambda t: goal.xy if t == 0.1 else (4.8, 3.8))
    result = mission.run(request, goal.xy, person, start_yaw_rad=goal.yaw_rad - 1,
                         check_target=lambda t, arriving: WAIT_FOR_TARGET if t == 0.2 else None,
                         keep_going=lambda t: t < 0.4)
    assert result.status == CANCELLED and result.phrase is None
    assert result.waited_s == pytest.approx(0.2)
    assert result.headings[:2] == [goal.yaw_rad - 1] * 2
    assert result.headings[2] == result.headings[3]
    assert result.yaw_rad == pytest.approx(goal.yaw_rad - 0.8)


def test_driving_tracks_step_direction(mission):
    result = mission.run(area((1.2, 3.1)), DOCK, start_yaw_rad=0.7)
    assert result.headings[0] == 0.7
    for previous, step, yaw in zip(result.trajectory, result.trajectory[1:], result.headings[1:]):
        if step[1:] != previous[1:]:
            assert yaw == pytest.approx(math.atan2(step[2] - previous[2], step[1] - previous[1]))
    assert result.yaw_rad == pytest.approx(result.goal.yaw_rad, abs=1e-6)


@pytest.mark.parametrize("field", ["max_duration_s", "max_yaw_rate_rps"])
@pytest.mark.parametrize("value", [0, -1, math.inf, math.nan])
def test_new_mission_limits_must_be_finite_and_positive(field, value):
    with pytest.raises(ValueError):
        MissionConfig(**{field: value})


@pytest.mark.parametrize("yaw", [math.inf, math.nan])
def test_invalid_start_heading_refuses_without_motion(mission, yaw):
    result = mission.run(area((1.2, 3.1)), DOCK, start_yaw_rad=yaw)
    assert result.status == REFUSED
    assert result.trajectory == result.headings == [] and result.yaw_rad is None


def test_it_can_leave_after_stopping_slightly_inside_the_safety_margin(room, mission):
    # Seen in the Gazebo simulation: the robot stopped 1 cm inside the margin
    # by the kitchen counter and every later trip was refused.
    counter = next(p for p in room.furniture if p.name == "kitchen_counter")
    start = (4.25, counter.y_bounds[1] + 0.17)
    assert not mission.grid.is_free(mission.grid.cell(start))
    result = mission.run(area((1.2, 3.1)), start_xy=start)
    assert result.status == ARRIVED
    for _, x, y in result.trajectory:
        assert all(p.distance(x, y) >= 0.14 for p in room.furniture)


def test_it_still_refuses_to_start_touching_furniture(room, mission):
    counter = next(p for p in room.furniture if p.name == "kitchen_counter")
    result = mission.run(area((1.2, 3.1)), start_xy=(4.25, counter.y_bounds[1] + 0.10))
    assert result.status == REFUSED and "start position" in result.reason


def test_the_simulated_robot_stops_when_commands_stop():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "sim" / "cmd_watchdog.py").read_text(encoding="utf-8")
    space = {}
    exec(source[source.index("class Watchdog"):source.index("class CommandWatchdog")], space)
    dog = space["Watchdog"](timeout_s=0.5)
    assert not dog.tick(0.0)  # never commanded: nothing to stop
    dog.command()
    assert not dog.tick(0.4)
    dog.command()  # a fresh command restarts the clock
    assert not dog.tick(0.8)
    assert dog.tick(1.0)  # silence: stop, once
    assert not dog.tick(1.1)
    dog.command()  # and drive again when commands return
    assert not dog.tick(1.5) and dog.tick(1.7)


def test_simulated_odometry_drifts_but_starts_exact():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "sim" / "drifting_odom.py").read_text(encoding="utf-8")
    # Only the ROS-free model is tested here: ROS is not installed on Windows.
    body = source[source.index("class DriftModel"):source.index("class DriftingOdometry")]
    space = {"math": math, "random": __import__("random")}
    exec(body, space)
    exact = space["DriftModel"](scale_x=0, scale_y=0, yaw_per_m=0, slip=0, yaw_slip=0)
    drifting = space["DriftModel"](seed=1)
    for step in range(101):
        pose = (3.2 - 0.02 * step, 2.4, 0.0)
        clean, noisy = exact.update(*pose), drifting.update(*pose)
        if step == 0:
            assert clean == noisy == (0.0, 0.0, 0.0)
    assert math.dist(clean[:2], (-2.0, 0.0)) < 1e-9
    assert 0.01 < math.dist(noisy[:2], clean[:2]) < 0.2
