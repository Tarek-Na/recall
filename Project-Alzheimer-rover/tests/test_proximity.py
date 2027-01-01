import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rover.proximity import STOP, ProximityGuard


ZERO = (0, 0, 0)
ANGLES = np.arange(360) * math.tau / 360


def scan(guard, ranges, time=0, pose=ZERO):
    guard.scan(time, pose, ranges, 0, math.tau / 360, 0.10, 8)


@pytest.mark.parametrize("axis,sign,turn", [
    (axis, sign, turn) for axis in (0, 1) for sign in (-1, 1) for turn in (0, 1)
])
def test_wall(axis, sign, turn):
    guard = ProximityGuard()
    direction = sign * (np.cos(ANGLES) if axis == 0 else np.sin(ANGLES))
    scan(guard, 0.20 / np.maximum(direction, 1e-9))
    command = (sign * 0.2 * (axis == 0), sign * 0.2 * (axis == 1), turn)
    safe = guard.limit(command, 0)
    assert abs(safe[axis]) < 0.2
    for t in np.arange(0.1, 1.01, 0.1):
        angle = t * safe[2]
        travel = abs(safe[axis]) * (math.sin(angle) / safe[2] if safe[2] else t)
        half = (0.105, 0.085)
        extent = half[axis] * math.cos(angle) + half[1-axis] * math.sin(angle)
        assert 0.20 - travel - extent >= 0.05


def test_slow_stop_and_back_out():
    guard = ProximityGuard()
    for distance, speed in [(0.36, 0.2), (0.27, 0.1), (0.21, 0.05), (0.18, 0), (0.13, 0)]:
        scan(guard, [distance])
        assert guard.limit((0.2, 0, 0), 0) == (speed, 0, 0)
    assert guard.limit((-0.2, 0, 0), 0) == (-0.2, 0, 0)
    assert guard.clearance == pytest.approx(0.025)


def test_turn_in_place_checks_swept_corners():
    guard = ProximityGuard()
    scan(guard, [0.15], 0, ZERO)
    assert guard.limit((0, 0, 1), 0) == ZERO


def test_overlapping_return_allows_reversing_but_not_deeper_contact():
    guard = ProximityGuard()
    scan(guard, [0.10])
    assert guard.limit((0.2, 0, 0), 0) == ZERO
    assert guard.limit((-0.2, 0, 0), 0) == (-0.2, 0, 0)


def test_full_circle_beams_refresh_near_returns_across_seam():
    guard = ProximityGuard()
    ranges = np.full(360, 0.17)
    for i in range(12):
        guard.scan(i / 10, ZERO, ranges, -math.pi, math.tau / 359, 0.10, 12)
    assert len(guard._near) == 360


def test_invalid_and_stale():
    guard = ProximityGuard()
    command = (0.2, 0, 0)
    assert guard.limit(command, 0) == ZERO
    scan(guard, [1, math.nan, math.inf, 0.09, 9])
    assert guard.limit(command, 0.5) == command
    assert guard.limit(command, 0.501) == ZERO
    for bad in (math.nan, math.inf, -math.inf):
        assert guard.limit((0, bad, 0), 0) == ZERO
    scan(guard, [])
    assert guard.limit(command, 0) == ZERO


@pytest.mark.parametrize("clear", [True, False])
def test_near_return_moves_with_odometry_until_cleared_or_expired(clear):
    guard = ProximityGuard()
    scan(guard, [0.15])
    ranges = np.full(360, np.inf)
    pose = (0.06, 0, math.pi / 2)
    scan(guard, ranges, 0.1, pose)
    assert guard.clearance == pytest.approx(0.005)
    assert guard.limit((0, -0.1, 0), 0.1) == ZERO
    assert guard.limit((0, 0.1, 0), 0.1) == (0, 0.1, 0)
    ranges[0] = 1
    if clear:
        ranges[270] = 1
    scan(guard, ranges, 0.6, pose)
    assert guard.limit((0, -0.1, 0), 0.6) == ((0, -0.1, 0) if clear else ZERO)
    scan(guard, ranges, 1.01, pose)
    assert guard.limit((0, -0.1, 0), 1.01) == (0, -0.1, 0)


def test_closed_loop_narrow_gap():
    guard = ProximityGuard()
    x, y = 0, 0.005
    rays = np.sin(ANGLES)
    for step in range(100):
        ranges = np.where(rays > 0, 0.15 - y, -0.15 - y) / np.where(rays == 0, 1e-9, rays)
        scan(guard, ranges, step / 10, (x, y, 0))
        vx, vy, _ = guard.limit((0.2, 0.04 if step < 20 else 0, 0), step / 10)
        x += vx / 10
        y += vy / 10
        assert 0.15 - abs(y) - 0.085 >= 0.05
    assert x > 1.5


def test_watchdog_rechecks_held_command_without_resetting_silence():
    # Exercise the callbacks with message doubles, as in the timing test.
    source = (Path(__file__).resolve().parents[1] / "sim" / "cmd_watchdog.py").read_text(encoding="utf-8")

    def twist():
        return SimpleNamespace(linear=SimpleNamespace(x=0, y=0), angular=SimpleNamespace(z=0))

    space = dict(math=math, Node=object, Twist=twist, STOP=STOP, ProximityGuard=ProximityGuard)
    exec(source[source.index("class Watchdog"):source.index("def main")], space)
    node = space["CommandWatchdog"].__new__(space["CommandWatchdog"])
    node.watchdog = space["Watchdog"]()
    node.guard = ProximityGuard()
    node.floor_guard = None
    node.blocked = node.moving = False
    node.pose = ZERO
    messages, warnings = [], []
    node.publisher = SimpleNamespace(publish=messages.append)
    node.get_logger = lambda: SimpleNamespace(warning=warnings.append)
    clock = SimpleNamespace(nanoseconds=0)
    node.get_clock = lambda: SimpleNamespace(now=lambda: clock)
    command = twist()
    command.linear.x = 0.2
    node.watchdog.tick(0)
    node.on_command(command)
    for ns, distance in [(100, 1), (200, 0.27), (300, 0.18), (400, 1)]:
        clock.nanoseconds = ns * 1000000
        header = SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=ns * 1000000))
        node.on_scan(SimpleNamespace(header=header, ranges=[distance], angle_min=0,
                                     angle_increment=0.01, range_min=0.1, range_max=8))
    assert [m.linear.x for m in messages] == [0, 0.2, 0.1, 0, 0.2]
    assert len(warnings) == 2 and "0.165 m" in warnings[-1]
    pose = SimpleNamespace(position=SimpleNamespace(x=0, y=0), orientation=SimpleNamespace(w=1, x=0, y=0, z=0))
    header.stamp.nanosec = 501000000
    node.on_odom(SimpleNamespace(header=header, pose=SimpleNamespace(pose=pose)))
    assert messages[-1].linear.x == 0
    node.on_scan(SimpleNamespace(header=header, ranges=[1], angle_min=0,
                                 angle_increment=0.01, range_min=0.1, range_max=8))
    assert len(messages) == 6

    node.floor_guard = ProximityGuard()
    node.floor_empty = False
    node.watchdog.tick(0.501)
    clock.nanoseconds = 501000000
    node.on_command(command)
    assert messages[-1].linear.x == 0
    floor = SimpleNamespace(header=header, ranges=[math.inf] * 360, angle_min=0,
                            angle_increment=math.tau / 360, range_min=0., range_max=4.)
    node.on_floor_scan(floor)
    assert messages[-1].linear.x == 0.2
    floor.ranges[0] = 0.30  # the floor margin is 3 cm wider than the lidar's
    node.on_floor_scan(floor)
    assert messages[-1].linear.x == 0.1
    node.on_scan(SimpleNamespace(header=header, ranges=[0.21], angle_min=0,
                                 angle_increment=0.01, range_min=0.1, range_max=8))
    assert messages[-1].linear.x == 0.05
    header.stamp.nanosec = 900000000
    node.on_scan(SimpleNamespace(header=header, ranges=[1], angle_min=0,
                                 angle_increment=0.01, range_min=0.1, range_max=8))
    node.on_odom(SimpleNamespace(header=header, pose=SimpleNamespace(pose=pose)))
    node.on_command(command)
    assert messages[-1].linear.x == 0.1
    header.stamp.sec, header.stamp.nanosec = 1, 2000000
    node.on_odom(SimpleNamespace(header=header, pose=SimpleNamespace(pose=pose)))
    assert messages[-1].linear.x == 0
