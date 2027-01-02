import math

import pytest

from rover.drive_checks import ObjectGaps
from rover.walker import Walker


WALK = dict(a=[0, 0], b=[1, 0], crossing=[0.5, 0], speed_mps=0.6,
            trigger_m=0.8, pause_s=1, crossings=4)


@pytest.mark.parametrize("heading", [0, 1.37, -2.8, math.pi])
def test_walk_in_body_frame(heading):
    walker = Walker(WALK)
    dt = 1 / 30
    x, y, yaw = 0, 0, heading
    ends, pauses = [], []
    for i in range(420):
        robot = [0.5, 0.81 if i < 10 else 0.8 if i == 10 else 9]
        vx, vy, omega = walker.update(i * dt, (x, y, yaw), robot)
        if i < 10 or walker.crossings_done == 4:
            assert (vx, vy, omega) == (0, 0, 0)
        elif vx or vy:
            assert math.hypot(vx, vy) == pytest.approx(0.6)
            if len(pauses) < len(ends):
                pauses.append(i - ends[-1])
        if walker.crossings_done > len(ends):
            ends.append(i)
            assert x == pytest.approx(len(ends) % 2, abs=0.6 * dt + 1e-9)
        x += dt * (vx * math.cos(yaw) - vy * math.sin(yaw))
        y += dt * (vx * math.sin(yaw) + vy * math.cos(yaw))
        yaw += omega * dt
        assert -0.021 <= x <= 1.021
        assert y == pytest.approx(0, abs=1e-8)
    assert len(ends) == 4
    assert pauses == [30, 30, 30]
    assert abs(math.remainder(yaw, math.tau)) == pytest.approx(math.pi, abs=0.12)


def test_correction_toward_line():
    walker = Walker(WALK)
    vx, vy, _ = walker.update(0, (0, 0.08, 0), (0.5, 0))
    assert vx > 0 and vy < 0


def moving_gaps():
    return ObjectGaps([dict(name="person", points=[[2, 4]]),
                       dict(name="chair", points=[[1, 0]])], person_origin=(2, 3, math.pi / 2))


def test_person_outline_moves_and_turns():
    gaps = moving_gaps()
    gaps.reset((0, 0, 0), (0, 1, -math.pi / 2), 0)
    assert gaps.person == 0
    assert not gaps.collided
    gaps.reset((0, 0, 0), (0, 1, 0), 0)
    assert gaps.person == pytest.approx(math.hypot(0.895, 0.915))
    assert gaps.closest == pytest.approx(0.895)


def test_waiting_contact_then_retreat_then_new_contact():
    gaps = moving_gaps()
    gaps.reset((0, 0, 0), (0, 1, math.pi), 0)
    gaps.update((0, 0, 0), (1.1, 0, math.pi), 0.2)
    assert not gaps.collided
    assert gaps.report()["person_walked_into_robot"] is True
    assert gaps.report()["robot_speed_at_contact_mps"] == 0
    assert gaps.report()["closest_person_gap_moving_m"] is None
    gaps.update((-0.01, 0, 0.04), (1.1, 0, math.pi), 0.3)
    gaps.update((-0.03, 0, 0), (1.1, 0, math.pi), 0.4)
    assert not gaps.collided
    gaps.update((-0.1, 0, 0), (1.1, 0, math.pi), 0.6)
    gaps.update((0, 0, 0), (1.1, 0, math.pi), 0.8)
    assert gaps.collided
    assert gaps.report()["robot_speed_at_contact_mps"] == pytest.approx(0.5)
    assert gaps.report()["closest_person_gap_moving_m"] == 0


@pytest.mark.parametrize("pose", [(0.01, 0, 0), (0, 0, 0.03)])
def test_contact_while_moving_or_turning(pose):
    gaps = moving_gaps()
    gaps.reset((0, 0, 0), (1.5, 0, math.pi), 0)
    gaps.update(pose, (1.1, 0, math.pi), 0.2)
    assert gaps.collided
    assert gaps.report()["closest_person_gap_moving_m"] == 0
    assert gaps.report()["robot_speed_at_contact_mps"] == pytest.approx(pose[0] / 0.2)


def test_object_contact_during_waiting_contact():
    gaps = moving_gaps()
    gaps.reset((0, 0, 0), (1.1, 0, math.pi), 0)
    assert not gaps.collided
    gaps.update((1, 0, 0), (2.1, 0, math.pi), 0.2)
    assert gaps.collided


def test_motion_window_counts_return_trip_and_wraps_yaw():
    gaps = moving_gaps()
    gaps.reset((0, 0, math.pi), (1.5, 0, math.pi), 0)
    gaps.update((0.01, 0, -math.pi), (1.5, 0, math.pi), 0.1)
    gaps.update((0, 0, math.pi), (1.1, 0, math.pi), 0.2)
    assert gaps.collided
    assert gaps.report()["robot_speed_at_contact_mps"] == pytest.approx(0.1)
    gaps.reset((0, 0, math.pi), (1.5, 0, math.pi), 0)
    gaps.update((0, 0, -math.pi), (1.1, 0, math.pi), 0.2)
    assert not gaps.collided
