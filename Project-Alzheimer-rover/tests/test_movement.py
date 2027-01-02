import math

import numpy as np
import pytest

from rover.movement import MovementGuard


STEP = math.radians(1)
ANGLES = np.arange(360) * STEP - math.pi


def scan(guard, stamp, ranges, pose=(0, 0, 0), start=-math.pi, step=STEP):
    guard.scan(stamp, pose, ranges, start, step, 0.1, 12)


def room_scan(rng, pose, legs, boxes=()):
    """Cast rays against circular legs, rectangular furniture and the room walls."""
    x, y, yaw = pose
    dx, dy = np.cos(ANGLES + yaw), np.sin(ANGLES + yaw)
    with np.errstate(divide="ignore"):
        ranges = np.minimum((3 - np.sign(dx) * x) / np.abs(dx),
                            (2 - np.sign(dy) * y) / np.abs(dy))
    for cx, cy, radius in legs:
        along = (cx - x) * dx + (cy - y) * dy
        across = (cx - x) * dy - (cy - y) * dx
        hit = (along > 0) & (np.abs(across) <= radius)
        ranges[hit] = np.minimum(ranges[hit], along[hit] - np.sqrt(radius**2 - across[hit]**2))
    for left, bottom, right, top in boxes:
        # Intersect the intervals inside the two pairs of parallel faces.
        with np.errstate(divide="ignore"):
            a, b = (left - x) / dx, (right - x) / dx
            c, d = (bottom - y) / dy, (top - y) / dy
        entry = np.maximum(np.minimum(a, b), np.minimum(c, d))
        exit_ = np.minimum(np.maximum(a, b), np.maximum(c, d))
        hit = (entry > 0) & (entry <= exit_)
        ranges[hit] = np.minimum(ranges[hit], entry[hit])
    return ranges + rng.normal(0, 0.01, ranges.size)


@pytest.mark.parametrize("motion", ["standing", "driving", "turning"])
@pytest.mark.parametrize("path", ["crossing", "behind"])
def test_notice_before_70cm(path, motion):
    guard = MovementGuard()
    rng = np.random.default_rng(19)
    for frame in range(40):
        t = frame / 10
        x = 0.2 * t if motion == "driving" else 0
        yaw = 0.8 * t if motion == "turning" else 0
        pose = (x, 0, yaw)
        if path == "crossing":
            legs = [(0.55 + offset, 1.8 - 0.6 * t, 0.08) for offset in (-0.11, 0.11)]
        else:
            legs = [(-1.8 + 0.6 * t, offset, 0.08) for offset in (-0.11, 0.11)]
        scan(guard, t, room_scan(rng, pose, legs), pose)
        distance = min(math.hypot(cx - x, cy) for cx, cy, _ in legs)
        if guard.holding(t):
            print(f"{path} {motion} {distance:.3f} m")
            assert distance > 0.7
            return
    pytest.fail("missed the moving legs")


@pytest.mark.parametrize("seed", [1, 19, 42])
def test_minute_in_static_room(seed):
    guard = MovementGuard()
    rng = np.random.default_rng(seed)
    legs = [(-1.1, 0.55, 0.08), (-0.88, 0.55, 0.08),
            (0.25, -0.44, 0.03), (0.8, -0.44, 0.03)]
    # A box and two wall sections with a gap. The far wall appears through the gap.
    boxes = [(1.2, 0.4, 1.8, 1.2), (-2.5, -0.8, -0.6, -0.7), (0.1, -0.8, 2.5, -0.7)]
    for frame in range(600):
        t = frame / 10
        # Drive past, turn at the box, drive back and turn beside the standing legs.
        x = -1.5 + 0.2 * (min(t, 15) - min(max(t - 23, 0), 15))
        yaw = 0.8 * (min(max(t - 15, 0), 8) + max(t - 38, 0))
        ranges = room_scan(rng, (x, 0, yaw), legs, boxes)
        # Alternate the error so consecutive poses differ by a full degree.
        yaw_error = STEP / 2 if frame % 2 else -STEP / 2
        scan(guard, t, ranges, (x, 0, yaw + yaw_error))
        assert not guard.holding(t), f"false detection at {t} s"


def test_hold_renewal_and_rewind():
    guard = MovementGuard()
    clear = np.full(360, np.inf)
    near = clear.copy()
    near[[0, 359]] = 0.9
    for start in (0, 1):
        scan(guard, start, clear)
        scan(guard, start + 0.1, clear)
        scan(guard, start + 0.4, near)
        assert guard.holding(start + 0.4)
    assert guard.holding(3.399)
    assert not guard.holding(3.4)
    for t in (4, 4.1):
        scan(guard, t, clear)
    scan(guard, 4.4, near)
    assert guard.holding(4.4)
    scan(guard, 0, near)
    assert not guard.holding(0)
    scan(guard, 0.4, near)
    assert not guard.holding(0.4)


@pytest.mark.parametrize("bad", [np.nan, -np.inf, 0.09, 13, 0.5, 1.01])
def test_one_uncertain_beam_prevents_confirmation(bad):
    guard = MovementGuard()
    clear = np.full(360, np.inf)
    scan(guard, 0, clear)
    clear[182] = bad
    scan(guard, 0.1, clear)
    clear[179:181] = 0.9
    scan(guard, 0.4, clear)
    assert not guard.holding(0.4)


@pytest.mark.parametrize("indices", [[180], [180, 182]])
def test_isolated_returns(indices):
    guard = MovementGuard()
    ranges = np.full(360, np.inf)
    scan(guard, 0, ranges)
    scan(guard, 0.1, ranges)
    ranges[indices] = 0.9
    scan(guard, 0.4, ranges)
    assert not guard.holding(0.4)


def test_outside_previous_view():
    guard = MovementGuard()
    for t in (0, 0.1):
        scan(guard, t, np.full(90, np.inf), start=0)
    ranges = np.full(360, np.inf)
    ranges[170:172] = 0.9
    scan(guard, 0.4, ranges)
    assert not guard.holding(0.4)


def test_repeated_end_bearing_is_one_return():
    guard = MovementGuard()
    ranges = np.full(360, np.inf)
    for t in (0, 0.1):
        scan(guard, t, ranges, step=math.tau / 359)
    ranges[[0, -1]] = 0.9
    scan(guard, 0.4, ranges, step=math.tau / 359)
    assert not guard.holding(0.4)
    ranges[1] = 0.9
    scan(guard, 0.5, ranges, step=math.tau / 359)
    assert guard.holding(0.5)
    assert not guard.holding(0.1)


def test_duplicate_stamp_is_one_observation():
    guard = MovementGuard()
    ranges = np.full(360, np.inf)
    scan(guard, 0, ranges)
    scan(guard, 0, ranges)
    ranges[180:182] = 0.9
    scan(guard, 0.4, ranges)
    assert not guard.holding(0.4)


@pytest.mark.parametrize("ages,expected", [
    ((0.25, 0.6), True), ((0.24, 0.5), False), ((0.4, 0.61), False),
])
def test_evidence_window(ages, expected):
    guard = MovementGuard()
    ranges = np.full(360, 1.12)
    for age in reversed(ages):
        scan(guard, 1 - age, ranges)
    ranges[180:182] = 1.0
    scan(guard, 1, ranges)
    assert guard.holding(1) == expected
