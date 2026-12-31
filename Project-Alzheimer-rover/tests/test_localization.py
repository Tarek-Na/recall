from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from experiments.localization_check import ANGLE_MIN, ANGLE_STEP, ray_cast, scene
from rover.localization import (Agreement, Alternative, LocalizationPolicy, ScanMap,
                                _distances, localized, localized_globally)


@pytest.fixture
def scan_map(tmp_path):
    # One occupied column at the east edge of a 4 m square, origin (-1, -2).
    pixels = np.full((40, 40), 254, dtype=np.uint8)
    pixels[:, -1] = 0
    pixels[0, 0] = 0
    (tmp_path / "scan.pgm").write_bytes(b"P5\n40 40\n255\n" + pixels.tobytes())
    path = tmp_path / "scan.yaml"
    path.write_text("image: scan.pgm\nresolution: 0.1\norigin: [-1, -2, 0]\n"
                    "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    return ScanMap.load(path)


def test_same_scan_at_true_pose_and_two_metres_away(scan_map):
    angles = np.linspace(-0.6, 0.6, 121)
    ranges = 1.95 / np.cos(angles)
    policy = LocalizationPolicy()
    for x, expected in [(1, True), (-1, False)]:
        result = scan_map.agreement(ranges, angles[0], angles[1] - angles[0],
                                    (x, 0, 0), range_min=0.1, range_max=12)
        assert result == Agreement(float(expected), 121)
        assert localized(result, policy) is expected


def test_first_pgm_row_is_north(scan_map):
    for y, expected in [(1.95, 1.0), (-1.95, 0.0)]:
        result = scan_map.agreement([1], 0, 1, (0.05, y, np.pi),
                                    range_min=0.1, range_max=12)
        assert result == Agreement(expected, 1)


def test_invalid_ranges_and_outside_endpoints(scan_map):
    ranges = [np.nan, np.inf, -np.inf, 0.09, 12.01, 0.1, 12]
    result = scan_map.agreement(ranges, 0, 0, (2.85, 0, 0), range_min=0.1, range_max=12)
    assert result == Agreement(0.5, 2)
    result = scan_map.agreement(ranges[:5], 0, 1, (1, 0, 0), range_min=0.1, range_max=12)
    assert result == Agreement(0.0, 0)
    assert not localized(result, LocalizationPolicy())


def test_tolerance_and_minimum_evidence(scan_map):
    result = scan_map.agreement([1.85], 0, 1, (1, 0, 0), range_min=0.1, range_max=12)
    assert result == Agreement(1.0, 1)
    policy = LocalizationPolicy(min_fraction=0.5)
    assert not localized(Agreement(1.0, 89), policy)
    assert localized(Agreement(0.5, 90), policy)
    assert not localized(Agreement(0.49, 90), policy)
    with pytest.raises(FrozenInstanceError):
        policy.min_beams = 1


@pytest.mark.parametrize("pose", [(np.nan, 0, 0), (0, np.inf, 0), (0, 0, -np.inf)])
def test_nonfinite_pose(scan_map, pose):
    with pytest.raises(ValueError):
        scan_map.agreement([], 0, 1, pose, range_min=0.1, range_max=12)


@pytest.mark.parametrize("kwargs", [
    {"min_fraction": -0.1}, {"min_fraction": 1.1}, {"min_fraction": np.nan},
    {"min_beams": 0}, {"min_beams": 1.5}, {"min_beams": True},
    {"tolerance_m": -1}, {"tolerance_m": np.inf}, {"tolerance_m": np.nan},
])
def test_invalid_policy(kwargs):
    with pytest.raises(ValueError):
        LocalizationPolicy(**kwargs)


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, True])
def test_invalid_advantage(value):
    with pytest.raises(ValueError):
        LocalizationPolicy(max_advantage=value)


def test_global_check_requires_absolute_pass_and_allows_exact_margin():
    policy = LocalizationPolicy(max_advantage=0.25)
    alternative = Alternative((1, 2, 0), 1.0)
    assert localized_globally(Agreement(0.75, 90), alternative, policy)
    assert not localized_globally(Agreement(0.74, 90), alternative, policy)
    assert not localized_globally(Agreement(0.75, 89), alternative, policy)


@pytest.mark.parametrize("truth, estimate", [
    ((0.8125, 0.2625, 0.4), (1.8125, 0.2625, 0.4)),
    ((1.1, 2.2625, 0.4), (3.9, 1.7375, 0.4 + np.pi)),
])
def test_example_room_global_check(truth, estimate):
    scan_map, _, rectangles = scene()
    scan = ray_cast(*truth, rectangles)
    args = (scan, ANGLE_MIN, ANGLE_STEP)
    limits = dict(range_min=0.1, range_max=12)
    policy = LocalizationPolicy()
    correct = scan_map.agreement(*args, truth, **limits)
    other = scan_map.better_elsewhere(*args, truth, **limits)
    assert other.fraction <= correct.fraction
    displacement = np.linalg.norm(np.subtract(other.pose[:2], truth[:2]))
    turn = (other.pose[2] - truth[2] + np.pi) % (2 * np.pi) - np.pi
    assert displacement >= 0.30 or abs(turn) >= np.deg2rad(20)
    assert localized_globally(correct, other, policy)

    wrong = scan_map.agreement(*args, estimate, **limits)
    better = scan_map.better_elsewhere(*args, estimate, **limits)
    assert localized(wrong, policy)
    assert not localized_globally(wrong, better, policy)
    assert scan_map.agreement(*args, better.pose, **limits).fraction == better.fraction
    assert np.linalg.norm(np.subtract(better.pose[:2], truth[:2])) < 0.10


def test_symmetric_rectangle_has_equal_alternative():
    occupied = np.ones((82, 102), dtype=bool)
    occupied[1:-1, 1:-1] = False
    scan_map = ScanMap(0.05, (-0.05, -0.05, 0), _distances(occupied, 0.05))
    walls = np.array([[-0.05, 0, 0, 4], [5, 5.05, 0, 4],
                      [0, 5, -0.05, 0], [0, 5, 4, 4.05]])
    pose = (1.3, 1.7, 0.31)
    args = (ray_cast(*pose, walls), ANGLE_MIN, ANGLE_STEP)
    limits = dict(range_min=0.1, range_max=12)
    agreement = scan_map.agreement(*args, pose, **limits)
    alternative = scan_map.better_elsewhere(*args, pose, **limits)
    assert alternative.fraction == agreement.fraction == 1.0
    assert localized_globally(agreement, alternative, LocalizationPolicy(max_advantage=0))


def test_search_uses_valid_returns_and_respects_rotated_map(scan_map):
    rotated = ScanMap(scan_map.resolution, (2, -1, np.pi / 2), scan_map.distances)
    args = ([np.nan, 1.95, np.inf, 12.1], 0, 0, (0, 1, np.pi / 2))
    limits = dict(range_min=0.1, range_max=12)
    other = rotated.better_elsewhere(*args, **limits)
    assert rotated.agreement(*args[:3], other.pose, **limits) == Agreement(1.0, 1)
    assert other.fraction == 1.0
    x, y, _ = other.pose
    row, col = int((2 - x) / 0.1), int((y + 1) / 0.1)
    assert rotated.distances[row, col] >= 0.10
    assert rotated.better_elsewhere([], *args[1:], **limits) == Alternative(None, 0.0)
