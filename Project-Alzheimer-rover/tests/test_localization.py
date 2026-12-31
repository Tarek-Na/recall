from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from rover.localization import Agreement, LocalizationPolicy, ScanMap, localized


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
