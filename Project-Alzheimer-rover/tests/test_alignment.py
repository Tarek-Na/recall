import math

import pytest

from rover.alignment import MapAlignment
from rover.planner import Goal


WORLD = [(0, 0), (4, 0), (0, 3), (4, 3)]


def test_rotates_position_and_heading_together():
    transform = MapAlignment.fit(WORLD, [(5-y, 2+x) for x, y in WORLD], tolerance_m=.01)
    pose = transform.pose(Goal((1, 2), math.pi/2, .4, (1, 2)))
    assert pose["frame_id"] == "map"
    assert (pose["x"], pose["y"]) == pytest.approx((3, 3))
    assert abs(pose["qz"]) == pytest.approx(1)
    assert pose["qw"] == pytest.approx(0, abs=1e-10)


@pytest.mark.parametrize("bad", [
    WORLD[:2], [(x, 0) for x, y in WORLD], [(x, -y) for x, y in WORLD],
    [(100*x, 100*y) for x, y in WORLD], WORLD[:3]+[(4, 3.3)],
    WORLD[:3]+[(math.nan, 3)]
])
def test_refuses_bad_map(bad):
    with pytest.raises(ValueError):
        MapAlignment.fit(WORLD, bad, tolerance_m=.02)
