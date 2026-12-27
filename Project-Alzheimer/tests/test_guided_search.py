import numpy as np
import pytest

from perception.detection.base import Detection
from perception.geometry.guided_search import confirm_guided_pair, confirm_guided_views, guided_window
from perception.simulation import default_room


@pytest.fixture
def scene():
    room = default_room()
    point = room.point_on("dining_table", clearance_m=.05)
    source, target = [cam for cam in room.cameras.values() if cam.sees(point)][:2]
    return source, target, room.surface_model["dining_table"], point


def make_detection(camera, point, *, shift=(0, 0), timestamp=10., label="keys"):
    centre, _ = camera.project_one(point)
    centre += shift
    return Detection(camera.name, label, .9, [*(centre-5), *(centre+5)], timestamp)


def test_crop_contains_real_projection(scene):
    source, target, surface, point = scene
    pixel, _ = source.project_one(point)
    x0, y0, x1, y1 = guided_window(source, pixel, target, surface)
    x, y = target.project_one(point)[0]
    assert x0 <= x < x1 and y0 <= y < y1
    assert guided_window(source, pixel, target, surface, max_side_px=8) is None
    with pytest.raises(ValueError):
        guided_window(source, pixel, source, surface)


@pytest.mark.parametrize("camera_error", [False, True])
def test_confirmation_checks_geometry(scene, camera_error):
    source, target, surface, point = scene
    first = make_detection(source, point)
    second = make_detection(target, point, shift=(50, 70) if camera_error else (0, 0))
    fix = confirm_guided_pair(source, first, target, second, surface,
                              max_skew_s=.15, max_reprojection_px=3.)
    if camera_error:
        assert fix is None
    else:
        assert np.allclose(fix.point_world, point)


@pytest.mark.parametrize("changes", [{"timestamp": 10.2}, {"label": "phone"}])
def test_confirmation_rejects_stale_or_mismatched_boxes(scene, changes):
    source, target, surface, point = scene
    result = confirm_guided_pair(source, make_detection(source, point), target,
                                 make_detection(target, point, **changes), surface,
                                 max_skew_s=.15, max_reprojection_px=3.)
    assert result is None


def test_three_view_confirmation_checks_ambiguity_and_full_time_span():
    room = default_room()
    point = room.point_on("dining_table", clearance_m=.05)
    source, second, third = [camera for camera in room.cameras.values() if camera.sees(point)][:3]
    seed = make_detection(source, point)
    two = make_detection(second, point)
    three = make_detection(third, point)
    surface = room.surface_model["dining_table"]
    limits = dict(max_skew_s=.15, max_reprojection_px=3.)
    assert confirm_guided_views(source, seed, [(second, [two])], surface, **limits) is None
    fix = confirm_guided_views(source, seed, [(second, [two]), (third, [three])], surface, **limits)
    assert np.allclose(fix.point_world, point)
    alternative = make_detection(second, point, shift=(.4, -.1))
    assert confirm_guided_views(source, seed, [(second, [two, alternative]), (third, [three])],
                                surface, **limits) is None
    early = make_detection(second, point, timestamp=9.9)
    late = make_detection(third, point, timestamp=10.1)
    assert confirm_guided_views(source, seed, [(second, [early]), (third, [late])],
                                surface, **limits) is None


def test_coherent_lookalike_can_pass_geometry():
    room = default_room()
    object_like = room.point_on("dining_table", .25, .75, clearance_m=.04)
    source, *others = [camera for camera in room.cameras.values() if camera.sees(object_like)]
    views = [(camera, [make_detection(camera, object_like)]) for camera in others]
    accepted = confirm_guided_views(source, make_detection(source, object_like),
                                    views, room.surface_model["dining_table"],
                                    max_skew_s=.15, max_reprojection_px=3.)
    assert np.allclose(accepted.point_world, object_like)
