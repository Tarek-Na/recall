"""The estimator's policy -- spec §5's "multi-camera path as the default".

These tests are about *which method gets used* and *what the fix says about
itself*, rather than about the arithmetic, which the other modules cover.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.geometry.errors import DegenerateGeometryError
from perception.geometry.estimator import (
    METHOD_MULTI_VIEW,
    METHOD_SINGLE_VIEW,
    PositionEstimator,
    nearest_surface,
)


class TestMethodSelection:
    def test_two_observations_use_triangulation(self, ideal_room):
        estimator = ideal_room.estimator()
        truth = np.array([2.5, 2.0, 0.75])
        observations = ideal_room.observe(truth)[:2]
        fix = estimator.estimate(observations)
        assert fix.method == METHOD_MULTI_VIEW
        assert fix.surface_assumed is False
        assert np.allclose(fix.point_world, truth, atol=1e-6)

    def test_one_observation_uses_the_surface_model(self, ideal_room):
        estimator = ideal_room.estimator()
        truth = ideal_room.point_on("dining_table", 0.5, 0.5)
        observations = ideal_room.observe(truth)[:1]
        fix = estimator.estimate(observations)
        assert fix.method == METHOD_SINGLE_VIEW
        assert fix.surface_assumed is True
        assert fix.surface_name == "dining_table"

    def test_multi_view_is_preferred_even_when_a_surface_would_work(self, ideal_room):
        # Spec §5.1: multi-camera is the default, not a fallback. An object
        # sitting squarely on a known table must still be triangulated.
        estimator = ideal_room.estimator()
        truth = ideal_room.point_on("dining_table", 0.5, 0.5)
        fix = estimator.estimate(ideal_room.observe(truth))
        assert fix.method == METHOD_MULTI_VIEW

    def test_degenerate_triangulation_falls_back_to_a_single_view(self, ideal_room):
        # Two cameras whose rays are nearly parallel. Triangulation is refused,
        # so the estimator must still produce something rather than failing.
        estimator = ideal_room.estimator(min_ray_angle_deg=179.0)
        truth = ideal_room.point_on("dining_table", 0.5, 0.5)
        fix = estimator.estimate(ideal_room.observe(truth))
        assert fix.method == METHOD_SINGLE_VIEW
        assert fix.quality["fell_back_from_multi_view"] is True

    def test_the_fallback_picks_the_steepest_ray(self, ideal_room):
        # The support-plane error scales as 1/tan(elevation), so the camera
        # looking most steeply down is the least-bad single view.
        estimator = ideal_room.estimator(min_ray_angle_deg=179.0)
        truth = ideal_room.point_on("kitchen_counter", 0.5, 0.5)
        observations = ideal_room.observe(truth)
        elevations = {
            name: abs(ideal_room.cameras[name].pixel_to_ray(pixel).elevation_deg)
            for name, pixel in observations
        }
        fix = estimator.estimate(observations)
        assert fix.camera_names[0] == max(elevations, key=elevations.get)


class TestFixContents:
    def test_contributing_cameras_are_recorded(self, ideal_room):
        # Spec §6 requires storage to record "which cameras contributed".
        estimator = ideal_room.estimator()
        observations = ideal_room.observe([2.5, 2.0, 0.75])
        fix = estimator.estimate(observations)
        assert set(fix.camera_names) == {name for name, _ in observations}
        assert fix.n_cameras == len(observations)

    def test_multi_view_labels_the_surface_without_assuming_it(self, ideal_room):
        estimator = ideal_room.estimator()
        truth = ideal_room.point_on("dining_table", 0.5, 0.5)
        fix = estimator.estimate(ideal_room.observe(truth))
        assert fix.surface_name == "dining_table"
        # The distinction that matters when reading the record back later.
        assert fix.surface_assumed is False

    def test_an_object_in_mid_air_gets_no_surface_label(self, ideal_room):
        # Being carried. Snapping it to the nearest surface would invent a fact.
        estimator = ideal_room.estimator()
        fix = estimator.estimate(ideal_room.observe([2.5, 2.0, 1.30]))
        assert fix.method == METHOD_MULTI_VIEW
        assert fix.surface_name is None

    def test_quality_carries_the_diagnostics_for_the_report(self, ideal_room):
        estimator = ideal_room.estimator()
        fix = estimator.estimate(ideal_room.observe([2.5, 2.0, 0.75]))
        assert "ray_rms_distance_m" in fix.quality
        assert "max_pairwise_angle_deg" in fix.quality
        assert "reprojection_rms_px" in fix.quality

    def test_describe_reads_like_an_answer_to_a_person(self, ideal_room):
        estimator = ideal_room.estimator()
        truth = ideal_room.point_on("kitchen_counter", 0.5, 0.5)
        text = estimator.estimate(ideal_room.observe(truth)).describe()
        assert "kitchen_counter" in text
        assert "confidence" in text

    def test_confidence_is_clamped_to_the_unit_interval(self, ideal_room):
        estimator = ideal_room.estimator()
        fix = estimator.estimate(ideal_room.observe([2.5, 2.0, 0.75]))
        assert 0.0 <= fix.confidence <= 1.0


class TestRefusal:
    def test_no_observations_is_a_programming_error(self, ideal_room):
        with pytest.raises(ValueError, match="at least one observation"):
            ideal_room.estimator().estimate([])

    def test_unknown_camera_name_is_refused(self, ideal_room):
        with pytest.raises(KeyError, match="no calibrated camera"):
            ideal_room.estimator().estimate([("cam_attic", [100.0, 100.0])])

    def test_unresolvable_observation_raises_rather_than_guessing(self, ideal_room):
        # A pixel on the horizon: the ray grazes every surface. Spec §1 wants
        # "I don't know" to be easy, and this is how it arrives.
        estimator = ideal_room.estimator()
        camera = ideal_room.cameras["cam_sw"]
        with pytest.raises(DegenerateGeometryError):
            estimator.estimate([("cam_sw", [camera.intrinsics.cx, 0.0])])

    def test_estimator_with_no_cameras_is_refused(self, ideal_room):
        from perception.geometry.surfaces import SurfaceModel

        with pytest.raises(ValueError, match="at least one calibrated camera"):
            PositionEstimator(cameras={}, surface_model=SurfaceModel.floor_only())


class TestNearestSurface:
    def test_a_point_on_a_table_is_labelled_with_it(self, room):
        assert nearest_surface([2.0, 1.3, 0.76], room.surface_model).name == "dining_table"

    def test_a_point_well_above_everything_is_unlabelled(self, room):
        assert nearest_surface([2.0, 1.3, 1.60], room.surface_model) is None

    def test_a_point_outside_a_surface_extent_falls_through_to_the_floor(self, room):
        assert nearest_surface([4.5, 3.5, 0.02], room.surface_model).name == "floor"

    def test_a_point_under_a_table_is_not_labelled_as_on_it(self, room):
        # Under the dining table but above the floor by more than tolerance.
        assert nearest_surface([2.0, 1.3, 0.40], room.surface_model) is None


class TestCoverage:
    def test_room_centre_is_multi_camera(self, room):
        estimator = room.estimator()
        assert len(estimator.coverage_at([2.5, 2.0, 0.0])) >= 2

    def test_coverage_map_reports_the_overlap_fraction(self, room):
        coverage = room.coverage_map(height_m=0.75, step_m=0.5)
        assert 0.0 <= coverage["fraction_multi_view"] <= 1.0
        assert coverage["mean_cameras"] > 0.0
        # Four corner cameras aimed at the centre should give the great
        # majority of the room to the multi-view path.
        assert coverage["fraction_multi_view"] > 0.6
