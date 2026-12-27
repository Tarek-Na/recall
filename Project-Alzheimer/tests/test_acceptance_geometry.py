"""Spec §9 acceptance criteria for the geometry stage, stated literally.

The other test modules test the pieces. This one exists so that "do the
acceptance criteria pass" is a question with a one-command answer:

    pytest tests/test_acceptance_geometry.py -v

Each test name is the criterion from the spec. The criteria covered here are
the geometry ones; storage and tracking criteria arrive with those stages.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.geometry.errors import DegenerateGeometryError
from perception.geometry.calibration import marker_corner_points, solve_camera_pose
from perception.geometry.camera import Ray
from perception.geometry.frames import rotation_angle_deg
from perception.geometry.surfaces import intersect_ray_with_plane
from perception.geometry.triangulation import triangulate_rays
from perception.geometry.uncertainty import (
    compare_single_and_multi_view,
    single_view_uncertainty,
)


class TestNoiseFreeRoundTrip:
    """"A noise-free round trip (world -> pixel -> world) recovers the point to
    sub-millimetre accuracy."
    """

    def test_round_trip_via_the_support_surface(self, room):
        # Single camera, correct surface, no noise. Every point on every
        # surface must come back to within a millimetre.
        estimator = room.estimator(pixel_noise_px=0.0)
        worst = 0.0
        checked = 0
        for surface_name, truth in room.sample_points_on_surfaces(per_surface=12):
            for name, pixel in room.observe(truth):
                fix = estimator.estimate([(name, pixel)])
                if fix.surface_name != surface_name:
                    # A genuinely ambiguous sightline -- covered by the
                    # ambiguity tests, not by this accuracy criterion.
                    continue
                worst = max(worst, float(np.linalg.norm(fix.point_world - truth)))
                checked += 1
        assert checked > 100, "not enough points were exercised to be meaningful"
        assert worst < 1e-3, f"worst single-view round-trip error {worst * 1000:.4f} mm"

    def test_round_trip_via_triangulation(self, room):
        estimator = room.estimator(pixel_noise_px=0.0)
        worst = 0.0
        checked = 0
        for _, truth in room.sample_points_on_surfaces(per_surface=12):
            observations = room.observe(truth)
            if len(observations) < 2:
                continue
            fix = estimator.estimate(observations)
            worst = max(worst, float(np.linalg.norm(fix.point_world - truth)))
            checked += 1
        assert checked > 50
        assert worst < 1e-3, f"worst multi-view round-trip error {worst * 1000:.4f} mm"

    def test_round_trip_for_objects_off_any_surface(self, ideal_room, rng):
        # Triangulation must not depend on the object resting on anything.
        estimator = ideal_room.estimator(pixel_noise_px=0.0)
        for _ in range(30):
            truth = rng.uniform([0.8, 0.8, 0.1], [4.2, 3.2, 1.6])
            observations = ideal_room.observe(truth)
            if len(observations) < 2:
                continue
            fix = estimator.estimate(observations)
            assert np.linalg.norm(fix.point_world - truth) < 1e-3


class TestPoseRecovery:
    """"Pose recovery from synthetic marker observations matches the known pose
    closely in both position and angle."
    """

    def test_position_and_angle_are_recovered(self, room):
        layout_points = np.vstack(
            [
                marker_corner_points(centre, 0.15)
                for centre in [
                    (0.50, 0.50), (2.50, 0.60), (4.40, 0.70),
                    (0.60, 3.40), (2.60, 3.30), (4.30, 3.50),
                ]
            ]
        )
        for name, camera in room.cameras.items():
            pixels, visible = camera.project(layout_points)
            if visible.sum() < 8:
                continue
            result = solve_camera_pose(
                layout_points[visible], pixels[visible], camera.intrinsics, camera_name=name
            )
            position_error = float(
                np.linalg.norm(result.pose.camera_position_world - camera.position_world)
            )
            angle_error = rotation_angle_deg(
                result.pose.R_cam_from_world, camera.pose.R_cam_from_world
            )
            assert position_error < 1e-4, f"{name}: {position_error * 1000:.3f} mm"
            assert angle_error < 1e-3, f"{name}: {angle_error:.5f} deg"


class TestDegenerateGeometryRaises:
    """"Degenerate geometry raises rather than returning a plausible wrong
    answer."
    """

    def test_grazing_ray_against_a_surface(self):
        ray = Ray(origin=[0.0, 0.0, 1.0],
                  direction=[np.cos(np.radians(2.0)), 0.0, -np.sin(np.radians(2.0))])
        with pytest.raises(DegenerateGeometryError):
            intersect_ray_with_plane(ray, 0.0)

    def test_intersection_behind_the_camera(self):
        ray = Ray(origin=[0.0, 0.0, 1.0], direction=[0.0, 0.0, 1.0])
        with pytest.raises(DegenerateGeometryError):
            intersect_ray_with_plane(ray, 0.0)

    def test_near_parallel_rays_in_a_multi_camera_estimate(self):
        angle = np.radians(0.5)
        rays = [
            Ray(origin=[0.0, 0.0, 2.0], direction=[0.0, 0.0, -1.0], camera_name="a"),
            Ray(origin=[0.4, 0.0, 2.0],
                direction=[np.sin(angle), 0.0, -np.cos(angle)], camera_name="b"),
        ]
        with pytest.raises(DegenerateGeometryError):
            triangulate_rays(rays)

    def test_a_plausible_number_is_genuinely_available(self):
        # The point of the criterion: these cases do not fail naturally. With
        # the guard relaxed, the grazing intersection returns an ordinary
        # finite coordinate that nothing about its value marks as wrong.
        ray = Ray(origin=[0.0, 0.0, 1.0],
                  direction=[np.cos(np.radians(2.0)), 0.0, -np.sin(np.radians(2.0))])
        point, _ = intersect_ray_with_plane(ray, 0.0, min_elevation_deg=0.1)
        assert np.all(np.isfinite(point))
        assert point[0] > 25.0  # 28.6 m away, from a ray that looks fine


class TestUncertaintyGrowsWithNoise:
    """"Reported uncertainty grows with assumed measurement noise."
    """

    def test_monotonic_in_pixel_noise(self, room):
        camera = room.cameras["cam_sw"]
        floor = room.surface_model["floor"]
        pixel, visible = camera.project_one([2.5, 2.0, 0.0])
        assert visible
        sigmas = [
            single_view_uncertainty(camera, pixel, floor, noise).sigma_horizontal_m
            for noise in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
        ]
        assert sigmas == sorted(sigmas)
        assert all(np.isfinite(sigmas))


class TestMultiViewBeatsSingleView:
    """"A multi-camera estimate beats a single-camera one on the same noisy
    input."
    """

    @pytest.mark.slow
    def test_median_and_p95_error_are_both_lower(self, room, rng):
        cameras = [room.cameras["cam_sw"], room.cameras["cam_ne"]]
        result = compare_single_and_multi_view(
            cameras,
            [2.5, 2.0, 0.75],
            room.surface_model["dining_table"],
            pixel_noise_px=2.0,
            samples=800,
            rng=rng,
        )
        assert result["multi_view"]["median_m"] < result["single_view"]["median_m"]
        assert result["multi_view"]["p95_m"] < result["single_view"]["p95_m"]
        assert result["improvement_factor"] > 1.0
