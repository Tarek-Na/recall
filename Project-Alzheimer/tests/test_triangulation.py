"""Multi-camera estimation -- spec §5's default path.

The key properties: it needs no height assumption, it reports how well the
views agree, and it refuses when the rays are too close to parallel for the
answer to mean anything.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.geometry.camera import Camera, CameraIntrinsics, Ray
from perception.geometry.errors import DegenerateGeometryError
from perception.geometry.frames import Pose
from perception.geometry.triangulation import (
    max_pairwise_angle_deg,
    triangulate_observations,
    triangulate_rays,
)


class TestExactIntersection:
    def test_two_rays_meeting_at_a_point(self):
        target = np.array([1.0, 2.0, 0.5])
        rays = [
            Ray(origin=[0.0, 0.0, 2.0], direction=target - np.array([0.0, 0.0, 2.0]), camera_name="a"),
            Ray(origin=[4.0, 0.0, 2.0], direction=target - np.array([4.0, 0.0, 2.0]), camera_name="b"),
        ]
        estimate = triangulate_rays(rays)
        assert np.allclose(estimate.point_world, target, atol=1e-12)
        assert estimate.ray_rms_distance_m == pytest.approx(0.0, abs=1e-12)

    def test_four_rays_meeting_at_a_point(self, ideal_room, rng):
        target = np.array([2.5, 2.0, 0.8])
        observations = ideal_room.observe(target)
        assert len(observations) == 4
        estimate = triangulate_observations(
            [(ideal_room.cameras[name], pixel) for name, pixel in observations]
        )
        assert np.allclose(estimate.point_world, target, atol=1e-9)
        assert estimate.n_cameras == 4

    def test_no_height_assumption_is_needed(self, ideal_room):
        # The whole argument for overlapping coverage: an object floating
        # 1.4 m up, on no surface at all, is still located correctly.
        target = np.array([2.5, 2.0, 1.4])
        observations = ideal_room.observe(target)
        estimate = triangulate_observations(
            [(ideal_room.cameras[name], pixel) for name, pixel in observations]
        )
        assert estimate.point_world[2] == pytest.approx(1.4, abs=1e-6)


class TestQualityFigures:
    def test_agreement_is_near_zero_for_consistent_views(self, ideal_room):
        observations = ideal_room.observe([2.5, 2.0, 0.75])
        estimate = triangulate_observations(
            [(ideal_room.cameras[name], pixel) for name, pixel in observations]
        )
        assert estimate.ray_rms_distance_m < 1e-9
        assert estimate.confidence > 0.95

    def test_disagreeing_views_produce_a_large_residual(self, ideal_room):
        # Two cameras pointed at genuinely different objects. The solver still
        # returns a point -- somewhere between them -- and the residual is the
        # only thing that reveals the association was wrong.
        cameras = [ideal_room.cameras["cam_sw"], ideal_room.cameras["cam_ne"]]
        first, _ = cameras[0].project_one([1.5, 1.5, 0.0])
        second, _ = cameras[1].project_one([3.5, 2.5, 0.0])
        estimate = triangulate_observations([(cameras[0], first), (cameras[1], second)])
        assert estimate.ray_rms_distance_m > 0.1
        assert estimate.confidence < 0.5

    def test_reprojection_error_is_reported(self, ideal_room):
        observations = ideal_room.observe([2.5, 2.0, 0.75])
        estimate = triangulate_observations(
            [(ideal_room.cameras[name], pixel) for name, pixel in observations]
        )
        assert estimate.reprojection_rms_px is not None
        assert estimate.reprojection_rms_px < 1e-3

    def test_noise_degrades_agreement_but_keeps_the_estimate_close(self, ideal_room, rng):
        target = np.array([2.5, 2.0, 0.75])
        observations = ideal_room.observe(target, noise_px=2.0, rng=rng)
        estimate = triangulate_observations(
            [(ideal_room.cameras[name], pixel) for name, pixel in observations]
        )
        assert estimate.ray_rms_distance_m > 0.0
        assert np.linalg.norm(estimate.point_world - target) < 0.10


class TestDegenerateRaises:
    """Spec §5: near-parallel rays must raise, not return a number."""

    def test_parallel_rays_raise(self):
        rays = [
            Ray(origin=[0.0, 0.0, 2.0], direction=[0.0, 0.0, -1.0], camera_name="a"),
            Ray(origin=[0.5, 0.0, 2.0], direction=[0.0, 0.0, -1.0], camera_name="b"),
        ]
        with pytest.raises(DegenerateGeometryError, match="separated by only"):
            triangulate_rays(rays)

    def test_nearly_parallel_rays_raise(self):
        # 1 degree apart. The linear system is solvable and returns a finite
        # point, but its position along the shared viewing direction is
        # essentially arbitrary.
        angle = np.radians(1.0)
        rays = [
            Ray(origin=[0.0, 0.0, 2.0], direction=[0.0, 0.0, -1.0], camera_name="a"),
            Ray(origin=[0.5, 0.0, 2.0],
                direction=[np.sin(angle), 0.0, -np.cos(angle)], camera_name="b"),
        ]
        with pytest.raises(DegenerateGeometryError):
            triangulate_rays(rays)

    def test_well_separated_rays_are_accepted(self):
        angle = np.radians(30.0)
        rays = [
            Ray(origin=[0.0, 0.0, 2.0], direction=[0.0, 0.0, -1.0], camera_name="a"),
            Ray(origin=[0.5, 0.0, 2.0],
                direction=[-np.sin(angle), 0.0, -np.cos(angle)], camera_name="b"),
        ]
        estimate = triangulate_rays(rays)
        assert estimate.max_pairwise_angle_deg == pytest.approx(30.0, abs=1e-6)

    def test_point_behind_a_camera_raises(self):
        # Rays pointing away from each other: the least-squares "intersection"
        # lies behind both origins.
        rays = [
            Ray(origin=[0.0, 0.0, 1.0], direction=[-1.0, 0.0, 0.2], camera_name="a"),
            Ray(origin=[2.0, 0.0, 1.0], direction=[1.0, 0.2, 0.0], camera_name="b"),
        ]
        with pytest.raises(DegenerateGeometryError, match="behind camera"):
            triangulate_rays(rays)

    def test_single_ray_is_refused_with_a_pointer_to_the_alternative(self):
        ray = Ray(origin=[0.0, 0.0, 2.0], direction=[0.0, 0.0, -1.0], camera_name="a")
        with pytest.raises(ValueError, match="resolve_pixel"):
            triangulate_rays([ray])

    def test_threshold_is_configurable(self):
        angle = np.radians(2.0)
        rays = [
            Ray(origin=[0.0, 0.0, 2.0], direction=[0.0, 0.0, -1.0], camera_name="a"),
            Ray(origin=[0.5, 0.0, 2.0],
                direction=[-np.sin(angle), 0.0, -np.cos(angle)], camera_name="b"),
        ]
        with pytest.raises(DegenerateGeometryError):
            triangulate_rays(rays)
        assert np.isfinite(
            triangulate_rays(rays, min_ray_angle_deg=0.5).point_world
        ).all()


class TestPairwiseAngle:
    def test_perpendicular_rays(self):
        rays = [
            Ray(origin=[0.0, 0.0, 0.0], direction=[1.0, 0.0, 0.0]),
            Ray(origin=[0.0, 0.0, 0.0], direction=[0.0, 1.0, 0.0]),
        ]
        assert max_pairwise_angle_deg(rays) == pytest.approx(90.0)

    def test_widest_pair_is_reported(self):
        rays = [
            Ray(origin=[0.0, 0.0, 0.0], direction=[1.0, 0.0, 0.0]),
            Ray(origin=[0.0, 0.0, 0.0], direction=[np.cos(np.radians(10.0)),
                                                   np.sin(np.radians(10.0)), 0.0]),
            Ray(origin=[0.0, 0.0, 0.0], direction=[np.cos(np.radians(70.0)),
                                                   np.sin(np.radians(70.0)), 0.0]),
        ]
        assert max_pairwise_angle_deg(rays) == pytest.approx(70.0, abs=1e-6)

    def test_single_ray_has_no_separation(self):
        assert max_pairwise_angle_deg([Ray(origin=[0.0, 0.0, 0.0], direction=[1.0, 0.0, 0.0])]) == 0.0


class TestWeights:
    def test_weights_pull_the_estimate_towards_the_trusted_ray(self):
        rays = [
            Ray(origin=[0.0, 0.0, 2.0], direction=[1.0, 0.0, -2.0], camera_name="a"),
            Ray(origin=[4.0, 0.0, 2.0], direction=[-1.0, 0.1, -2.0], camera_name="b"),
        ]
        balanced = triangulate_rays(rays)
        weighted = triangulate_rays(rays, weights=[100.0, 1.0])
        assert rays[0].distance_to_point(weighted.point_world) < rays[0].distance_to_point(
            balanced.point_world
        )

    def test_wrong_number_of_weights_is_rejected(self):
        rays = [
            Ray(origin=[0.0, 0.0, 2.0], direction=[1.0, 0.0, -2.0]),
            Ray(origin=[4.0, 0.0, 2.0], direction=[-1.0, 0.0, -2.0]),
        ]
        with pytest.raises(ValueError, match="weights"):
            triangulate_rays(rays, weights=[1.0])
