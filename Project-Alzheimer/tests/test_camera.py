"""Projection and its inverse -- spec §5's "convert a pixel to a position".

The central property here is that ``project`` and ``pixel_to_ray`` are exact
inverses of one another up to the depth that a single view cannot recover. If
they are not, every downstream number is wrong by an amount no amount of
tracking or filtering will remove.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.geometry.camera import Camera, CameraIntrinsics, Ray
from perception.geometry.frames import Pose


class TestIntrinsics:
    def test_from_fov_produces_the_requested_field_of_view(self):
        intrinsics = CameraIntrinsics.from_fov(1280, 720, 100.0)
        assert intrinsics.horizontal_fov_deg == pytest.approx(100.0, abs=1e-6)
        assert intrinsics.vertical_fov_deg < intrinsics.horizontal_fov_deg

    def test_principal_point_defaults_to_the_image_centre(self):
        intrinsics = CameraIntrinsics.from_fov(1280, 720, 90.0)
        assert intrinsics.cx == pytest.approx(639.5)
        assert intrinsics.cy == pytest.approx(359.5)

    @pytest.mark.parametrize("fx, fy", [(0.0, 100.0), (-1.0, 100.0), (100.0, 0.0)])
    def test_non_positive_focal_length_is_rejected(self, fx, fy):
        with pytest.raises(ValueError, match="focal lengths"):
            CameraIntrinsics(fx=fx, fy=fy, cx=10.0, cy=10.0, width=20, height=20)

    def test_wrong_number_of_distortion_coefficients_is_rejected(self):
        with pytest.raises(ValueError, match="distortion"):
            CameraIntrinsics(
                fx=100.0, fy=100.0, cx=10.0, cy=10.0, width=20, height=20,
                distortion=np.zeros(3),
            )

    def test_round_trip_through_a_dict(self):
        intrinsics = CameraIntrinsics.from_fov(
            1280, 720, 100.0, distortion=[-0.12, 0.02, 0.0, 0.0, 0.0]
        )
        restored = CameraIntrinsics.from_dict(intrinsics.to_dict())
        assert restored.K == pytest.approx(intrinsics.K)
        assert restored.distortion == pytest.approx(intrinsics.distortion)


class TestProjection:
    def test_point_on_the_optical_axis_lands_on_the_principal_point(self):
        intrinsics = CameraIntrinsics.from_fov(1280, 720, 90.0)
        camera = Camera("test", intrinsics, Pose.look_at([0.0, 0.0, 2.0], [2.0, 0.0, 0.0]))
        pixel, visible = camera.project_one([2.0, 0.0, 0.0])
        assert visible
        assert pixel[0] == pytest.approx(intrinsics.cx, abs=1e-6)
        assert pixel[1] == pytest.approx(intrinsics.cy, abs=1e-6)

    def test_points_behind_the_camera_are_marked_invisible(self, ideal_room):
        # A pinhole projection of a point behind the camera produces a
        # perfectly ordinary-looking in-frame pixel. Nothing about the number
        # reveals the problem, which is why the visibility mask exists.
        camera = ideal_room.cameras["cam_sw"]
        behind = camera.position_world - 2.0 * camera.pose.optical_axis_world
        _, visible = camera.project_one(behind)
        assert not visible

    def test_points_outside_the_image_are_marked_invisible(self, ideal_room):
        camera = ideal_room.cameras["cam_sw"]
        _, visible = camera.project_one([50.0, 50.0, 0.0])
        assert not visible

    def test_room_centre_is_visible_from_every_camera(self, room):
        centre = np.array([2.5, 2.0, 0.0])
        for name, camera in room.cameras.items():
            assert camera.sees(centre), f"{name} cannot see the middle of the room"

    def test_batch_projection_matches_single_projection(self, room, rng):
        points = rng.uniform([0.5, 0.5, 0.0], [4.5, 3.5, 1.0], size=(15, 3))
        camera = room.cameras["cam_ne"]
        pixels, visible = camera.project(points)
        for index, point in enumerate(points):
            one_pixel, one_visible = camera.project_one(point)
            assert bool(visible[index]) == one_visible
            if one_visible:
                assert pixels[index] == pytest.approx(one_pixel)


class TestPixelToRay:
    def test_ray_starts_at_the_camera_centre(self, room):
        camera = room.cameras["cam_sw"]
        ray = camera.pixel_to_ray([640.0, 360.0])
        assert np.allclose(ray.origin, camera.position_world)

    def test_ray_direction_is_a_unit_vector(self, room):
        ray = room.cameras["cam_nw"].pixel_to_ray([100.0, 600.0])
        assert np.linalg.norm(ray.direction) == pytest.approx(1.0)

    def test_corner_cameras_look_downward(self, room):
        # Every camera is mounted at 2.6 m aimed at the floor centre, so the
        # ray through the principal point must descend.
        for name, camera in room.cameras.items():
            ray = camera.pixel_to_ray([camera.intrinsics.cx, camera.intrinsics.cy])
            assert ray.elevation_deg < 0.0, f"{name} is not looking downward"

    def test_ray_passes_through_the_point_that_produced_the_pixel(self, room, rng):
        # The roundtrip property, stated as a distance: the ray must pass
        # through the original 3D point, not merely near it.
        camera = room.cameras["cam_se"]
        points = rng.uniform([0.5, 0.5, 0.0], [4.5, 3.5, 1.2], size=(25, 3))
        for point in points:
            pixel, visible = camera.project_one(point)
            if not visible:
                continue
            ray = camera.pixel_to_ray(pixel)
            assert ray.distance_to_point(point) < 1e-6

    def test_undistortion_inverts_distortion(self, room, rng):
        # Distort-then-undistort must be the identity to well below the
        # detector's own noise, or the lens model quietly biases every
        # position.
        camera = room.cameras["cam_sw"]
        assert camera.intrinsics.has_distortion
        points = rng.uniform([0.5, 0.5, 0.0], [4.5, 3.5, 1.0], size=(20, 3))
        for point in points:
            pixel, visible = camera.project_one(point)
            if not visible:
                continue
            normalised = camera.pixel_to_normalised(pixel)[0]
            in_camera = camera.pose.world_to_camera(point)[0]
            expected = in_camera[:2] / in_camera[2]
            assert normalised == pytest.approx(expected, abs=1e-9)


class TestRay:
    def test_point_at_moves_along_the_direction(self):
        ray = Ray(origin=[0.0, 0.0, 2.0], direction=[0.0, 0.0, -1.0])
        assert np.allclose(ray.point_at(2.0), [0.0, 0.0, 0.0])

    def test_distance_to_point_is_perpendicular(self):
        ray = Ray(origin=[0.0, 0.0, 0.0], direction=[1.0, 0.0, 0.0])
        assert ray.distance_to_point([5.0, 3.0, 0.0]) == pytest.approx(3.0)

    def test_zero_length_direction_is_rejected(self):
        with pytest.raises(ValueError, match="zero length"):
            Ray(origin=[0.0, 0.0, 0.0], direction=[0.0, 0.0, 0.0])

    def test_direction_is_normalised_on_construction(self):
        ray = Ray(origin=[0.0, 0.0, 0.0], direction=[0.0, 0.0, -7.0])
        assert np.linalg.norm(ray.direction) == pytest.approx(1.0)
        assert ray.elevation_deg == pytest.approx(-90.0)
