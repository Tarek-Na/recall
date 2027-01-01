"""Frame conventions -- spec §4.

These are the tests that catch a transform being stored in the wrong
direction. That error does not crash; it puts objects in mirror-image
positions that look entirely reasonable until someone measures one.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.geometry.frames import (
    Pose,
    elevation_deg,
    is_rotation_matrix,
    normalise,
    orthonormalise,
    rotation_angle_deg,
)


class TestRotationValidation:
    def test_identity_is_a_rotation(self):
        assert is_rotation_matrix(np.eye(3))

    def test_reflection_is_rejected(self):
        # Determinant -1: orthonormal but improper. Accepting this would mirror
        # the world, which is the classic silent handedness bug.
        reflection = np.diag([1.0, 1.0, -1.0])
        assert not is_rotation_matrix(reflection)
        with pytest.raises(ValueError, match="proper rotation"):
            Pose(reflection, np.zeros(3))

    def test_scaled_matrix_is_rejected(self):
        assert not is_rotation_matrix(2.0 * np.eye(3))

    def test_orthonormalise_repairs_drift(self, rng):
        base = Pose.look_at([1.0, 1.0, 2.0], [3.0, 3.0, 0.0]).R_cam_from_world
        drifted = base + rng.normal(0.0, 1e-4, size=(3, 3))
        assert not is_rotation_matrix(drifted)
        repaired = orthonormalise(drifted)
        assert is_rotation_matrix(repaired)
        assert rotation_angle_deg(repaired, base) < 0.05

    def test_orthonormalise_does_not_silently_mirror(self):
        # A matrix closer to a reflection than a rotation must still come back
        # as a proper rotation rather than having its determinant flipped.
        assert np.linalg.det(orthonormalise(np.diag([1.0, 1.0, -1.0]))) == pytest.approx(1.0)


class TestPoseDirection:
    """The direction of the stored transform. Spec §4 demands explicitness."""

    def test_camera_position_is_not_the_translation(self):
        position = np.array([1.0, 2.0, 2.5])
        pose = Pose.look_at(position, [3.0, 2.0, 0.0])
        assert np.allclose(pose.camera_position_world, position)
        # If these were equal, the codebase would be confusing t_cam_from_world
        # with the camera centre -- the error this test exists to catch.
        assert not np.allclose(pose.t_cam_from_world, position)

    def test_world_to_camera_puts_the_origin_at_the_camera(self):
        position = np.array([1.0, 2.0, 2.5])
        pose = Pose.look_at(position, [3.0, 2.0, 0.0])
        assert np.allclose(pose.world_to_camera(position)[0], np.zeros(3), atol=1e-12)

    def test_round_trip_through_the_camera_frame(self, rng):
        pose = Pose.look_at([0.2, 0.3, 2.6], [2.5, 2.0, 0.0])
        points = rng.uniform(-3.0, 3.0, size=(20, 3))
        assert np.allclose(pose.camera_to_world(pose.world_to_camera(points)), points, atol=1e-12)

    def test_direction_transform_ignores_translation(self):
        pose = Pose.look_at([1.0, 2.0, 2.5], [3.0, 2.0, 0.0])
        direction = pose.direction_camera_to_world([0.0, 0.0, 1.0])
        assert np.allclose(direction, pose.optical_axis_world)
        # A direction has unit length before and after rotation; if translation
        # leaked in, it would not.
        assert np.linalg.norm(direction) == pytest.approx(1.0)


class TestLookAt:
    def test_optical_axis_points_at_the_target(self):
        position = np.array([0.15, 0.15, 2.6])
        target = np.array([2.5, 2.0, 0.0])
        pose = Pose.look_at(position, target)
        expected = normalise(target - position)
        assert np.allclose(pose.optical_axis_world, expected, atol=1e-12)

    def test_target_projects_to_the_principal_point_direction(self):
        pose = Pose.look_at([0.15, 0.15, 2.6], [2.5, 2.0, 0.0])
        in_camera = pose.world_to_camera([2.5, 2.0, 0.0])[0]
        # Straight ahead: no lateral or vertical offset in the camera frame.
        assert in_camera[0] == pytest.approx(0.0, abs=1e-9)
        assert in_camera[1] == pytest.approx(0.0, abs=1e-9)
        assert in_camera[2] > 0.0

    def test_camera_y_axis_points_downward_in_the_world(self):
        # OpenCV convention: camera +y is down. For a camera looking obliquely
        # down at the floor, world-down must have a positive component along it.
        pose = Pose.look_at([0.15, 0.15, 2.6], [2.5, 2.0, 0.0])
        camera_y_in_world = pose.R_world_from_cam @ np.array([0.0, 1.0, 0.0])
        assert camera_y_in_world[2] < 0.0

    def test_looking_straight_down_is_handled(self):
        # World up gives no roll reference here; the constructor must still
        # produce a valid rotation rather than a degenerate one.
        pose = Pose.look_at([2.5, 2.0, 2.6], [2.5, 2.0, 0.0])
        assert is_rotation_matrix(pose.R_cam_from_world)
        assert np.allclose(pose.optical_axis_world, [0.0, 0.0, -1.0], atol=1e-12)

    def test_coincident_position_and_target_is_rejected(self):
        with pytest.raises(ValueError, match="coincide"):
            Pose.look_at([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])


class TestSerialisation:
    def test_pose_survives_a_round_trip(self):
        pose = Pose.look_at([0.15, 3.85, 2.6], [2.5, 2.0, 0.0])
        restored = Pose.from_dict(pose.to_dict())
        assert rotation_angle_deg(restored.R_cam_from_world, pose.R_cam_from_world) < 1e-9
        assert np.allclose(restored.camera_position_world, pose.camera_position_world, atol=1e-12)

    def test_unknown_convention_is_refused_rather_than_guessed(self):
        data = Pose.identity().to_dict()
        data["convention"] = "world_from_cam"
        with pytest.raises(ValueError, match="refuses to guess"):
            Pose.from_dict(data)


class TestElevation:
    @pytest.mark.parametrize(
        "direction, expected",
        [
            ([1.0, 0.0, 0.0], 0.0),
            ([0.0, 0.0, 1.0], 90.0),
            ([0.0, 0.0, -1.0], -90.0),
            ([1.0, 0.0, 1.0], 45.0),
            ([1.0, 0.0, -1.0], -45.0),
        ],
    )
    def test_known_elevations(self, direction, expected):
        assert elevation_deg(direction) == pytest.approx(expected, abs=1e-9)


class TestRotationAngle:
    @pytest.mark.parametrize("degrees", [1e-7, 1e-3, 90.0, 179.999, 180.0])
    def test_relative_error_across_angle_range(self, degrees):
        angle = np.radians(degrees)
        cosine, sine = np.cos(angle), np.sin(angle)
        about_x = np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])
        recovered = rotation_angle_deg(about_x, np.eye(3))
        assert abs(recovered - degrees) / degrees < 1e-6

    def test_identical_rotations_are_zero_degrees_apart(self):
        pose = Pose.look_at([1.0, 1.0, 2.0], [3.0, 3.0, 0.0])
        assert rotation_angle_deg(pose.R_cam_from_world, pose.R_cam_from_world) == pytest.approx(
            0.0, abs=1e-9
        )

    def test_known_angle_is_recovered(self):
        angle = np.radians(30.0)
        about_z = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        assert rotation_angle_deg(about_z, np.eye(3)) == pytest.approx(30.0, abs=1e-9)


class TestImmutability:
    def test_a_stored_pose_cannot_be_mutated_through_a_reference(self):
        # Poses are shared between cameras, estimators and tests. A writeable
        # array would let one holder silently move another's camera.
        pose = Pose.look_at([1.0, 1.0, 2.0], [3.0, 3.0, 0.0])
        with pytest.raises(ValueError):
            pose.t_cam_from_world[0] = 99.0
