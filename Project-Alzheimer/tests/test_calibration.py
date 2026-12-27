"""Calibration -- spec §5 and §8.

Two requirements: recover a camera's pose from markers at known world
positions, and **reject** a calibration that misses the reprojection budget
rather than returning a bad pose silently. The second is the one that protects
everything downstream, so it gets the most tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.geometry.calibration import (
    MarkerLayout,
    marker_corner_points,
    reprojection_residuals,
    solve_camera_pose,
)
from perception.geometry.errors import CalibrationError
from perception.geometry.frames import rotation_angle_deg


def _marker_field(layout: MarkerLayout) -> np.ndarray:
    """All corners of every placed marker, in layout order."""
    return np.vstack([layout.corners_world(marker_id) for marker_id in sorted(layout.placements)])


@pytest.fixture
def layout() -> MarkerLayout:
    """Six markers on the floor, as spec §8 step 3 describes.

    Marker 0 is the canonical origin of §8 step 5 -- the permanent one that
    stays put so the item database survives a re-calibration.
    """
    return MarkerLayout(
        marker_size_m=0.15,
        placements={
            0: {"centre_xy": (0.50, 0.50)},
            1: {"centre_xy": (2.50, 0.60), "yaw_deg": 12.0},
            2: {"centre_xy": (4.40, 0.70)},
            3: {"centre_xy": (0.60, 3.40), "yaw_deg": -20.0},
            4: {"centre_xy": (2.60, 3.30)},
            5: {"centre_xy": (4.30, 3.50), "yaw_deg": 35.0},
        },
        origin_marker_id=0,
    )


class TestPoseRecovery:
    """Spec §9: "Pose recovery ... matches the known pose closely"."""

    def test_noise_free_recovery_is_essentially_exact(self, ideal_room, layout):
        camera = ideal_room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)

        result = solve_camera_pose(
            world[visible], pixels[visible], camera.intrinsics, camera_name=camera.name
        )
        assert np.allclose(
            result.pose.camera_position_world, camera.position_world, atol=1e-6
        )
        assert rotation_angle_deg(
            result.pose.R_cam_from_world, camera.pose.R_cam_from_world
        ) < 1e-4
        # Sub-thousandth of a pixel. The floor here is the LM refinement's own
        # convergence tolerance, not the geometry.
        assert result.reprojection_rms_px < 1e-4

    def test_recovery_with_lens_distortion(self, room, layout):
        # The realistic case: a real lens, whose distortion the intrinsics
        # describe. Pose recovery must be unaffected.
        camera = room.cameras["cam_ne"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)
        result = solve_camera_pose(
            world[visible], pixels[visible], camera.intrinsics, camera_name=camera.name
        )
        assert np.allclose(result.pose.camera_position_world, camera.position_world, atol=1e-6)

    def test_recovery_under_realistic_corner_noise(self, room, layout, rng):
        # A quarter-pixel of corner-detection noise is typical for ArUco on
        # matte paper. The pose should still land within a centimetre or so.
        camera = room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)
        noisy = pixels[visible] + rng.normal(0.0, 0.25, size=pixels[visible].shape)

        result = solve_camera_pose(
            world[visible], noisy, camera.intrinsics, camera_name=camera.name
        )
        position_error = np.linalg.norm(
            result.pose.camera_position_world - camera.position_world
        )
        angle_error = rotation_angle_deg(
            result.pose.R_cam_from_world, camera.pose.R_cam_from_world
        )
        assert position_error < 0.05, f"position error {position_error * 100:.1f} cm"
        assert angle_error < 1.0, f"angle error {angle_error:.2f} deg"

    def test_every_camera_in_the_room_can_be_calibrated(self, room, layout):
        world = _marker_field(layout)
        for name, camera in room.cameras.items():
            pixels, visible = camera.project(world)
            if visible.sum() < 8:
                continue
            result = solve_camera_pose(
                world[visible], pixels[visible], camera.intrinsics, camera_name=name
            )
            assert np.allclose(
                result.pose.camera_position_world, camera.position_world, atol=1e-5
            ), f"{name} pose not recovered"


class TestBudgetRejection:
    """Spec §5: reject rather than "returning a bad pose silently"."""

    def test_mismatched_correspondences_are_rejected(self, ideal_room, layout):
        # The classic failure: marker corners paired with the wrong world
        # positions. It produces a pose, and that pose is nonsense.
        camera = ideal_room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)
        rolled = np.roll(pixels[visible], 1, axis=0)

        with pytest.raises(CalibrationError) as caught:
            solve_camera_pose(world[visible], rolled, camera.intrinsics)
        assert caught.value.reprojection_rms_px > caught.value.budget_px

    def test_the_error_explains_what_to_check(self, ideal_room, layout):
        camera = ideal_room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)
        with pytest.raises(CalibrationError, match="intrinsics"):
            solve_camera_pose(
                world[visible], np.roll(pixels[visible], 1, axis=0), camera.intrinsics
            )

    def test_a_low_reprojection_error_does_not_by_itself_certify_a_pose(
        self, ideal_room, layout
    ):
        # The failure the reprojection budget cannot catch, and the reason
        # solve_camera_pose has two further guards.
        #
        # The marker layout is roughly symmetric about the room centre, so
        # reversing the correspondence order is close to a 180-degree rotation
        # of the whole field. RANSAC finds a six-point subset that fits at
        # 0.64 px -- comfortably inside any sane budget -- and the resulting
        # pose puts the camera 2.7 m BELOW the floor, looking upward, 9 m from
        # where it really is.
        #
        # Accepting that would silently corrupt every position the system ever
        # reports, which is exactly what spec §5 and §8 are guarding against.
        camera = ideal_room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)
        reversed_pixels = pixels[visible][::-1]

        # Without the guards, this is accepted with an excellent error.
        unguarded = solve_camera_pose(
            world[visible],
            reversed_pixels,
            camera.intrinsics,
            min_inlier_fraction=0.0,
            require_above_markers=False,
        )
        assert unguarded.reprojection_rms_px < 1.0
        position_error = np.linalg.norm(
            unguarded.pose.camera_position_world - camera.position_world
        )
        assert position_error > 5.0, "the synthetic failure is no longer reproduced"

        # With them, it is refused.
        with pytest.raises(CalibrationError):
            solve_camera_pose(world[visible], reversed_pixels, camera.intrinsics)

    def test_a_pose_below_its_own_markers_is_refused(self, ideal_room, layout):
        camera = ideal_room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)
        with pytest.raises(CalibrationError, match="not above the highest"):
            solve_camera_pose(
                world[visible],
                pixels[visible][::-1],
                camera.intrinsics,
                min_inlier_fraction=0.0,
            )

    def test_a_pose_fitted_to_a_small_subset_is_refused(self, ideal_room, layout):
        camera = ideal_room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)
        with pytest.raises(CalibrationError, match="fits only"):
            solve_camera_pose(
                world[visible],
                pixels[visible][::-1],
                camera.intrinsics,
                require_above_markers=False,
            )

    def test_inlier_fraction_is_reported_on_success(self, ideal_room, layout):
        camera = ideal_room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)
        result = solve_camera_pose(world[visible], pixels[visible], camera.intrinsics)
        assert result.inlier_fraction == pytest.approx(1.0)

    def test_too_few_points_is_refused(self, ideal_room, layout):
        camera = ideal_room.cameras["cam_sw"]
        world = _marker_field(layout)[:3]
        pixels, _ = camera.project(world)
        with pytest.raises(CalibrationError, match="at least 4 points"):
            solve_camera_pose(world, pixels, camera.intrinsics)

    def test_mismatched_array_lengths_are_refused(self, ideal_room, layout):
        camera = ideal_room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, _ = camera.project(world)
        with pytest.raises(CalibrationError, match="one-to-one"):
            solve_camera_pose(world, pixels[:-1], camera.intrinsics)

    def test_a_tight_budget_rejects_a_noisy_solve(self, room, layout, rng):
        camera = room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)
        noisy = pixels[visible] + rng.normal(0.0, 2.0, size=pixels[visible].shape)
        with pytest.raises(CalibrationError):
            solve_camera_pose(
                world[visible], noisy, camera.intrinsics, budget_px=0.1, use_ransac=False
            )

    def test_single_marker_solves_but_warns(self, ideal_room, layout):
        # Spec §8 step 3: "One marker yields a solution, but a noise-sensitive
        # one." It must work, and it must say so.
        camera = ideal_room.cameras["cam_sw"]
        world = layout.corners_world(1)
        pixels, visible = camera.project(world)
        assert visible.all()
        result = solve_camera_pose(world, pixels, camera.intrinsics)
        assert any("noise-sensitive" in warning for warning in result.warnings)

    def test_coplanar_markers_are_noted(self, ideal_room, layout):
        camera = ideal_room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)
        result = solve_camera_pose(world[visible], pixels[visible], camera.intrinsics)
        assert any("coplanar" in warning for warning in result.warnings)


class TestOutlierRejection:
    def test_one_mismeasured_marker_is_rejected_by_ransac(self, ideal_room, layout, rng):
        # A marker whose position was written down wrong. Without RANSAC it
        # drags the whole pose; with it, the marker is discarded and named.
        camera = ideal_room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)
        world_visible = world[visible].copy()
        pixels_visible = pixels[visible].copy()
        # Corrupt the four corners of one marker by 30 cm.
        world_visible[4:8, 0] += 0.30

        result = solve_camera_pose(
            world_visible, pixels_visible, camera.intrinsics, use_ransac=True
        )
        assert np.linalg.norm(
            result.pose.camera_position_world - camera.position_world
        ) < 0.02
        assert any("outlier" in warning for warning in result.warnings)

    def test_worst_point_index_points_at_the_bad_marker(self, room, layout, rng):
        camera = room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)
        noisy = pixels[visible].copy()
        noisy[2] += np.array([4.0, 4.0])
        result = solve_camera_pose(
            world[visible], noisy, camera.intrinsics, budget_px=5.0, use_ransac=False
        )
        assert result.worst_point_index == 2


class TestMarkerGeometry:
    def test_corners_are_the_right_size_apart(self):
        corners = marker_corner_points((1.0, 2.0), 0.15)
        assert np.linalg.norm(corners[0] - corners[1]) == pytest.approx(0.15)
        assert np.linalg.norm(corners[1] - corners[2]) == pytest.approx(0.15)
        assert np.linalg.norm(corners[0] - corners[2]) == pytest.approx(0.15 * np.sqrt(2))

    def test_corners_are_centred_on_the_placement(self):
        corners = marker_corner_points((1.0, 2.0), 0.15)
        assert np.allclose(corners.mean(axis=0), [1.0, 2.0, 0.0])

    def test_corners_lie_flat_at_the_given_height(self):
        corners = marker_corner_points((1.0, 2.0), 0.15, height_m=0.75)
        assert np.allclose(corners[:, 2], 0.75)

    def test_yaw_rotates_without_moving_the_centre(self):
        corners = marker_corner_points((1.0, 2.0), 0.15, yaw_deg=30.0)
        assert np.allclose(corners.mean(axis=0), [1.0, 2.0, 0.0])
        assert np.linalg.norm(corners[0] - corners[1]) == pytest.approx(0.15)

    def test_negative_size_is_rejected(self):
        with pytest.raises(ValueError, match="positive"):
            marker_corner_points((1.0, 2.0), -0.15)


class TestMarkerLayout:
    def test_origin_marker_must_be_placed(self):
        with pytest.raises(ValueError, match="origin_marker_id"):
            MarkerLayout(
                marker_size_m=0.15,
                placements={0: {"centre_xy": (0.5, 0.5)}},
                origin_marker_id=7,
            )

    def test_correspondences_pair_detections_with_measurements(self, layout, ideal_room):
        camera = ideal_room.cameras["cam_sw"]
        detections = {}
        for marker_id in (0, 1, 4):
            corners = layout.corners_world(marker_id)
            pixels, visible = camera.project(corners)
            if visible.all():
                detections[marker_id] = pixels
        world, image = layout.correspondences(detections)
        assert world.shape == (len(detections) * 4, 3)
        assert image.shape == (len(detections) * 4, 2)

    def test_stray_markers_are_ignored(self, layout, ideal_room):
        camera = ideal_room.cameras["cam_sw"]
        corners = layout.corners_world(0)
        pixels, _ = camera.project(corners)
        # Marker 99 is not in the layout: a stray in shot, not a measurement.
        world, image = layout.correspondences({0: pixels, 99: pixels})
        assert world.shape == (4, 3)

    def test_no_known_markers_raises_with_a_diagnosis(self, layout):
        with pytest.raises(CalibrationError, match="ArUco dictionary"):
            layout.correspondences({99: np.zeros((4, 2))})

    def test_round_trip_through_a_dict(self, layout):
        restored = MarkerLayout.from_dict(layout.to_dict())
        assert restored.origin_marker_id == layout.origin_marker_id
        assert restored.marker_size_m == pytest.approx(layout.marker_size_m)
        assert np.allclose(restored.corners_world(1), layout.corners_world(1))


class TestReprojectionResiduals:
    def test_perfect_pose_has_zero_residuals(self, ideal_room, layout):
        camera = ideal_room.cameras["cam_sw"]
        world = _marker_field(layout)
        pixels, visible = camera.project(world)
        residuals = reprojection_residuals(
            camera.pose, camera.intrinsics, world[visible], pixels[visible]
        )
        assert np.abs(residuals).max() < 1e-6
