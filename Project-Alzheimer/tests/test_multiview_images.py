"""Coordinate mapping from actual images taken from several angles.

Every other geometry test works on projected points. These render real images
of printed markers from each corner camera, let OpenCV's ArUco detector read the
corners off the pixels, and run the calibration and triangulation code on what
comes back -- the path an installation will actually take.

The markers used for calibration lie on the floor. The objects whose positions
are then checked lie on the furniture, at three different heights, and are never
seen by the calibration: they test the mapping, not the fit.
"""

from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco"):
    pytest.skip("this OpenCV build has no aruco module", allow_module_level=True)

from perception.geometry.calibration import (  # noqa: E402
    DEFAULT_DRIFT_BUDGET_PX,
    CalibrationError,
    MarkerLayout,
    calibration_drift_px,
    marker_corner_points,
    solve_camera_pose,
)
from perception.geometry.camera import Camera  # noqa: E402
from perception.geometry.estimator import PositionEstimator  # noqa: E402
from perception.geometry.frames import Pose  # noqa: E402
from perception.simulation import default_room  # noqa: E402
from perception.simulation.render import (  # noqa: E402
    DuplicateMarkerError,
    PlacedMarker,
    detect_markers,
    projected_centre,
    render_view,
)

SIZE = 0.30
CALIBRATION = [  # on the floor, clear of the furniture, at varied yaws
    PlacedMarker(0, (0.6, 0.6), 0.0, 0), PlacedMarker(1, (3.2, 2.2), 0.0, 30),
    PlacedMarker(2, (2.3, 3.3), 0.0, 90), PlacedMarker(3, (4.3, 2.6), 0.0, 180),
    PlacedMarker(4, (1.0, 2.2), 0.0, 270), PlacedMarker(5, (3.0, 0.45), 0.0, 45),
    PlacedMarker(6, (4.4, 3.5), 0.0, 10), PlacedMarker(7, (0.4, 3.6), 0.0, 200),
]


@pytest.fixture(scope="module")
def room():
    return default_room(with_distortion=False)


@pytest.fixture(scope="module")
def held_out(room):
    return [
        PlacedMarker(20, tuple(room.point_on("dining_table")[:2]), 0.75, 15),
        PlacedMarker(21, tuple(room.point_on("coffee_table")[:2]), 0.42, 60),
        PlacedMarker(22, tuple(room.point_on("kitchen_counter")[:2]), 0.92, 120),
    ]


@pytest.fixture(scope="module")
def layout():
    return MarkerLayout(SIZE, {m.marker_id: m.placement() for m in CALIBRATION}, origin_marker_id=0)


@pytest.fixture(scope="module")
def views(room, held_out):
    """Marker corners each camera reads off its own rendered image."""
    return {
        name: detect_markers(render_view(camera, CALIBRATION + held_out, SIZE, seed=n))
        for n, (name, camera) in enumerate(room.cameras.items())
    }


@pytest.fixture(scope="module")
def calibrated(room, layout, views):
    results = {}
    for name, camera in room.cameras.items():
        found = {k: v for k, v in views[name].items() if k in layout.placements}
        world, pixels = layout.correspondences(found)
        results[name] = solve_camera_pose(world, pixels, camera.intrinsics, camera_name=name)
    return results


def _rotation_error_deg(a, b):
    cosine = (np.trace(a.T @ b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


class TestCalibrationFromPixels:
    def test_every_camera_sees_enough_markers(self, views, layout):
        for name, found in views.items():
            assert len(set(found) & set(layout.placements)) >= 4, name

    def test_every_camera_is_recovered_to_within_a_centimetre(self, room, calibrated):
        for name, result in calibrated.items():
            truth = room.cameras[name]
            error = np.linalg.norm(result.pose.camera_position_world - truth.position_world)
            assert error < 0.01, f"{name}: {error * 100:.2f} cm"
            assert _rotation_error_deg(result.pose.R_cam_from_world, truth.pose.R_cam_from_world) < 0.2

    def test_reprojection_is_sub_pixel_on_rendered_images(self, calibrated):
        for name, result in calibrated.items():
            assert result.reprojection_rms_px < 1.0, name

    def test_arucos_corner_order_matches_the_world_convention(self, room, views, layout):
        # The convention question settled on pixels: each corner OpenCV reads
        # lands on the projection of the world corner the calibration pairs it
        # with. The renderer derives marker placement independently, so a wrong
        # convention could not agree with itself here.
        camera = room.cameras["cam_se"]
        for marker_id, corners in views["cam_se"].items():
            if marker_id not in layout.placements:
                continue
            expected, _ = camera.project(layout.corners_world(marker_id))
            per_corner = np.linalg.norm(expected - corners, axis=1)
            assert per_corner.max() < 2.0, f"marker {marker_id}: {per_corner}"


class TestCoordinatesOfObjects:
    def test_objects_on_furniture_are_located_from_several_angles(
        self, room, views, calibrated, held_out
    ):
        cameras = {name: r.to_camera(room.cameras[name].intrinsics) for name, r in calibrated.items()}
        estimator = PositionEstimator(cameras=cameras, surface_model=room.surface_model)
        for marker in held_out:
            observations = [
                (name, projected_centre(found[marker.marker_id]))
                for name, found in views.items() if marker.marker_id in found
            ]
            assert len(observations) >= 2, f"marker {marker.marker_id} seen by too few cameras"
            fix = estimator.estimate(observations)
            truth = np.array([*marker.centre_xy, marker.height_m])
            error = np.linalg.norm(fix.point_world - truth)
            assert fix.method == "multi_view"
            assert error < 0.02, f"marker {marker.marker_id}: {error * 100:.2f} cm"

    def test_each_object_is_placed_on_the_right_surface(self, room, views, calibrated, held_out):
        cameras = {name: r.to_camera(room.cameras[name].intrinsics) for name, r in calibrated.items()}
        estimator = PositionEstimator(cameras=cameras, surface_model=room.surface_model)
        expected = {20: "dining_table", 21: "coffee_table", 22: "kitchen_counter"}
        for marker in held_out:
            observations = [(n, projected_centre(f[marker.marker_id]))
                            for n, f in views.items() if marker.marker_id in f]
            assert estimator.estimate(observations).surface_name == expected[marker.marker_id]

    def test_the_diagonal_crossing_is_the_true_image_of_the_centre(self, room, views, held_out):
        # Perspective does not preserve midpoints; averaging the corners biases
        # the centre towards the nearer edge.
        camera = room.cameras["cam_sw"]
        marker = held_out[0]
        truth_px, _ = camera.project_one(np.array([*marker.centre_xy, marker.height_m]))
        corners = views["cam_sw"][marker.marker_id]
        crossing_error = np.linalg.norm(projected_centre(corners) - truth_px)
        assert crossing_error < 1.0


class TestOperatorMistakes:
    def test_a_badly_mis_measured_marker_size_is_refused(self, room, views):
        # Printed at 30 cm, entered as 28 cm. Measured: every camera refuses.
        wrong = MarkerLayout(0.28, {m.marker_id: m.placement() for m in CALIBRATION})
        camera = room.cameras["cam_se"]
        world, pixels = wrong.correspondences({k: v for k, v in views["cam_se"].items()
                                               if k in wrong.placements})
        with pytest.raises(CalibrationError):
            solve_camera_pose(world, pixels, camera.intrinsics, camera_name="cam_se")

    def test_a_mis_measured_marker_is_rejected_and_reported(self, room, views):
        # One marker's position entered 20 cm wrong. RANSAC discards it, and
        # the operator is told something was discarded.
        placements = {m.marker_id: m.placement() for m in CALIBRATION}
        placements[2] = {**placements[2], "centre_xy": (2.5, 3.3)}
        layout = MarkerLayout(SIZE, placements)
        camera = room.cameras["cam_se"]
        world, pixels = layout.correspondences({k: v for k, v in views["cam_se"].items()
                                                if k in layout.placements})
        result = solve_camera_pose(world, pixels, camera.intrinsics, camera_name="cam_se")
        assert np.linalg.norm(result.pose.camera_position_world - camera.position_world) < 0.01
        assert any("RANSAC rejected" in warning for warning in result.warnings)

    def test_a_marker_id_printed_twice_is_refused(self, room, held_out):
        scene = CALIBRATION + held_out + [PlacedMarker(3, (1.8, 2.3), 0.0, 0)]
        with pytest.raises(DuplicateMarkerError, match="id 3"):
            detect_markers(render_view(room.cameras["cam_sw"], scene, SIZE, seed=0))


class TestDriftDetection:
    """A knocked camera produces confident wrong positions that nothing
    downstream catches; the permanent marker catches it."""

    def _yawed(self, camera, degrees):
        theta = np.radians(degrees)
        turn = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        rotation = camera.pose.R_cam_from_world @ turn.T
        return Camera(camera.name, camera.intrinsics, Pose(rotation, -rotation @ camera.position_world))

    def _drift(self, room, calibrated, held_out, layout, degrees):
        truth = room.cameras["cam_se"]
        live = self._yawed(truth, degrees) if degrees else truth
        found = detect_markers(render_view(live, CALIBRATION + held_out, SIZE, seed=99))
        calibrated_camera = calibrated["cam_se"].to_camera(truth.intrinsics)
        return calibration_drift_px(calibrated_camera, layout.corners_world(0), found[0])

    def test_an_undisturbed_camera_stays_inside_the_budget(self, room, calibrated, held_out, layout):
        assert self._drift(room, calibrated, held_out, layout, 0.0) < DEFAULT_DRIFT_BUDGET_PX

    def test_half_a_degree_is_caught(self, room, calibrated, held_out, layout):
        # 0.5 degrees already costs about 2.6 cm of position error.
        assert self._drift(room, calibrated, held_out, layout, 0.5) > DEFAULT_DRIFT_BUDGET_PX

    def test_one_degree_moves_the_marker_by_several_pixels(self, room, calibrated, held_out, layout):
        # The same knock the rays' own disagreement (2.6 cm, under the 5 cm
        # merge gate) cannot see.
        assert self._drift(room, calibrated, held_out, layout, 1.0) > 3 * DEFAULT_DRIFT_BUDGET_PX

    def test_a_corner_count_mismatch_is_refused(self, room, calibrated, layout):
        camera = calibrated["cam_se"].to_camera(room.cameras["cam_se"].intrinsics)
        with pytest.raises(ValueError, match="corners"):
            calibration_drift_px(camera, layout.corners_world(0), np.zeros((3, 2)))


class TestRenderer:
    def test_a_distorted_camera_puts_markers_where_its_lens_model_does(self):
        distorted = default_room(with_distortion=True).cameras["cam_ne"]
        assert distorted.intrinsics.has_distortion
        found = detect_markers(render_view(distorted, CALIBRATION, SIZE, noise_sigma=0.0))
        assert len(found) >= 4

        errors, ignoring_the_lens = [], []
        for marker in CALIBRATION:
            if marker.marker_id not in found:
                continue
            corners = marker_corner_points(marker.centre_xy, SIZE, height_m=marker.height_m,
                                           yaw_deg=marker.yaw_deg)
            errors += list(np.linalg.norm(distorted.project(corners)[0] - found[marker.marker_id], axis=1))
            in_camera = distorted.pose.world_to_camera(corners)
            k = distorted.intrinsics
            ideal = np.column_stack([k.fx * in_camera[:, 0] / in_camera[:, 2] + k.cx,
                                     k.fy * in_camera[:, 1] / in_camera[:, 2] + k.cy])
            ignoring_the_lens += list(np.linalg.norm(ideal - found[marker.marker_id], axis=1))
        # As close as ArUco reads corners off an undistorted rendering (median 0.34 px)...
        assert np.median(errors) < 0.6 and max(errors) < 3.0
        # ...and nowhere near where they would be if the distortion had been skipped.
        assert max(ignoring_the_lens) > 10.0

    def test_marker_corner_points_is_consistent_with_a_zero_yaw_sheet(self):
        # Printed top-left of a face-up, unrotated sheet is at (-x, +y).
        corners = marker_corner_points((0.0, 0.0), 0.2)
        assert np.allclose(corners[0, :2], [-0.1, 0.1])
        assert np.allclose(corners[1, :2], [0.1, 0.1])
