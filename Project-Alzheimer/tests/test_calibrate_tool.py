"""The calibration commands, run against rendered images of the synthetic room.

The lens here has real distortion, and the renderer draws it exactly, so the
lens calibration is judged by the thing that matters -- how far the rays it
produces are from the true ones at the edges of the picture -- rather than by
its own fit error, which was measured to look fine on answers ten degrees out.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from perception.calibrate import (  # noqa: E402
    average_marker_corners,
    board_page,
    calibrate_lens,
    calibrate_pose,
    capture_board_views,
    check_cameras,
    load_images,
    load_lens,
    main,
    marker_page,
    parse_ids,
    save_camera,
    save_lens,
    write_png,
)
from perception.config import RoomConfig, RuntimeConfig  # noqa: E402
from perception.geometry.board import BoardSpec, board_texture, detect_board  # noqa: E402
from perception.geometry.calibration import CalibrationError, MarkerLayout  # noqa: E402
from perception.geometry.camera import Camera  # noqa: E402
from perception.geometry.frames import Pose  # noqa: E402
from perception.geometry.markers import detect_markers  # noqa: E402
from perception.runtime.drift import DRIFT_OK, DRIFTED  # noqa: E402
from perception.simulation import default_room  # noqa: E402
from perception.simulation.render import PlacedMarker, render_planes, render_view  # noqa: E402

SIZE = 0.30
MARKERS = [
    PlacedMarker(0, (0.6, 0.6), 0.0, 0), PlacedMarker(1, (3.2, 2.2), 0.0, 30),
    PlacedMarker(2, (2.3, 3.3), 0.0, 90), PlacedMarker(3, (4.3, 2.6), 0.0, 180),
    PlacedMarker(4, (1.0, 2.2), 0.0, 270), PlacedMarker(5, (3.0, 0.45), 0.0, 45),
]
BOARD = BoardSpec()


@pytest.fixture(scope="module")
def room():
    return default_room(with_distortion=True)


def _rotation(ax, ay, az):
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def board_views(intrinsics, targets, *, tilt_deg, seed):
    """The board held in front of the lens, centred on each target point of the picture."""
    camera = Camera("bench", intrinsics, Pose(np.eye(3), np.zeros(3)))
    texture, border = board_texture(BOARD)
    width, height = BOARD.size_m
    outline = np.array([[-border, -border, 0], [width + border, -border, 0],
                        [width + border, height + border, 0], [-border, height + border, 0]]) - [width / 2, height / 2, 0]
    rng = np.random.default_rng(seed)
    views = []
    for index, (u, v) in enumerate(targets):
        pixel = np.array([[[u * intrinsics.width, v * intrinsics.height]]])
        ray = cv2.undistortPointsIter(pixel, intrinsics.K, intrinsics.distortion, None, None,
                                      (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)).ravel()
        centre = np.array([ray[0], ray[1], 1.0]) * rng.uniform(0.35, 0.9)
        corners = outline @ _rotation(*np.radians(rng.uniform(-tilt_deg, tilt_deg, 3))).T + centre
        views.append((f"view_{index:02d}", render_planes(camera, [(texture, corners)], seed=seed * 100 + index,
                                                         noise_sigma=2.0)))
    return views


WHOLE_PICTURE = [(a, b) for a in (0.1, 0.3, 0.5, 0.7, 0.9) for b in (0.12, 0.5, 0.88)] + \
                [(0.08, 0.1), (0.92, 0.1), (0.08, 0.9), (0.92, 0.9)] * 2


@pytest.fixture(scope="module")
def good_views(room):
    return board_views(room.cameras["cam_sw"].intrinsics, WHOLE_PICTURE, tilt_deg=50, seed=2)


@pytest.fixture(scope="module")
def lens(room, good_views):
    return calibrate_lens(good_views, BOARD, "cam_sw")


def ray_error_deg(truth, solved) -> np.ndarray:
    u, v = np.meshgrid(np.linspace(0, truth.width - 1, 33), np.linspace(0, truth.height - 1, 19))
    pixels = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)

    def rays(k):
        p = cv2.undistortPointsIter(pixels, k.K, k.distortion, None, None, criteria).reshape(-1, 2)
        r = np.c_[p, np.ones(len(p))]
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    return np.degrees(np.arccos(np.clip(np.sum(rays(truth) * rays(solved), axis=1), -1.0, 1.0)))


def room_config(room, cameras=None, placements=None):
    layout = MarkerLayout(SIZE, placements or {m.marker_id: m.placement() for m in MARKERS}, origin_marker_id=0)
    return RoomConfig(name="test", width_m=room.width_m, depth_m=room.depth_m, height_m=room.height_m,
                      surfaces=room.surface_model, cameras=dict(cameras or {}), marker_layout=layout,
                      runtime=RuntimeConfig(streams={}, permanent_marker_ids=[0, 4]))


class TestPrints:
    def test_a_marker_page_prints_the_marker_at_the_size_asked_for(self, tmp_path):
        page = marker_page(3, 150.0)
        assert list(detect_markers(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR))) == [3]
        dark_columns = np.flatnonzero((page < 128).sum(axis=0) > 1000)
        assert (dark_columns[-1] - dark_columns[0] + 1) / 300 * 25.4 == pytest.approx(150.0, abs=0.2)

    def test_the_png_records_its_resolution_so_it_prints_at_actual_size(self, tmp_path):
        data = write_png(tmp_path / "m.png", marker_page(0, 100.0)).read_bytes()
        at = data.index(b"pHYs")
        per_metre_x, per_metre_y, unit = struct.unpack(">IIB", data[at + 4:at + 13])
        assert per_metre_x == per_metre_y == round(300 / 0.0254) and unit == 1
        assert cv2.imread(str(tmp_path / "m.png")) is not None

    def test_impossible_prints_are_refused(self):
        with pytest.raises(ValueError, match="does not fit"):
            marker_page(0, 250.0)
        with pytest.raises(ValueError, match="ids 0-49"):
            marker_page(50, 100.0)
        with pytest.raises(ValueError, match="exactly once"):
            parse_ids("0-3,2")
        assert parse_ids("0-2, 7") == [0, 1, 2, 7]

    def test_the_board_page_is_a_board_the_detector_reads(self):
        page = cv2.cvtColor(board_page(BOARD), cv2.COLOR_GRAY2BGR)
        view = detect_board(cv2.resize(page, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA), BOARD)
        assert view is not None and view.n_corners == (BOARD.squares_x - 1) * (BOARD.squares_y - 1)


class TestLens:
    def test_the_lens_is_recovered_to_a_fraction_of_a_degree_at_the_edges(self, room, lens):
        errors = ray_error_deg(room.cameras["cam_sw"].intrinsics, lens.intrinsics)
        assert errors.max() < 1.0
        assert not any("tilts the board" in warning for warning in lens.warnings)
        assert lens.coverage.fraction > 0.8 and lens.solution.rms_px < 0.5

    def test_views_held_flat_on_are_warned_about(self, room):
        middle = [(a, b) for a in (0.35, 0.5, 0.65) for b in (0.35, 0.5, 0.65)] + [(0.5, 0.5)] * 3
        flat = board_views(room.cameras["cam_sw"].intrinsics, middle, tilt_deg=15, seed=5)
        warnings = " ".join(calibrate_lens(flat, BOARD, "cam_sw").warnings)
        assert "tilts the board" in warnings
        assert "top left, top right, bottom left, bottom right" in warnings

    def test_views_that_cannot_calibrate_a_lens_are_refused(self, good_views):
        blank = np.full_like(good_views[0][1], 128)
        with pytest.raises(CalibrationError, match="found in only 0 of 4"):
            calibrate_lens([("blank", blank)] * 4, BOARD, "cam_sw")
        with pytest.raises(CalibrationError, match="not all the same size"):
            calibrate_lens(good_views[:3] + [("small", cv2.resize(good_views[3][1], (640, 360)))], BOARD, "cam_sw")

    def test_a_saved_lens_loads_back(self, tmp_path, lens):
        path = save_lens(tmp_path / "cam_sw.json", lens)
        assert json.loads(path.read_text())["views"] == len(lens.used)
        loaded = load_lens(path)
        assert loaded.fx == pytest.approx(lens.intrinsics.fx)
        assert np.allclose(loaded.distortion, lens.intrinsics.distortion)
        with pytest.raises(FileNotFoundError, match="calibrate intrinsics"):
            load_lens(tmp_path / "missing.json")

    def test_the_capture_window_saves_views_where_the_board_is(self, tmp_path, monkeypatch, good_views):
        with_board = next(image for _, image in good_views if detect_board(image, BOARD) is not None)

        class Source:
            def read(self):
                return with_board, 1.0

        keys = iter([ord(" "), ord(" "), ord("c")])
        monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
        monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
        monkeypatch.setattr(cv2, "destroyWindow", lambda *a, **k: None)
        monkeypatch.setattr(cv2, "waitKey", lambda delay: next(keys))
        assert capture_board_views(Source(), BOARD, tmp_path) is True
        assert len(load_images(tmp_path)) == 2


class TestPose:
    def test_the_camera_is_placed_within_a_centimetre_using_the_calibrated_lens(self, room, lens):
        truth = room.cameras["cam_sw"]
        frames = [render_view(truth, MARKERS, SIZE, seed=seed) for seed in range(3)]
        result = calibrate_pose(room_config(room), "cam_sw", lens.intrinsics, frames)
        assert np.linalg.norm(result.camera.position_world - truth.position_world) < 0.03
        turned = result.camera.pose.R_cam_from_world @ truth.pose.R_cam_from_world.T
        assert np.degrees(np.arccos(np.clip((np.trace(turned) - 1) / 2, -1, 1))) < 0.5
        assert result.moved_m is None

    def test_a_recalibration_says_how_far_the_camera_moved(self, room):
        truth = room.cameras["cam_ne"]
        frames = [render_view(truth, MARKERS, SIZE, seed=seed) for seed in range(3)]
        result = calibrate_pose(room_config(room, cameras={"cam_ne": truth}), "cam_ne", truth.intrinsics, frames)
        assert result.moved_m < 0.02 and result.turned_deg < 0.2
        assert "since the last calibration: moved" in result.summary()

    def test_a_mis_measured_marker_is_named(self, room):
        truth = room.cameras["cam_ne"]
        placements = {m.marker_id: m.placement() for m in MARKERS}
        placements[3] = dict(placements[3], centre_xy=(placements[3]["centre_xy"][0] + 0.3, placements[3]["centre_xy"][1]))
        frames = [render_view(truth, MARKERS, SIZE, seed=seed) for seed in range(3)]
        try:
            result = calibrate_pose(room_config(room, placements=placements), "cam_ne", truth.intrinsics, frames)
        except CalibrationError as error:
            assert "[3]" in str(error)
        else:
            assert any(warning.startswith("marker 3 is") for warning in result.warnings)

    def test_a_layout_in_centimetres_is_refused(self, room):
        truth = room.cameras["cam_ne"]
        placements = {m.marker_id: dict(m.placement(), centre_xy=tuple(100 * v for v in m.centre_xy)) for m in MARKERS}
        config = room_config(room, placements=placements)
        config = RoomConfig(**{**config.__dict__, "marker_layout": MarkerLayout(30.0, placements, origin_marker_id=0)})
        frames = [render_view(truth, MARKERS, SIZE, seed=0)]
        with pytest.raises(CalibrationError, match="outside the 5 x 4 x 2.8 m room"):
            calibrate_pose(config, "cam_ne", truth.intrinsics, frames)

    def test_frames_at_another_resolution_are_refused(self, room):
        truth = room.cameras["cam_ne"]
        frame = cv2.resize(render_view(truth, MARKERS, SIZE), (640, 360))
        with pytest.raises(CalibrationError, match="frames are 640x360"):
            calibrate_pose(room_config(room), "cam_ne", truth.intrinsics, [frame])

    def test_a_marker_seen_in_too_few_frames_is_not_averaged_in(self, room):
        truth = room.cameras["cam_ne"]
        with_all = render_view(truth, MARKERS, SIZE, seed=1)
        without_5 = render_view(truth, [m for m in MARKERS if m.marker_id != 5], SIZE, seed=2)
        seen = average_marker_corners([with_all, without_5, without_5])
        assert 5 not in seen and {0, 1, 2, 3, 4} <= set(seen)

    def test_saving_keeps_the_previous_configuration(self, tmp_path, room):
        path = tmp_path / "room.json"
        room_config(room).save(path)
        backup = save_camera(path, room.cameras["cam_se"])
        assert backup.exists() and "cam_se" not in RoomConfig.load(backup).cameras
        assert "cam_se" in RoomConfig.load(path).cameras


class TestCheck:
    def test_an_undisturbed_camera_passes_and_a_knocked_one_does_not(self, room):
        config = room_config(room, cameras=room.cameras)
        knocked = room.cameras["cam_nw"]
        turn = _rotation(0, 0, np.radians(1.0))
        rotation = knocked.pose.R_cam_from_world @ turn.T
        knocked = Camera(knocked.name, knocked.intrinsics, Pose(rotation, -rotation @ knocked.position_world))
        frames = {"cam_ne": render_view(room.cameras["cam_ne"], MARKERS, SIZE),
                  "cam_nw": render_view(knocked, MARKERS, SIZE)}
        checks = check_cameras(config, frames, all_markers=True)
        assert checks["cam_ne"].status == DRIFT_OK
        assert checks["cam_nw"].status == DRIFTED


class TestCommandLine:
    def test_markers_and_board_are_written(self, tmp_path, capsys):
        assert main(["markers", "--ids", "0-1", "--size-mm", "120", "--out", str(tmp_path)]) == 0
        assert sorted(p.name for p in tmp_path.iterdir()) == ["marker_00.png", "marker_01.png"]
        assert main(["board", "--out", str(tmp_path / "board.png")]) == 0
        assert (tmp_path / "board.png").exists()

    def test_intrinsics_from_saved_views(self, tmp_path, good_views, capsys):
        frames = tmp_path / "views"
        frames.mkdir()
        for label, image in good_views:
            cv2.imwrite(str(frames / f"{label}.png"), image)
        out = tmp_path / "cam_sw.json"
        assert main(["intrinsics", "--camera", "cam_sw", "--frames", str(frames), "--out", str(out)]) == 0
        assert out.exists() and "degrees across" in capsys.readouterr().out

    def test_pose_dry_run_leaves_the_configuration_alone(self, tmp_path, room, lens, capsys):
        config_path = tmp_path / "room.json"
        room_config(room).save(config_path)
        before = config_path.read_text()
        lens_path = save_lens(tmp_path / "cam_sw.json", lens)
        image = tmp_path / "frame.png"
        cv2.imwrite(str(image), render_view(room.cameras["cam_sw"], MARKERS, SIZE))
        assert main(["pose", "--camera", "cam_sw", "--config", str(config_path), "--intrinsics", str(lens_path),
                     "--image", str(image), "--dry-run"]) == 0
        assert config_path.read_text() == before
        assert main(["pose", "--camera", "cam_sw", "--config", str(config_path), "--intrinsics", str(lens_path),
                     "--image", str(image)]) == 0
        assert "cam_sw" in RoomConfig.load(config_path).cameras

    def test_refusals_and_bad_input_have_distinct_exit_codes(self, tmp_path, room, capsys):
        empty = tmp_path / "empty"
        empty.mkdir()
        assert main(["intrinsics", "--camera", "cam_sw", "--frames", str(empty)]) == 2
        config_path = tmp_path / "room.json"
        room_config(room).save(config_path)
        lens_path = tmp_path / "lens.json"
        lens_path.write_text(json.dumps({"intrinsics": room.cameras["cam_sw"].intrinsics.to_dict()}))
        blank = tmp_path / "blank.png"
        cv2.imwrite(str(blank), np.full((720, 1280, 3), 128, np.uint8))
        assert main(["pose", "--camera", "cam_sw", "--config", str(config_path), "--intrinsics", str(lens_path),
                     "--image", str(blank)]) == 1
        assert "no marker from the layout" in capsys.readouterr().err
