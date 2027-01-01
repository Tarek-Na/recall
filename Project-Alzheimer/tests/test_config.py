"""Configuration loading -- spec §11's "documented with worked examples".

The tests that matter here are the refusals. A configuration mistake produces
a system that runs perfectly and is wrong everywhere, so the loader has to be
hostile to anything it cannot make sense of.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from perception.config import CONFIG_VERSION, ItemConfig, RoomConfig
from perception.geometry.frames import rotation_angle_deg
from perception.geometry.surfaces import SupportSurface, SurfaceModel

EXAMPLE = Path(__file__).resolve().parent.parent / "config" / "room.example.json"


class TestWorkedExample:
    def test_the_shipped_example_loads(self):
        # If this fails, the documented example is wrong, which is worse than
        # having no example at all.
        config = RoomConfig.load(EXAMPLE)
        assert config.name == "living_room"
        assert len(config.cameras) == 4
        assert config.is_calibrated

    def test_the_example_drives_a_working_estimator(self):
        config = RoomConfig.load(EXAMPLE)
        estimator = config.estimator()
        truth = np.array([2.0, 1.3, 0.75])
        observations = [
            (name, camera.project_one(truth)[0])
            for name, camera in config.cameras.items()
            if camera.sees(truth)
        ]
        fix = estimator.estimate(observations)
        assert np.allclose(fix.point_world, truth, atol=1e-6)

    def test_the_example_names_a_canonical_origin_marker(self):
        # Spec §8 step 5. Without it, re-calibrating invalidates every stored
        # coordinate.
        config = RoomConfig.load(EXAMPLE)
        assert config.marker_layout is not None
        assert config.marker_layout.origin_marker_id == 0

    def test_the_example_registers_the_items_the_spec_names(self):
        config = RoomConfig.load(EXAMPLE)
        labels = {item.label for item in config.items}
        assert {"glasses", "keys", "remote", "phone"} <= labels


class TestRoundTrip:
    def test_save_and_load_preserves_camera_poses(self, tmp_path, room):
        config = RoomConfig(
            name="test_room", width_m=5.0, depth_m=4.0, height_m=2.8,
            surfaces=room.surface_model, cameras=room.cameras,
        )
        path = tmp_path / "room.json"
        config.save(path)
        restored = RoomConfig.load(path)

        for name, camera in room.cameras.items():
            other = restored.cameras[name]
            assert np.allclose(
                other.position_world, camera.position_world, atol=1e-9
            )
            # The floor here is the matrix -> Rodrigues -> matrix round trip,
            # not JSON precision. 1e-4 degrees is 8 microns of lateral error
            # at a 5 m sightline.
            assert rotation_angle_deg(
                other.pose.R_cam_from_world, camera.pose.R_cam_from_world
            ) < 1e-4
            assert other.intrinsics.distortion == pytest.approx(
                camera.intrinsics.distortion
            )

    def test_items_round_trip(self, tmp_path, room):
        config = RoomConfig(
            name="r", width_m=5.0, depth_m=4.0, height_m=2.8,
            surfaces=room.surface_model,
            items=[ItemConfig("glasses_1", "glasses", "your reading glasses")],
        )
        path = tmp_path / "room.json"
        config.save(path)
        assert RoomConfig.load(path).items[0].display_name == "your reading glasses"

    def test_optional_item_size_round_trip(self):
        item = ItemConfig("case", "suitcase", "my suitcase")
        assert "size_m" not in item.to_dict()
        data = dict(item.to_dict(), size_m=[0.4, 0.6, 0.2])
        measured = ItemConfig.from_dict(data)
        assert measured.size_m == (0.4, 0.6, 0.2)
        assert measured.to_dict() == data

    @pytest.mark.parametrize("size", [
        [35, 0.4, 0.2], [0, 0.4, 0.2], [0.4, 0.2], [True, 0.4, 0.2],
        [float("nan"), 0.4, 0.2], [float("inf"), 0.4, 0.2], ["0.6", 0.4, 0.2],
    ])
    def test_invalid_item_size(self, size):
        with pytest.raises(ValueError, match="metres.*centimetres"):
            ItemConfig.from_dict(dict(item_id="case", label="suitcase", size_m=size))


class TestRefusals:
    def test_missing_file_points_at_the_example(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="room.example.json"):
            RoomConfig.load(tmp_path / "absent.json")

    def test_malformed_json_is_reported_as_such(self, tmp_path):
        path = tmp_path / "broken.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(ValueError, match="not valid JSON"):
            RoomConfig.load(path)

    def test_missing_field_is_named(self, tmp_path):
        # A room with no width. The surfaces are valid, so the failure has to
        # come from the room block rather than tripping an earlier check.
        path = tmp_path / "partial.json"
        path.write_text(
            '{"room": {"name": "r"}, "surfaces": [{"name": "floor", '
            '"height_m": 0.0, "x_bounds": [0, 5], "y_bounds": [0, 4]}]}',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="missing or has a malformed field"):
            RoomConfig.load(path)

    def test_a_surfaceless_room_is_refused(self, tmp_path):
        path = tmp_path / "nosurfaces.json"
        path.write_text('{"room": {"name": "r"}, "surfaces": []}', encoding="utf-8")
        with pytest.raises(ValueError, match="at least one surface"):
            RoomConfig.load(path)

    def test_a_newer_config_version_is_refused_not_guessed(self, tmp_path, room):
        config = RoomConfig(
            name="r", width_m=5.0, depth_m=4.0, height_m=2.8, surfaces=room.surface_model
        )
        path = tmp_path / "future.json"
        data = config.to_dict()
        data["config_version"] = CONFIG_VERSION + 1
        import json

        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="Refusing to guess"):
            RoomConfig.load(path)

    def test_a_room_with_no_floor_is_refused(self, room):
        with pytest.raises(ValueError, match="no surface at height 0.0"):
            RoomConfig(
                name="r", width_m=5.0, depth_m=4.0, height_m=2.8,
                surfaces=SurfaceModel(
                    (SupportSurface("table", 0.75, (0.0, 1.0), (0.0, 1.0)),)
                ),
            )

    def test_a_surface_above_the_ceiling_is_caught_as_a_unit_error(self, room):
        # The realistic mistake: 75 typed where 0.75 was meant. Metres, always
        # (spec §4). Silently accepting this puts the dining table in the loft.
        with pytest.raises(ValueError, match="METRES"):
            RoomConfig(
                name="r", width_m=5.0, depth_m=4.0, height_m=2.8,
                surfaces=SurfaceModel(
                    (
                        SupportSurface("floor", 0.0, (0.0, 5.0), (0.0, 4.0)),
                        SupportSurface("table", 75.0, (0.0, 1.0), (0.0, 1.0)),
                    )
                ),
            )

    @pytest.mark.parametrize("dimension", ["width_m", "depth_m", "height_m"])
    def test_non_positive_dimensions_are_refused(self, room, dimension):
        kwargs = {"name": "r", "width_m": 5.0, "depth_m": 4.0, "height_m": 2.8,
                  "surfaces": room.surface_model}
        kwargs[dimension] = 0.0
        with pytest.raises(ValueError, match=dimension):
            RoomConfig(**kwargs)


def _with(room, **overrides):
    import json

    data = RoomConfig.load(EXAMPLE).to_dict()
    for key, value in overrides.items():
        data[key] = value
    return json.loads(json.dumps(data))


class TestDetectorAndRuntime:
    def test_the_example_describes_the_live_system(self):
        config = RoomConfig.load(EXAMPLE)
        assert config.detector.build().model_name == "models/owlv2-base-patch16-ensemble"
        assert set(config.runtime.streams) == set(config.cameras)
        assert config.permanent_marker_ids() == [0, 4]

    def test_every_example_camera_can_check_itself_for_drift(self):
        notes = RoomConfig.load(EXAMPLE).warnings()
        assert not [n for n in notes if "permanent marker" in n]

    def test_the_installer_is_told_about_keys_and_the_unique_remote(self):
        notes = RoomConfig.load(EXAMPLE).warnings()
        assert any("keys_front_door" in n and "6%" in n for n in notes)
        assert any("remote_tv is unique_in_home" in n for n in notes)

    def test_detector_and_runtime_round_trip(self, tmp_path):
        config = RoomConfig.load(EXAMPLE)
        path = tmp_path / "room.json"
        config.save(path)
        again = RoomConfig.load(path)
        assert again.detector == config.detector and again.runtime == config.runtime
        assert [i.unique_in_home for i in again.items] == [i.unique_in_home for i in config.items]

    def test_a_config_without_the_new_sections_still_loads(self, room):
        config = RoomConfig(name="r", width_m=5.0, depth_m=4.0, height_m=2.8, surfaces=room.surface_model)
        assert config.detector is None and config.runtime is None and config.warnings() == []


class TestDetectorRefusals:
    def test_an_item_the_detector_cannot_look_for_is_refused(self, room):
        # The silent failure: registered, never prompted for, reported "not seen" forever.
        data = _with(room)
        data["items"].append({"item_id": "aid", "label": "hearing_aid", "display_name": "your hearing aid"})
        with pytest.raises(ValueError, match="no prompt for it"):
            RoomConfig.from_dict(data)

    def test_two_items_cannot_both_be_the_only_one(self, room):
        data = _with(room)
        data["items"].append({"item_id": "remote_hifi", "label": "remote", "display_name": "the hi-fi remote"})
        with pytest.raises(ValueError, match="cannot both be the only one"):
            RoomConfig.from_dict(data)

    def test_a_quoted_boolean_is_refused_rather_than_read_as_true(self, room):
        data = _with(room)
        data["items"][0]["unique_in_home"] = "false"
        with pytest.raises(ValueError, match="true or false"):
            RoomConfig.from_dict(data)

    def test_an_unmeasured_operating_point_is_refused_at_load(self, room):
        data = _with(room)
        data["detector"]["false_alarms_per_image"] = 0.1
        with pytest.raises(ValueError, match="measured"):
            RoomConfig.from_dict(data)

    def test_an_unknown_device_is_refused(self, room):
        data = _with(room)
        data["detector"]["device"] = "gpu"
        with pytest.raises(ValueError, match="device"):
            RoomConfig.from_dict(data)

    def test_half_precision_is_kept_and_refused_on_a_cpu(self, room):
        data = _with(room)
        data["detector"]["device"] = "cuda"
        data["detector"]["precision"] = "float16"
        config = RoomConfig.from_dict(data)
        assert config.detector.build().precision == "float16"
        assert RoomConfig.from_dict(config.to_dict()).detector.precision == "float16"
        data["detector"]["device"] = "cpu"
        with pytest.raises(ValueError, match="float16 needs a GPU"):
            RoomConfig.from_dict(data)

    def test_reworded_prompts_are_allowed_but_flagged_uncalibrated(self, room):
        data = _with(room)
        data["detector"]["prompts"] = {"a pair of eyeglasses": "glasses", "keys": "keys",
                                       "remote control": "remote", "mobile phone": "phone"}
        notes = RoomConfig.from_dict(data).warnings()
        assert any("glasses_reading: no calibrated threshold" in n for n in notes)


class TestRuntimeRefusals:
    def test_a_stream_for_a_camera_not_yet_calibrated_is_reported_not_refused(self, room):
        # Normal while a room is calibrated one camera at a time -- and a typo in
        # a camera's name still has to be heard about.
        data = _with(room)
        data["runtime"]["streams"]["cam_attic"] = 3
        notes = RoomConfig.from_dict(data).warnings()
        assert any(n.startswith("cam_attic has a stream but no calibration") for n in notes)

    def test_a_permanent_marker_without_a_placement_is_refused(self, room):
        data = _with(room)
        data["runtime"]["permanent_marker_ids"] = [0, 42]
        with pytest.raises(ValueError, match=r"\[42\]"):
            RoomConfig.from_dict(data)

    def test_a_non_positive_sweep_interval_is_refused(self, room):
        data = _with(room)
        data["runtime"]["sweep_interval_s"] = 0
        with pytest.raises(ValueError, match="sweep_interval_s"):
            RoomConfig.from_dict(data)

    def test_a_camera_without_a_stream_or_a_visible_marker_is_reported(self, room):
        data = _with(room)
        del data["runtime"]["streams"]["cam_sw"]
        data["runtime"]["permanent_marker_ids"] = [0]
        notes = RoomConfig.from_dict(data).warnings()
        assert "cam_sw has no stream configured and will not be used" in notes
        assert any(n.startswith("cam_sw cannot see any permanent marker") for n in notes)
