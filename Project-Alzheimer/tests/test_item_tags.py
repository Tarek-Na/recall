from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from experiments.key_camera_layouts import layouts
from experiments.key_tag_geometry import render
from perception.clock import ManualClock
from perception.config import RoomConfig
from perception.detection.base import Detection
from perception.detection.item_tags import configure_tags
from perception.geometry.calibration import marker_corner_points
from perception.geometry.camera import CameraIntrinsics
from perception.geometry.tag_position import estimate_tag_centre
from perception.run import build_runtime
from perception.simulation import default_room
from perception.storage import ItemStore


class Lookalike:
    labels = ("keys", "remote")

    def detect(self, frame, camera_name, timestamp):
        return [Detection(camera_name, "keys", .9, [20, 20, 40, 40], timestamp)]


def config():
    return RoomConfig.load(Path(__file__).parents[1] / "config/room.example.json")


@pytest.mark.parametrize("tag", ["keys_front_door=0", "keys_front_door=50", "unknown=49", "remote_tv=49"])
def test_invalid_registration_is_refused(tag):
    with pytest.raises(ValueError):
        configure_tags(config(), Lookalike(), [tag], {})


def test_unmarked_lookalike_cannot_inherit_tag_identity():
    detector = configure_tags(config(), Lookalike(), ["keys_front_door=49"], {})
    frame = np.full((720, 1280, 3), 145, np.uint8)
    assert detector.detect(frame, "cam", 1.) == []


def test_small_tag_survives_a_larger_frame_without_resizing():
    detector = configure_tags(config(), Lookalike(), ["phone_mobile=49"], {})
    marker = cv2.aruco.generateImageMarker(detector.dictionary, 49, 18)
    for width in (1280, 2560):
        frame = np.full((720, width), 145, np.uint8)
        frame[90:130, 90:130] = 255
        frame[101:119, 101:119] = marker
        found = [d for d in detector.detect(frame, "cam", 1.) if d.label == "phone"]
        assert len(found) == 1
        assert np.allclose(found[0].centroid_px, [109.5, 109.5], atol=1)


def test_blurred_phone_marker_keeps_its_projected_position():
    cfg = config()
    detector = configure_tags(cfg, Lookalike(), ["phone_mobile=49"], {})
    camera = cfg.cameras["cam_sw"]
    lens = camera.intrinsics
    camera = replace(camera, intrinsics=CameraIntrinsics.from_fov(
        2560, 1440, lens.horizontal_fov_deg, distortion=lens.distortion))
    point = default_room().point_on("dining_table", clearance_m=.015)
    rng = np.random.default_rng(5)
    frame = render(camera, point, .055, rng.uniform(0, 360), rng, 1.2, 1.)
    found = [d for d in detector.detect(frame, camera.name, 1.) if d.label == "phone"]
    assert len(found) == 1
    expected, visible = camera.project_one(point)
    assert visible and np.linalg.norm(found[0].centroid_px - expected) < 2.


def test_one_camera_known_size_and_invalid_corners():
    room = default_room()
    camera = layouts(room)["two_wide_two_detail"][-1]
    point = room.point_on("dining_table", clearance_m=.015)
    pixels, visible = camera.project(marker_corner_points(point[:2], .06, height_m=point[2]))
    assert visible.all()
    assert np.allclose(estimate_tag_centre(camera, pixels, .06), point, atol=1e-6)
    assert estimate_tag_centre(camera, pixels[::-1], .06) is None
    assert estimate_tag_centre(camera, np.zeros((4, 2)), .06) is None


def test_decoded_tag_reaches_the_register_via_real_tracking():
    room = default_room()
    cameras = layouts(room)["two_wide_two_detail"][-2:]
    cfg = replace(config(), cameras={c.name: c for c in cameras})
    point = room.point_on("dining_table", clearance_m=.015)
    rng = np.random.default_rng(9)
    frames = {c.name: cv2.cvtColor(render(c, point, .06, 20, rng, .55, 1.), cv2.COLOR_GRAY2BGR)
              for c in cameras}
    clock = ManualClock(1_800_000_000.)
    with ItemStore(clock=clock) as store:
        runtime = build_runtime(cfg, detector=Lookalike(), sources={}, store=store, clock=clock,
                                item_tags=["keys_front_door=49"])
        for _ in range(8):
            report = runtime.pipeline.step(frames, clock.now())
            assert not report.cameras_skipped
            clock.advance(1.)
        status = store.where_is("keys_front_door")
        assert status.status == "visible" and not status.surface_assumed
        assert np.linalg.norm(status.position_world - point) < .02
        for frame in frames.values():
            frame.fill(145)
        observed = status.last_seen_at
        runtime.pipeline.step(frames, clock.now())
        assert store.where_is("keys_front_door").last_seen_at == observed
