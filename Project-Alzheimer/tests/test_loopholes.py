"""Loopholes found in a critical review, each pinned by a test.

Every case here produced a wrong or misleading answer before its fix, in a
situation a real home will produce: a detector that repeats itself, calls a
phone a remote, or misses a dull wallet; an object on a seat nobody put in the
surface model; a server that restarts; a camera that streams at the wrong size.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.clock import ManualClock
from perception.config import RuntimeConfig
from perception.detection import Detection, DetectorProfile, MockDetector, SceneObject
from perception.geometry.errors import GeometryError
from perception.geometry.estimator import METHOD_MULTI_VIEW, METHOD_SINGLE_VIEW, PositionFix
from perception.runtime.pipeline import PerceptionPipeline
from perception.runtime.sources import redact
from perception.simulation import default_room
from perception.storage import ItemStore
from perception.tracking import ObjectTracker, Track, TrackerConfig, TrackState

START = 1_700_000_000.0
FRAME = np.zeros((720, 1280, 3), np.uint8)


@pytest.fixture(scope="module")
def room():
    return default_room(with_distortion=True)


def _frames(room):
    return {name: FRAME for name in room.cameras}


class _Duplicating:
    """Every box comes with a slightly shifted copy, as an un-suppressed detector's often do."""

    def __init__(self, inner):
        self.inner = inner

    def detect(self, frame, camera, timestamp):
        found = self.inner.detect(frame, camera, timestamp)
        return found + [Detection(d.camera_name, d.label, d.score * 0.9, d.bbox_px + np.array([2.0, 1.0, 2.0, 1.0]),
                                  d.timestamp) for d in found]


class _FlipsPhoneToRemote:
    """Every fifth phone box is labelled "remote": an argmax near a tie."""

    def __init__(self, inner):
        self.inner, self.count = inner, 0

    def detect(self, frame, camera, timestamp):
        out = []
        for d in self.inner.detect(frame, camera, timestamp):
            if d.label == "phone":
                self.count += 1
                if self.count % 5 == 0:
                    d = Detection(d.camera_name, "remote", d.score, d.bbox_px, d.timestamp)
            out.append(d)
        return out


class TestImpossibleTriangulations:
    def test_rays_meeting_below_the_floor_are_not_reported_as_a_position(self, room):
        estimator = room.estimator()
        below = np.array([2.0, 1.3, -0.6])
        pairs = [(room.cameras[name], room.cameras[name].project_one(below)[0]) for name in ("cam_sw", "cam_ne")]
        try:
            fix = estimator.estimate(pairs)
        except GeometryError:
            return
        assert fix.method == METHOD_SINGLE_VIEW and fix.quality["fell_back_from_multi_view"]

    def test_rays_meeting_outside_the_house_are_not_reported_either(self, room):
        estimator = room.estimator()
        outside = np.array([2.5, 6.0, 0.8])
        pairs = [(room.cameras[name], room.cameras[name].project_one(outside)[0]) for name in ("cam_sw", "cam_se")]
        try:
            fix = estimator.estimate(pairs)
        except GeometryError:
            return
        assert fix.method != METHOD_MULTI_VIEW


class TestRestarts:
    def test_a_new_run_does_not_reuse_the_last_runs_track_ids(self, room):
        from perception.config import ItemConfig, RoomConfig

        config = RoomConfig(name="t", width_m=room.width_m, depth_m=room.depth_m, height_m=room.height_m,
                            surfaces=room.surface_model, cameras=room.cameras, items=[ItemConfig("g", "glasses", "the glasses")])
        glasses = SceneObject("g", "glasses", room.point_on("dining_table", 0.4, 0.5), size_m=0.14)
        ids = []
        for start in (START, START + 3600.0):
            clock = ManualClock(start)
            pipeline = PerceptionPipeline.from_config(config, MockDetector(cameras=room.cameras, objects=[glasses],
                                                                           perfect=True), ItemStore(clock=clock))
            pipeline.step(_frames(room), clock.now())
            ids.append(pipeline.tracker.tracks[0].track_id)
        assert ids[0] != ids[1]

    def test_an_items_label_cannot_change_under_its_recorded_positions(self, clock):
        store = ItemStore(clock=clock)
        store.register_item("remote_tv", "remote", "the TV remote")
        registered = store.items()[0]["registered_at"]
        clock.advance(3600.0)
        store.register_item("remote_tv", "remote", "the remote")  # a restart, with a friendlier name
        row = store.items()[0]
        assert row["display_name"] == "the remote" and row["registered_at"] == registered
        with pytest.raises(ValueError, match="new item_id"):
            store.register_item("remote_tv", "phone")


class TestDuplicateBoxes:
    def test_a_second_box_on_the_same_object_does_not_become_a_second_object(self, room):
        objects = [SceneObject("g", "glasses", room.point_on("dining_table", 0.4, 0.5), size_m=0.14),
                   SceneObject("r", "remote", room.point_on("coffee_table", 0.5, 0.5), size_m=0.16)]
        detector = _Duplicating(MockDetector(cameras=room.cameras, objects=objects, perfect=True))
        tracker = ObjectTracker(estimator=room.estimator())
        for t in range(12):
            tracker.update({name: detector.detect(None, name, float(t)) for name in room.cameras}, float(t))
        assert sorted(t.label for t in tracker.tracks) == ["glasses", "remote"]

    def test_a_small_objects_twin_box_overlapping_it_by_less_than_half_is_still_a_twin(self, room):
        # A 12 px box shifted 4 px overlaps its twin by under half: overlap alone lets it through.
        keys = [SceneObject("k", "keys", room.point_on("kitchen_counter", 0.5, 0.5), size_m=0.08)]
        inner = MockDetector(cameras=room.cameras, objects=keys, perfect=True)

        class Shifted:
            def detect(self, frame, camera, timestamp):
                found = inner.detect(frame, camera, timestamp)
                return found + [Detection(d.camera_name, d.label, d.score * 0.9, d.bbox_px + np.array([4.0, 4.0, 4.0, 4.0]),
                                          d.timestamp) for d in found]

        box = inner.detect(None, "cam_sw", 0.0)[0]
        twin = Detection("cam_sw", "keys", 0.9, box.bbox_px + 4.0, 0.0)
        assert box.iou(twin) < 0.5
        tracker = ObjectTracker(estimator=room.estimator())
        for t in range(12):
            tracker.update({name: Shifted().detect(None, name, float(t)) for name in room.cameras}, float(t))
        assert [t.label for t in tracker.tracks] == ["keys"]

    def test_the_detector_keeps_only_the_best_of_overlapping_boxes(self):
        torch = pytest.importorskip("torch")

        from perception.detection.huggingface import OpenVocabularyDetector

        class Processor:
            def __call__(self, **kwargs):
                return {"pixel_values": torch.zeros(1, 3, 8, 8), "input_ids": torch.zeros(1, 1, dtype=torch.long)}

            def post_process_grounded_object_detection(self, outputs, **kwargs):
                return [{"scores": torch.tensor([0.60, 0.55, 0.50]), "labels": torch.tensor([0, 0, 0]),
                         "boxes": torch.tensor([[10., 10., 50., 30.], [12., 11., 51., 31.], [200., 200., 240., 220.]])}]

        class Model:
            config = type("config", (), {"model_type": "owlv2"})

            def __call__(self, **inputs):
                return {"logits": torch.zeros(1, 3, 1)}

        frame = np.zeros((300, 300, 3), np.uint8)
        for nms, expected in ((0.5, 2), (None, 3)):
            detector = OpenVocabularyDetector(prompts={"eyeglasses": "glasses"}, false_alarms_per_image=None,
                                              score_threshold=0.1, verify_on_load=False, nms_iou=nms)
            detector._model, detector._processor = Model(), Processor()
            assert len(detector.detect(frame, "cam", 0.0)) == expected


class TestLabelFlips:
    def test_a_phone_sometimes_called_a_remote_is_not_answered_as_the_remote(self, room):
        phone = SceneObject("phone", "phone", room.point_on("kitchen_counter", 0.5, 0.5), size_m=0.15)
        detector = _FlipsPhoneToRemote(MockDetector(cameras=room.cameras, objects=[phone], perfect=True))
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("phone", "phone", unique_in_home=True)
        tracker.register_item("remote", "remote", unique_in_home=True)
        for t in range(60):
            tracker.update({name: detector.detect(None, name, float(t)) for name in room.cameras}, float(t))
            assert tracker.track_for_item("remote") is None, f"sweep {t}: the phone answered for the remote"
        assert tracker.track_for_item("phone") is not None


class TestPoorlyDetectedItems:
    def test_a_rarely_found_object_needs_more_misses_than_a_reliably_found_one(self, room):
        tracker = ObjectTracker(estimator=room.estimator())
        reliable, rare = Track("a", "glasses", 0.0), Track("b", "wallet", 0.0)
        reliable._looks.extend([True] * 40)
        rare._looks.extend(([True] + [False] * 4) * 8)
        assert tracker.misses_for_absence(reliable) <= 3
        assert tracker.misses_for_absence(rare) >= 15

    def test_the_run_of_misses_being_judged_does_not_lower_the_bar(self):
        track = Track("a", "wallet", 0.0)
        track._looks.extend([True] * 10)
        before = track.detection_rate_lower_bound()
        track._looks.extend([False] * 6)
        track.consecutive_misses = 6
        assert track.detection_rate_lower_bound() == pytest.approx(before)

    def test_a_wallet_sitting_still_is_not_repeatedly_declared_gone(self, room):
        clock = ManualClock(START)
        store = ItemStore(clock=clock)
        wallet = SceneObject("wallet", "wallet", room.point_on("dining_table", 0.4, 0.5), size_m=0.11)
        detector = MockDetector(cameras=room.cameras, objects=[wallet], profile=DetectorProfile.measured_per_item(),
                                rng=np.random.default_rng(0))
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("wallet", "wallet", unique_in_home=True)
        store.register_item("wallet", "wallet")
        pipeline = PerceptionPipeline(detector, tracker, store, ["wallet"])
        gone = 0
        for _ in range(900):  # half an hour; the fixed rule said "gone" about 26 times
            gone += sum(line == "wallet disappeared" for line in pipeline.step(_frames(room), clock.now()).events)
            clock.advance(2.0)
        assert gone <= 3


class TestObjectsOnUnmodelledSurfaces:
    def test_a_phone_on_a_seat_the_model_lacks_is_one_object_in_the_right_place(self, room):
        seat = np.array([3.4, 3.0, 0.45])  # the model has only floor here
        clock = ManualClock(START)
        store = ItemStore(clock=clock)
        detector = MockDetector(cameras=room.cameras, objects=[SceneObject("phone", "phone", seat, size_m=0.15)],
                                profile=DetectorProfile.measured_per_item(), rng=np.random.default_rng(1))
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("phone", "phone", unique_in_home=True)
        store.register_item("phone", "phone")
        pipeline = PerceptionPipeline(detector, tracker, store, ["phone"])
        most, errors = 0, []
        for n in range(240):
            pipeline.step(_frames(room), clock.now())
            most = max(most, sum(1 for t in tracker.reportable_tracks
                                 if t.label == "phone" and t.state is TrackState.CONFIRMED))
            track = tracker.track_for_item("phone")
            if n >= 90 and track is not None:
                errors.append(float(np.linalg.norm(track.position_world[:2] - seat[:2])))
            clock.advance(2.0)
        assert most == 1
        assert errors and np.median(errors) < 0.1 and max(errors) < 0.5

    def test_one_camera_passing_through_a_triangulated_position_confirms_it(self, room):
        glasses = SceneObject("g", "glasses", room.point_on("dining_table", 0.4, 0.5), size_m=0.14)
        detector = MockDetector(cameras=room.cameras, objects=[glasses], perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        for t in range(4):
            tracker.update(detector.detect_all(float(t)), float(t))
        (track,) = tracker.tracks
        before = track.position_world.copy()
        tracker.update({"cam_se": detector.detect(None, "cam_se", 4.0)}, 4.0)
        assert np.allclose(track.position_world, before) and track.last_seen == 4.0

    def test_a_triangulated_fix_replaces_a_position_that_rested_on_assumed_surfaces(self):
        def fix(point, assumed):
            return PositionFix(point_world=np.array(point), confidence=0.9,
                               method=METHOD_SINGLE_VIEW if assumed else METHOD_MULTI_VIEW,
                               camera_names=("a",) if assumed else ("a", "b"), surface_assumed=assumed)

        track = Track("a", "phone", 0.0)
        for t in range(3):
            track.update(fix([3.9, 3.5, 0.0], True), float(t))
        assert track.update(fix([3.4, 3.0, 0.52], False), 3.0) is True
        assert np.allclose(track.position_world, [3.4, 3.0, 0.52])


class TestHonestWording:
    def test_a_position_resting_on_an_assumed_surface_is_said_to_be_probable(self, clock):
        store = ItemStore(clock=clock)
        store.register_item("phone", "phone", "your phone")
        store.record_fix("phone", PositionFix(point_world=np.array([3.9, 3.5, 0.0]), confidence=0.6,
                                              method=METHOD_SINGLE_VIEW, camera_names=("cam_se",),
                                              surface_name="floor", surface_assumed=True))
        assert store.where_is("phone").describe() == "I can see your phone now, probably on the floor."
        store.record_fix("phone", PositionFix(point_world=np.array([2.0, 1.3, 0.75]), confidence=0.9,
                                              method=METHOD_MULTI_VIEW, camera_names=("cam_se", "cam_sw"),
                                              surface_name="dining_table"))
        assert store.where_is("phone").describe() == "I can see your phone now, on the dining table."

    def test_a_measured_position_replaces_a_guessed_one_even_when_close(self, clock):
        store = ItemStore(clock=clock)
        store.register_item("phone", "phone", "your phone")
        guess = PositionFix(point_world=np.array([2.0, 1.3, 0.75]), confidence=0.6, method=METHOD_SINGLE_VIEW,
                            camera_names=("cam_se",), surface_name="dining_table", surface_assumed=True)
        measured = PositionFix(point_world=np.array([2.05, 1.32, 0.76]), confidence=0.9, method=METHOD_MULTI_VIEW,
                               camera_names=("cam_se", "cam_sw"), surface_name="dining_table")
        store.record_fix("phone", guess)
        assert store.record_fix("phone", measured) == "moved"
        assert store.where_is("phone").describe() == "I can see your phone now, on the dining table."
        assert store.record_fix("phone", measured) is None  # and once is enough


class TestCamerasAndTiming:
    def test_camera_passwords_do_not_reach_the_logs(self):
        assert redact("rtsp://admin:p@ss:w0rd@192.168.1.21:554/stream1") == "rtsp://admin:***@192.168.1.21:554/stream1"
        assert redact("rtsp://192.168.1.21/stream1") == "rtsp://192.168.1.21/stream1"
        assert redact(0) == "0"

    def test_a_hung_network_stream_cannot_block_for_opencvs_thirty_seconds(self, monkeypatch):
        cv2 = pytest.importorskip("cv2")
        from perception.runtime import sources

        calls = []
        monkeypatch.setattr(cv2, "VideoCapture", lambda *args: calls.append(args))
        sources._default_capture("rtsp://cam/stream1")
        sources._default_capture(0)
        (url_args, device_args) = calls
        assert url_args[1] == cv2.CAP_FFMPEG and cv2.CAP_PROP_READ_TIMEOUT_MSEC in url_args[2]
        assert device_args == (0,)

    def test_frames_from_different_moments_are_not_combined(self):
        assert RuntimeConfig().max_frame_age_s <= 2.0

    def test_the_servers_visible_window_is_what_every_reader_uses(self, tmp_path, clock):
        path = tmp_path / "items.sqlite"
        fix = PositionFix(point_world=np.array([1.0, 1.0, 0.75]), confidence=0.9, method=METHOD_MULTI_VIEW,
                          camera_names=("a", "b"))
        with ItemStore(path, clock=clock) as server, ItemStore(path, clock=clock, read_only=True) as reader:
            server.register_item("g", "glasses")
            server.record_fix("g", fix)
            clock.advance(60.0)
            assert reader.where_is("g").status == "seen_earlier"
            server.publish_visible_timeout(135.0)  # a server sweeping every 45 s
            assert reader.where_is("g").status == "visible"

    def test_slow_sweeps_widen_the_visible_window(self, room, clock):
        from perception.run import Runtime

        runtime = Runtime.__new__(Runtime)
        runtime.pipeline = type("P", (), {"store": ItemStore(clock=clock)})()
        runtime._last_sweep_at, runtime._sweep_period_s = None, None
        for _ in range(8):
            runtime._keep_visible_window_ahead_of_sweeps(clock.now())
            clock.advance(45.0)
        assert runtime.store.effective_visible_timeout() >= 100.0
