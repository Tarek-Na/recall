"""The live system, with every part that touches hardware replaced.

A mock detector stands in for OWLv2, fake captures for the cameras, rendered
images for the drift check, and a manual clock for time -- so what is tested is
the wiring: which frames are used, what is written, when a camera is dropped,
and what the person would be told.
"""

from __future__ import annotations

import threading
import time
from unittest.mock import Mock

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

import perception.run as server  # noqa: E402
from perception.clock import ManualClock  # noqa: E402
from perception.config import ItemConfig, RoomConfig, RuntimeConfig  # noqa: E402
from perception.detection import MockDetector, SceneObject  # noqa: E402
from perception.geometry.calibration import MarkerLayout  # noqa: E402
from perception.geometry.camera import Camera  # noqa: E402
from perception.geometry.frames import Pose  # noqa: E402
from perception.run import build_runtime, main  # noqa: E402
from perception.runtime import (  # noqa: E402
    DRIFT_OK,
    DRIFTED,
    INCONSISTENT,
    NO_MARKER,
    DriftMonitor,
    LiveSource,
    PerceptionPipeline,
    VideoFileSource,
    open_source,
)
from perception.simulation import default_room  # noqa: E402
from perception.simulation.render import PlacedMarker, render_view  # noqa: E402
from perception.storage import ItemStore  # noqa: E402
from perception.tracking import TrackerConfig  # noqa: E402

START = 1_700_000_000.0
MARKER_SIZE = 0.30
MARKERS = [
    PlacedMarker(0, (0.6, 0.6), 0.0, 0), PlacedMarker(1, (3.2, 2.2), 0.0, 30),
    PlacedMarker(2, (2.3, 3.3), 0.0, 90), PlacedMarker(3, (4.3, 2.6), 0.0, 180),
    PlacedMarker(4, (1.0, 2.2), 0.0, 270), PlacedMarker(5, (3.0, 0.45), 0.0, 45),
]


@pytest.fixture(scope="module")
def pinhole_room():
    return default_room(with_distortion=False)


def _items():
    return [
        ItemConfig("glasses_reading", "glasses", "your reading glasses"),
        ItemConfig("remote_tv", "remote", "the TV remote", unique_in_home=True),
    ]


def _config(room, **runtime):
    layout = MarkerLayout(MARKER_SIZE, {m.marker_id: m.placement() for m in MARKERS}, origin_marker_id=0)
    return RoomConfig(
        name="test", width_m=room.width_m, depth_m=room.depth_m, height_m=room.height_m,
        surfaces=room.surface_model, cameras=room.cameras, marker_layout=layout, items=_items(),
        runtime=RuntimeConfig(streams={name: f"fake://{name}" for name in room.cameras},
                              permanent_marker_ids=[0, 1, 2, 3, 4, 5], **runtime),
    )


def _scene(room):
    return [
        SceneObject("g", "glasses", room.point_on("dining_table", 0.4, 0.5), size_m=0.14),
        SceneObject("r", "remote", room.point_on("coffee_table", 0.5, 0.5), size_m=0.16),
    ]


def _yawed(camera, degrees):
    theta = np.radians(degrees)
    turn = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    rotation = camera.pose.R_cam_from_world @ turn.T
    return Camera(camera.name, camera.intrinsics, Pose(rotation, -rotation @ camera.position_world))


class _StillSource:
    """A camera that always offers the same frame, stamped by the clock."""

    def __init__(self, frame, clock, frozen_at=None):
        self.frame, self.clock, self.frozen_at, self.closed = frame, clock, frozen_at, False

    def read(self):
        return self.frame, self.frozen_at if self.frozen_at is not None else self.clock.now()

    def close(self):
        self.closed = True


class TestPipeline:
    def _pipeline(self, room, objects, store):
        config = _config(room)
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        return PerceptionPipeline.from_config(config, detector, store, TrackerConfig(lost_after_s=3.0))

    def _frames(self, room):
        return {name: np.zeros((camera.intrinsics.height, camera.intrinsics.width, 3), np.uint8)
                for name, camera in room.cameras.items()}

    def test_the_only_remote_is_stored_as_the_remote_and_glasses_as_a_sighting(self, pinhole_room):
        clock = ManualClock(START)
        store = ItemStore(clock=clock)
        pipeline = self._pipeline(pinhole_room, _scene(pinhole_room), store)
        for _ in range(8):
            report = pipeline.step(self._frames(pinhole_room), clock.now())
            clock.advance(1.0)

        remote = store.where_is("remote_tv")
        assert remote.status == "visible" and remote.surface_name == "coffee_table"
        assert remote.identity_basis == "unique_in_home"

        glasses = store.where_is("glasses_reading")
        assert glasses.status == "unknown"
        assert "I can see a pair of glasses on the dining table right now, but I can't tell whose." \
            in glasses.describe()
        assert report.unidentified_tracks == 1 and len(report.cameras_used) == 4

    @pytest.mark.parametrize("first_size", [0.15, 0.6])
    def test_size_check_keeps_a_whole_item_bound_when_partly_hidden(self, pinhole_room, first_size):
        room = pinhole_room
        config = _config(room)
        config.items = [ItemConfig("case", "suitcase", "my suitcase", unique_in_home=True,
                                   size_m=(0.6, 0.4, 0.2))]
        position = room.point_on("coffee_table", 0.5, 0.5)
        obj = SceneObject("case", "suitcase", position, size_m=first_size)
        detector = MockDetector(cameras=room.cameras, objects=[obj], perfect=True)
        clock = ManualClock(START)
        store = ItemStore(clock=clock)
        pipeline = PerceptionPipeline.from_config(config, detector, store)
        frames = self._frames(room)
        for _ in range(6):
            pipeline.step(frames, clock.now())
            clock.advance(1.0)
        if first_size == 0.15:
            assert store.where_is("case").status == "unknown"
            assert not pipeline.tracker.reportable_tracks
            return

        track = pipeline.tracker.track_for_item("case")
        assert track is not None and store.where_is("case").status == "visible"
        largest = track.largest_view_m
        detector.set_objects([SceneObject("case", "suitcase", position, size_m=0.15)])
        for _ in range(6):
            report = pipeline.step(frames, clock.now())
            assert "case disappeared" not in report.events
            assert pipeline.tracker.track_for_item("case") is track
            clock.advance(1.0)
        assert track.largest_view_m == largest
        assert store.where_is("case").status == "visible"

    def test_objects_that_leave_are_recorded_as_gone(self, pinhole_room):
        clock = ManualClock(START)
        store = ItemStore(clock=clock)
        objects = _scene(pinhole_room)
        pipeline = self._pipeline(pinhole_room, objects, store)
        for _ in range(6):
            pipeline.step(self._frames(pinhole_room), clock.now())
            clock.advance(1.0)
        pipeline.detector.set_objects([])
        events = []
        for _ in range(8):
            events += pipeline.step(self._frames(pinhole_room), clock.now()).events
            clock.advance(1.0)
        assert "remote_tv disappeared" in events
        assert any(line.startswith("unidentified") and line.endswith("disappeared") for line in events)
        clock.advance(600.0)
        assert store.where_is("remote_tv").status == "seen_earlier"
        assert "about 10 minutes ago" in store.where_is("glasses_reading").describe()

    def test_distrusted_and_frameless_cameras_are_left_out_with_a_reason(self, pinhole_room):
        clock = ManualClock(START)
        pipeline = self._pipeline(pinhole_room, _scene(pinhole_room), ItemStore(clock=clock))
        frames = self._frames(pinhole_room)
        frames["cam_ne"] = None
        pipeline.distrust("cam_sw", "drifted 10.2 px from calibration")
        report = pipeline.step(frames, clock.now())
        assert report.cameras_skipped == {"cam_ne": "no fresh frame", "cam_sw": "drifted 10.2 px from calibration"}
        assert set(report.cameras_used) == {"cam_se", "cam_nw"}
        pipeline.trust("cam_sw")
        assert "cam_sw" in pipeline.step(frames, clock.now() + 1).cameras_used

    def _settled(self, room, clock, objects=None):
        store = ItemStore(clock=clock)
        pipeline = self._pipeline(room, objects or _scene(room), store)
        for _ in range(6):
            pipeline.step(self._frames(room), clock.now())
            clock.advance(1.0)
        return pipeline, store

    def _dark(self, pipeline, room, clock, seconds):
        events, reports = [], []
        for _ in range(int(seconds)):
            reports.append(pipeline.step({name: None for name in room.cameras}, clock.now()))
            events += reports[-1].events
            clock.advance(1.0)
        return events, reports

    def test_an_outage_is_neither_a_departure_nor_a_sighting(self, pinhole_room):
        clock = ManualClock(START)
        pipeline, store = self._settled(pinhole_room, clock)
        last_look = clock.now() - 1.0

        events, reports = self._dark(pipeline, pinhole_room, clock, 60)
        assert events == []
        assert reports[-1].unwatched_tracks == 2

        # Not "visible": nobody has looked for a minute. Not "gone" either.
        remote = store.where_is("remote_tv")
        assert remote.status == "seen_earlier" and remote.disappeared_at is None
        assert remote.last_seen_at == pytest.approx(last_look)
        assert "I last saw the TV remote on the coffee table" in remote.describe()

        # The cameras return and everything is where it was: no fresh arrivals.
        for _ in range(3):
            events += pipeline.step(self._frames(pinhole_room), clock.now()).events
            clock.advance(1.0)
        assert events == []
        assert store.where_is("remote_tv").status == "visible"
        assert "right now" in store.where_is("glasses_reading").describe()

    def test_what_was_taken_during_an_outage_is_reported_once_cameras_return(self, pinhole_room):
        clock = ManualClock(START)
        pipeline, store = self._settled(pinhole_room, clock)
        self._dark(pipeline, pinhole_room, clock, 120)
        pipeline.detector.set_objects([])

        events = []
        for _ in range(3):
            events += pipeline.step(self._frames(pinhole_room), clock.now()).events
            clock.advance(1.0)
        assert events == []  # three seconds of looking is not yet enough
        for _ in range(3):
            events += pipeline.step(self._frames(pinhole_room), clock.now()).events
            clock.advance(1.0)
        assert "remote_tv disappeared" in events
        assert any(line.startswith("unidentified") and line.endswith("disappeared") for line in events)

    def test_one_camera_down_does_not_hide_a_departure_the_others_see(self, pinhole_room):
        clock = ManualClock(START)
        pipeline, _ = self._settled(pinhole_room, clock)
        pipeline.detector.set_objects([])
        events = []
        for _ in range(6):
            frames = self._frames(pinhole_room)
            frames["cam_se"] = None
            events += pipeline.step(frames, clock.now()).events
            clock.advance(1.0)
        assert "remote_tv disappeared" in events

    def test_a_frame_at_the_wrong_resolution_is_not_used(self, pinhole_room):
        clock = ManualClock(START)
        pipeline = self._pipeline(pinhole_room, _scene(pinhole_room), ItemStore(clock=clock))
        frames = self._frames(pinhole_room)
        frames["cam_se"] = np.zeros((360, 640, 3), np.uint8)  # the camera's sub-stream
        report = pipeline.step(frames, clock.now())
        assert report.cameras_skipped == {"cam_se": "frame is 640x360 but it was calibrated at 1280x720"}

    def test_a_detector_failure_costs_only_that_camera(self, pinhole_room):
        clock = ManualClock(START)
        pipeline, store = self._settled(pinhole_room, clock)
        detect = pipeline.detector.detect

        def broken_on_ne(frame, camera, timestamp):
            if camera == "cam_ne":
                raise RuntimeError("CUDA error: out of memory")
            return detect(frame, camera, timestamp)

        pipeline.detector.detect = broken_on_ne
        report = pipeline.step(self._frames(pinhole_room), clock.now())
        assert report.cameras_skipped == {"cam_ne": "detector failed: RuntimeError: CUDA error: out of memory"}
        assert set(report.cameras_used) == {"cam_sw", "cam_se", "cam_nw"}
        assert store.where_is("remote_tv").status == "visible"


class _FakeCapture:
    """A VideoCapture stand-in: a list of frames, then failure."""

    def __init__(self, frames, opened=True):
        self.frames, self.opened, self.released = list(frames), opened, False

    def isOpened(self):
        return self.opened

    def read(self):
        if self.frames:
            return True, self.frames.pop(0)
        return False, None

    def release(self):
        self.released = True


class TestSources:
    def test_a_video_file_plays_frame_by_frame_then_ends(self):
        frames = [np.full((2, 2, 3), i, np.uint8) for i in range(3)]
        source = VideoFileSource("cam", "clip.mp4", clock=ManualClock(START),
                                 capture_factory=lambda spec: _FakeCapture(frames))
        values = [source.read()[0][0, 0, 0] for _ in range(3)]
        assert values == [0, 1, 2] and source.read() == (None, None)

    def test_an_unopenable_file_is_refused(self):
        with pytest.raises(OSError, match="cannot open"):
            VideoFileSource("cam", "missing.mp4", capture_factory=lambda spec: _FakeCapture([], opened=False))

    def test_a_live_source_keeps_only_the_newest_frame(self):
        frames = [np.full((2, 2, 3), i, np.uint8) for i in range(50)]
        gate = threading.Event()

        def factory(spec):
            gate.set()
            return _FakeCapture(frames)

        source = LiveSource("cam", "rtsp://x", capture_factory=factory, sleep=lambda s: time.sleep(0.001))
        try:
            deadline = time.time() + 5
            while source.health().frames < 50 and time.time() < deadline:
                time.sleep(0.01)
            frame, captured_at = source.read()
            assert frame[0, 0, 0] == 49 and captured_at is not None
        finally:
            source.close()

    def test_a_dropped_stream_is_reconnected(self):
        attempts = []

        def factory(spec):
            attempts.append(spec)
            # First connection fails outright; the second delivers a frame.
            return _FakeCapture([np.ones((2, 2, 3), np.uint8)], opened=len(attempts) > 1)

        source = LiveSource("cam", "rtsp://x", capture_factory=factory, sleep=lambda s: time.sleep(0.001))
        try:
            deadline = time.time() + 5
            while source.health().frames == 0 and time.time() < deadline:
                time.sleep(0.01)
            health = source.health()
            assert health.frames == 1 and health.reconnects >= 1 and "cannot open" in health.last_error
        finally:
            source.close()

    def test_device_indices_and_urls_are_live_everything_else_a_file(self):
        factory = lambda spec: _FakeCapture([])  # noqa: E731
        live = open_source("cam", 0, capture_factory=factory)
        stream = open_source("cam", "rtsp://camera/1", capture_factory=factory)
        recording = open_source("cam", "recordings/cam.mp4", capture_factory=factory)
        try:
            assert isinstance(live, LiveSource) and isinstance(stream, LiveSource)
            assert isinstance(recording, VideoFileSource)
        finally:
            live.close()
            stream.close()


class TestDriftMonitor:
    @pytest.fixture(scope="class")
    def monitor(self, pinhole_room):
        layout = MarkerLayout(MARKER_SIZE, {m.marker_id: m.placement() for m in MARKERS}, origin_marker_id=0)
        return DriftMonitor(pinhole_room.cameras, layout, [m.marker_id for m in MARKERS])

    def test_an_undisturbed_camera_is_within_budget(self, pinhole_room, monitor):
        camera = pinhole_room.cameras["cam_se"]
        check = monitor.check("cam_se", render_view(camera, MARKERS, MARKER_SIZE, seed=1))
        assert check.status == DRIFT_OK and check.worst_px < 1.0

    def test_a_knocked_camera_is_reported_as_drifted(self, pinhole_room, monitor):
        knocked = _yawed(pinhole_room.cameras["cam_se"], 1.0)
        check = monitor.check("cam_se", render_view(knocked, MARKERS, MARKER_SIZE, seed=1))
        assert check.status == DRIFTED and "recalibrate" in check.describe()

    def test_one_moved_marker_is_not_mistaken_for_a_moved_camera(self, pinhole_room, monitor):
        moved = [m if m.marker_id != 1 else PlacedMarker(1, (3.5, 2.2), 0.0, 30) for m in MARKERS]
        check = monitor.check("cam_se", render_view(pinhole_room.cameras["cam_se"], moved, MARKER_SIZE, seed=1))
        assert check.status == INCONSISTENT

    def test_no_marker_in_view_is_said_plainly(self, pinhole_room, monitor):
        frame = render_view(pinhole_room.cameras["cam_se"], [], MARKER_SIZE, seed=1)
        assert monitor.check("cam_se", frame).status == NO_MARKER


class TestRuntime:
    def _runtime(self, room, clock, frames, *, frozen=None, **runtime):
        config = _config(room, **runtime)
        detector = MockDetector(cameras=room.cameras, objects=_scene(room), perfect=True)
        sources = {name: _StillSource(frame, clock, (frozen or {}).get(name)) for name, frame in frames.items()}
        built = build_runtime(config, detector=detector, sources=sources,
                              store=ItemStore(clock=clock), clock=clock)
        return built, sources

    def test_capture_window_keeps_largest_synchronized_group(self, pinhole_room):
        clock = ManualClock(START)
        names = list(pinhole_room.cameras)
        frames = {name: np.zeros((camera.intrinsics.height, camera.intrinsics.width, 3), np.uint8)
                  for name, camera in pinhole_room.cameras.items()}
        times = dict(zip(names, (START-.4, START-.45, START-.49, START-.02)))
        runtime, _ = self._runtime(pinhole_room, clock, frames, frozen=times,
                                    max_inter_camera_skew_s=.12)
        try:
            report = runtime.sweep()
            assert set(report.cameras_used) == set(names[:3])
            assert "capture window" in report.cameras_skipped[names[3]]
            assert runtime.config.runtime.from_dict(runtime.config.runtime.to_dict()).max_inter_camera_skew_s == .12
        finally:
            runtime.close()

    def _rendered(self, room, cameras=None):
        cameras = cameras or room.cameras
        return {name: render_view(camera, MARKERS, MARKER_SIZE, seed=n)
                for n, (name, camera) in enumerate(cameras.items())}

    def test_sweeps_run_on_schedule_and_store_what_they_see(self, pinhole_room):
        clock = ManualClock(START)
        runtime, sources = self._runtime(pinhole_room, clock, self._rendered(pinhole_room))
        assert runtime.run(sweeps=6, sleep=clock.advance) == 6
        assert clock.now() == pytest.approx(START + 5 * 2.0)
        assert runtime.store.where_is("remote_tv").status == "visible"
        runtime.close()
        assert all(source.closed for source in sources.values())

    def test_a_knocked_camera_is_dropped_until_it_checks_out(self, pinhole_room):
        clock = ManualClock(START)
        cameras = dict(pinhole_room.cameras)
        cameras["cam_nw"] = _yawed(cameras["cam_nw"], 1.0)
        runtime, _ = self._runtime(pinhole_room, clock, self._rendered(pinhole_room, cameras))
        report = runtime.sweep()
        assert "cam_nw" in runtime.pipeline.untrusted
        assert report.cameras_skipped["cam_nw"].startswith("drifted")

    def test_a_frozen_stream_is_not_used(self, pinhole_room):
        clock = ManualClock(START)
        runtime, _ = self._runtime(pinhole_room, clock, self._rendered(pinhole_room),
                                   frozen={"cam_sw": START - 60.0})
        report = runtime.sweep()
        assert report.cameras_skipped.get("cam_sw") == "no fresh frame"

    def test_a_camera_dropping_out_and_returning_is_said_once_each(self, pinhole_room, caplog):
        clock = ManualClock(START)
        runtime, sources = self._runtime(pinhole_room, clock, self._rendered(pinhole_room))
        runtime.sweep()
        sources["cam_sw"].frozen_at = clock.now()
        with caplog.at_level("INFO", logger="perception"):
            runtime.run(sweeps=10, sleep=clock.advance)
            sources["cam_sw"].frozen_at = None
            runtime.run(sweeps=3, sleep=clock.advance)
        assert caplog.text.count("cam_sw: left out (no fresh frame)") == 1
        assert caplog.text.count("cam_sw: back in the sweep") == 1

    def test_a_failing_sweep_is_logged_and_the_loop_carries_on(self, pinhole_room, caplog):
        clock = ManualClock(START)
        runtime, _ = self._runtime(pinhole_room, clock, self._rendered(pinhole_room))
        calls = []

        def flaky(frames, timestamp):
            calls.append(timestamp)
            if len(calls) == 1:
                raise RuntimeError("detector hiccup")
            return original(frames, timestamp)

        original = runtime.pipeline.step
        runtime.pipeline.step = flaky
        assert runtime.run(sweeps=3, sleep=clock.advance) == 3
        assert len(calls) == 3 and "sweep failed" in caplog.text

    def test_an_all_skipped_sweep_resets_consecutive_failures(self, pinhole_room):
        clock = ManualClock(START)
        runtime, _ = self._runtime(pinhole_room, clock, dict.fromkeys(pinhole_room.cameras),
                                   max_consecutive_failures=3)
        try:
            offline = runtime.sweep()
            assert not offline.cameras_used
            assert set(offline.cameras_skipped) == set(pinhole_room.cameras)
            failure = OSError("database locked")
            runtime.sweep = Mock(side_effect=[failure, failure, offline, failure, failure])
            assert runtime.run(sweeps=5, sleep=clock.advance) == 5
            assert runtime.sweep.call_count == 5
        finally:
            runtime.close()

    def test_consecutive_failures_raise_with_the_last_cause(self, pinhole_room, caplog):
        clock = ManualClock(START)
        runtime, _ = self._runtime(pinhole_room, clock, {}, max_consecutive_failures=3)
        last = OSError("disk full")
        runtime.sweep = Mock(side_effect=[OSError("locked"), OSError("locked"), last])
        try:
            with pytest.raises(server.SweepFailure) as raised:
                runtime.run(sweeps=4, sleep=clock.advance)
            assert runtime.sweep.call_count == 3
            assert raised.value.__cause__ is last
            assert any(record.levelname == "ERROR" and "3" in record.getMessage()
                       and "disk full" in record.getMessage() for record in caplog.records)
        finally:
            runtime.close()

    def test_failure_limit_defaults_and_round_trips(self):
        assert RuntimeConfig.from_dict({}).max_consecutive_failures == 10
        settings = RuntimeConfig(max_consecutive_failures=1)
        assert RuntimeConfig.from_dict(settings.to_dict()).max_consecutive_failures == 1

    @pytest.mark.parametrize("value", [0, -1, 1.5, "10", True])
    def test_invalid_failure_limit_is_rejected_on_load(self, pinhole_room, value):
        data = _config(pinhole_room).to_dict()
        data["runtime"]["max_consecutive_failures"] = value
        with pytest.raises(ValueError, match="max_consecutive_failures"):
            RoomConfig.from_dict(data)

    def test_without_a_runtime_section_there_is_nothing_to_run(self, pinhole_room):
        config = _config(pinhole_room)
        config.runtime = None
        with pytest.raises(ValueError, match="runtime section"):
            build_runtime(config, detector=object(), store=ItemStore())


class TestCommandLine:
    def test_sweep_failure_exits_with_code_three_and_closes_runtime(self, tmp_path, pinhole_room, monkeypatch):
        path = tmp_path / "room.json"
        _config(pinhole_room, max_consecutive_failures=1).save(path)
        clock = ManualClock(START)
        sources = {name: _StillSource(None, clock) for name in pinhole_room.cameras}
        detector = MockDetector(cameras=pinhole_room.cameras, objects=[], perfect=True)
        runtime = build_runtime(RoomConfig.load(path), detector=detector,
                                sources=sources, store=ItemStore(clock=clock), clock=clock)
        runtime.sweep = Mock(side_effect=OSError("disk full"))
        runtime.store.close = Mock(wraps=runtime.store.close)
        monkeypatch.setattr(server, "build_runtime", lambda config, **kwargs: runtime)
        assert main(["--config", str(path), "--sweeps", "1"]) == 3
        assert all(source.closed for source in sources.values())
        runtime.store.close.assert_called_once_with()

    def test_a_missing_configuration_exits_with_a_clear_code(self, tmp_path):
        assert main(["--config", str(tmp_path / "absent.json"), "--sweeps", "1"]) == 2

    def test_a_configuration_that_cannot_run_exits_before_loading_anything(self, tmp_path, pinhole_room):
        config = _config(pinhole_room)
        config.runtime = None
        path = tmp_path / "room.json"
        config.save(path)
        assert main(["--config", str(path), "--sweeps", "1"]) == 1
