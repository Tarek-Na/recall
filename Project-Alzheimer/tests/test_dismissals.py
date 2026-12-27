"""Telling the system that the thing it keeps seeing is not an item.

An open-vocabulary detector's worst false alarms repeat, and a repeated false
alarm is confirmed like a real object -- measured in experiments/confusers.py,
a picture frame taken for a phone by one camera was announced within half a
minute. These tests pin down what a dismissal does at each layer, and what it
deliberately costs.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.clock import ManualClock
from perception.detection import Confuser, MockDetector, SceneObject
from perception.geometry.estimator import METHOD_MULTI_VIEW, PositionFix
from perception.runtime.pipeline import PerceptionPipeline
from perception.sightings import main
from perception.simulation import default_room
from perception.storage import STATUS_UNKNOWN, STATUS_VISIBLE, ItemStore
from perception.tracking import ObjectTracker, TrackState

START = 1_700_000_000.0


def fix(x, y, z=0.8, surface="sideboard"):
    return PositionFix(point_world=np.array([x, y, z]), confidence=0.9, method=METHOD_MULTI_VIEW,
                       camera_names=("cam_se",), surface_name=surface, surface_assumed=False)


@pytest.fixture
def clock():
    return ManualClock(START)


@pytest.fixture(scope="module")
def room():
    return default_room(with_distortion=False)


class TestStore:
    def test_a_dismissed_sighting_is_left_out_of_every_answer(self, clock):
        store = ItemStore(clock=clock)
        store.register_item("phone", "phone", "your phone")
        store.record_sighting("track_1", "phone", fix(0.25, 2.25))
        store.record_sighting("track_2", "phone", fix(2.0, 1.3, 0.75, "dining_table"))
        assert len(store.where_is("phone").unidentified_sightings) == 2

        dismissal = store.dismiss_sighting("track_1", note="picture frame")
        remaining = store.where_is("phone").unidentified_sightings
        assert [s.track_id for s in remaining] == ["track_2"]
        assert "not a phone within 0.3 m" in dismissal.describe() and "picture frame" in dismissal.describe()

        assert store.remove_dismissal(dismissal.id) is True
        assert store.remove_dismissal(dismissal.id) is False
        assert len(store.where_is("phone").unidentified_sightings) == 2

    def test_a_dismissal_is_for_one_kind_at_one_spot(self, clock):
        store = ItemStore(clock=clock)
        store.dismiss("phone", (0.25, 2.25, 0.8), radius_m=0.3)
        store.record_sighting("wallet_there", "wallet", fix(0.25, 2.25))
        store.record_sighting("phone_nearby", "phone", fix(0.25, 2.5))
        store.record_sighting("phone_further", "phone", fix(0.25, 2.7))
        assert [s.track_id for s in store.unidentified_sightings("wallet")] == ["wallet_there"]
        assert [s.track_id for s in store.unidentified_sightings("phone")] == ["phone_further"]

    def test_an_item_position_that_rested_on_the_dismissed_thing_is_disregarded(self, clock):
        store = ItemStore(clock=clock)
        store.register_item("phone", "phone", "your phone")
        store.record_fix("phone", fix(2.0, 1.3, 0.75, "dining_table"), identity_basis="unique_in_home")
        clock.advance(600.0)
        store.record_fix("phone", fix(0.25, 2.25), identity_basis="unique_in_home")
        assert store.where_is("phone").surface_name == "sideboard"

        store.dismiss("phone", (0.25, 2.25, 0.8))
        status = store.where_is("phone")
        assert status.surface_name == "dining_table"

    def test_appearance_outweighs_a_dismissal(self, clock):
        store = ItemStore(clock=clock)
        store.register_item("glasses", "glasses")
        store.record_fix("glasses", fix(0.25, 2.25), identity_basis="appearance")
        store.dismiss("glasses", (0.25, 2.25, 0.8))
        assert store.where_is("glasses").status == STATUS_VISIBLE

    def test_a_dismissal_seen_from_another_process_changes_its_version(self, tmp_path, clock):
        path = tmp_path / "items.sqlite"
        with ItemStore(path, clock=clock) as server, ItemStore(path, clock=clock, read_only=True) as reader:
            before = server.dismissals_version()
            dismissal = server.dismiss("phone", (1, 1, 0))
            assert reader.dismissals_version() != before
            middle = reader.dismissals_version()
            server.remove_dismissal(dismissal.id)
            assert reader.dismissals_version() != middle

    def test_nonsense_is_refused(self, clock):
        store = ItemStore(clock=clock)
        with pytest.raises(ValueError, match="radius_m"):
            store.dismiss("phone", (0, 0, 0), radius_m=0)
        with pytest.raises(KeyError, match="track_404"):
            store.dismiss_sighting("track_404")


class TestTracker:
    def _confused(self, room, *objects, unique=True):
        frame = Confuser("frame", "phone", room.point_on("sideboard", 0.5, 0.5), 0.15, ("cam_se", "cam_nw"), 1.0)
        detector = MockDetector(cameras=room.cameras, objects=list(objects), confusers=[frame], perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("phone", "phone", unique_in_home=unique)
        return detector, tracker

    def _run(self, detector, tracker, start, frames):
        for t in range(start, start + frames):
            tracker.update(detector.detect_all(float(t)), float(t))

    def test_the_only_phone_the_detector_sees_is_a_picture_frame(self, room, clock):
        detector, tracker = self._confused(room)
        self._run(detector, tracker, 0, 6)
        bound = tracker.track_for_item("phone")
        assert bound is not None

        store = ItemStore(clock=clock)
        tracker.set_dismissals([store.dismiss("phone", bound.position_world)])
        assert tracker.track_for_item("phone") is None
        assert bound.dismissed and bound.item_id is None and bound not in tracker.reportable_tracks
        self._run(detector, tracker, 6, 6)
        assert tracker.track_for_item("phone") is None
        assert len([t for t in tracker.tracks if t.label == "phone"]) == 1  # still followed, not respawned

    def test_a_dismissed_look_alike_no_longer_blocks_the_real_phone(self, room, clock):
        phone = SceneObject("phone", "phone", room.point_on("dining_table", 0.5, 0.5), size_m=0.15)
        detector, tracker = self._confused(room, phone)
        self._run(detector, tracker, 0, 6)
        assert tracker.track_for_item("phone") is None  # two phones confirmed at once: no guessing

        frame_track = min((t for t in tracker.reportable_tracks if t.label == "phone"),
                          key=lambda t: t.position_world[0])
        tracker.set_dismissals([ItemStore(clock=clock).dismiss("phone", frame_track.position_world)])
        self._run(detector, tracker, 6, 2)
        bound = tracker.track_for_item("phone")
        assert bound is not None and bound.state is TrackState.CONFIRMED
        assert np.linalg.norm(bound.position_world[:2] - phone.position_world[:2]) < 0.1


class TestPipeline:
    def test_a_dismissal_written_elsewhere_takes_effect_on_the_next_sweep(self, room, tmp_path, clock):
        path = tmp_path / "items.sqlite"
        frame = Confuser("frame", "phone", room.point_on("sideboard", 0.5, 0.5), 0.15, ("cam_se", "cam_nw"), 1.0)
        detector = MockDetector(cameras=room.cameras, confusers=[frame], perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("phone", "phone", unique_in_home=True)
        frames = {name: np.zeros((c.intrinsics.height, c.intrinsics.width, 3), np.uint8)
                  for name, c in room.cameras.items()}
        with ItemStore(path, clock=clock) as server, ItemStore(path, clock=clock) as carer:
            server.register_item("phone", "phone", "your phone")
            pipeline = PerceptionPipeline(detector, tracker, server, ["phone"])
            for _ in range(6):
                pipeline.step(frames, clock.now())
                clock.advance(2.0)
            assert server.where_is("phone").describe() == "I can see your phone now, on the sideboard."

            carer.dismiss("phone", server.where_is("phone").position_world, note="picture frame")
            pipeline.step(frames, clock.now())
            clock.advance(2.0)
            answer = server.where_is("phone")
            assert answer.status == STATUS_UNKNOWN
            assert "can see" not in answer.describe()


class TestCommandLine:
    def _database(self, tmp_path):
        # The command reads with the real clock, so the sightings must be recent in it.
        path = tmp_path / "items.sqlite"
        with ItemStore(path) as store:
            store.register_item("phone", "phone", "your phone")
            store.record_sighting("track_0007", "phone", fix(0.25, 2.25))
            store.record_sighting("track_0008", "glasses", fix(2.0, 1.3, 0.75, "dining_table"))
            store.record_sighting_gone("track_0008")
        return path

    def test_list_dismiss_and_restore(self, tmp_path, capsys):
        path = self._database(tmp_path)
        assert main(["--database", str(path)]) == 0
        listed = capsys.readouterr().out
        assert "track_0007" in listed and "track_0008" in listed

        assert main(["--database", str(path), "dismiss", "track_0007", "--note", "picture frame"]) == 0
        assert "not a phone within 0.3 m" in capsys.readouterr().out
        assert main(["--database", str(path), "list"]) == 0
        assert "track_0007" not in capsys.readouterr().out

        assert main(["--database", str(path), "dismissals"]) == 0
        assert "#1: not a phone" in capsys.readouterr().out
        assert main(["--database", str(path), "restore", "1"]) == 0
        assert main(["--database", str(path), "restore", "1"]) == 2

    def test_bad_requests_are_refused_plainly(self, tmp_path, capsys):
        path = self._database(tmp_path)
        assert main(["--database", str(path), "dismiss", "track_404"]) == 2
        assert "track_404" in capsys.readouterr().err
        assert main(["--database", str(path), "dismiss"]) == 2
        assert main(["--database", str(tmp_path / "none.sqlite")]) == 2
