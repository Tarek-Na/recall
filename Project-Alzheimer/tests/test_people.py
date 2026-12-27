"""People blocking the view: the simulated person, the mock detector, and the tracker.

A person standing in front of a table is a camera that looked and could not
see. Before this was modelled, the tracker counted it as a camera that looked
and did not find, and an object sitting still behind someone for fifteen
seconds was reported gone.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.detection import DetectorProfile, MockDetector, SceneObject
from perception.simulation import SimulatedPerson, default_room
from perception.tracking import ObjectTracker, TrackState


@pytest.fixture(scope="module")
def room():
    return default_room(with_distortion=True)


def _glasses(room):
    return SceneObject("glasses", "glasses", room.point_on("dining_table", 0.5, 0.5), size_m=0.14)


def _between(room, camera_name, point, distance_m=0.8):
    """A person standing on the line from a camera to a point, ``distance_m`` short of the point."""
    camera = room.cameras[camera_name].position_world
    towards = (camera[:2] - point[:2]) / np.linalg.norm(camera[:2] - point[:2])
    return SimulatedPerson(point[:2] + distance_m * towards)


# -- the simulated person -----------------------------------------------------


class TestSimulatedPerson:
    def test_blocks_the_camera_it_stands_in_front_of_and_not_the_others(self, room):
        point = _glasses(room).centre_world
        person = _between(room, "cam_sw", point)
        assert person.blocks(room.cameras["cam_sw"], point)
        assert not person.blocks(room.cameras["cam_ne"], point)

    def test_a_person_elsewhere_blocks_nothing(self, room):
        point = _glasses(room).centre_world
        person = SimulatedPerson((4.5, 3.5))
        assert not any(person.blocks(camera, point) for camera in room.cameras.values())

    def test_leaning_over_the_object_blocks_every_camera(self, room):
        point = _glasses(room).centre_world
        person = SimulatedPerson(point[:2])
        assert all(person.blocks(camera, point) for camera in room.cameras.values())

    def test_too_short_to_block_a_steep_view(self, room):
        point = _glasses(room).centre_world
        crouching = SimulatedPerson(_between(room, "cam_sw", point, 0.8).position_xy, height_m=0.3)
        assert not crouching.blocks(room.cameras["cam_sw"], point)

    def test_box_contains_every_point_it_hides(self, room):
        point = _glasses(room).centre_world
        person = _between(room, "cam_sw", point)
        camera = room.cameras["cam_sw"]
        x1, y1, x2, y2 = person.bbox_px(camera)
        pixel, _ = camera.project_one(point)
        assert x1 <= pixel[0] <= x2 and y1 <= pixel[1] <= y2

    def test_no_box_when_out_of_view(self, room):
        # Directly below a camera, outside its field of view.
        camera = room.cameras["cam_sw"]
        below = SimulatedPerson(camera.position_world[:2], radius_m=0.05, height_m=0.5)
        assert below.bbox_px(camera) is None


# -- the mock detector --------------------------------------------------------


class TestMockDetectorWithPeople:
    def test_an_object_behind_a_person_is_not_found_by_that_camera(self, room):
        glasses = _glasses(room)
        person = _between(room, "cam_sw", glasses.centre_world)
        detector = MockDetector(cameras=room.cameras, objects=[glasses], people=[person], perfect=True)
        found = detector.detect_all(0.0)
        assert not [d for d in found["cam_sw"] if d.label == "glasses"]
        assert [d for d in found["cam_ne"] if d.label == "glasses"]

    def test_people_are_reported_as_anonymous_boxes(self, room):
        person = SimulatedPerson((2.5, 2.0))
        detector = MockDetector(cameras=room.cameras, objects=[], people=[person], perfect=True)
        boxes = [d for found in detector.detect_all(0.0).values() for d in found]
        assert boxes and all(d.label == "person" and d.embedding is None for d in boxes)

    def test_person_recall_is_applied(self, room):
        person = SimulatedPerson((2.5, 2.0))
        detector = MockDetector(cameras=room.cameras, objects=[], people=[person],
                                profile=DetectorProfile(person_recall=0.0, false_positive_rate=0.0))
        assert not any(detector.detect_all(0.0).values())

    def test_no_people_means_no_extra_random_draws(self, room):
        """Every existing measurement uses the same random sequence it always did."""
        glasses = _glasses(room)
        runs = []
        for people in ([], []):
            detector = MockDetector(cameras=room.cameras, objects=[glasses], people=people,
                                    profile=DetectorProfile.measured_per_item(), rng=np.random.default_rng(3))
            runs.append([len(detector.detect(None, name, 0.0)) for name in room.cameras for _ in range(20)])
        assert runs[0] == runs[1]


# -- the tracker --------------------------------------------------------------


def _confirmed_glasses(room, detector, frames=20):
    tracker = ObjectTracker(estimator=room.estimator())
    for t in range(frames):
        tracker.update(detector.detect_all(float(t)), float(t))
    (track,) = [t for t in tracker.tracks if t.label == "glasses"]
    assert track.state is TrackState.CONFIRMED
    return tracker, track


class TestTrackerWithPeople:
    def test_an_object_hidden_by_a_person_is_not_reported_gone(self, room):
        glasses = _glasses(room)
        detector = MockDetector(cameras=room.cameras, objects=[glasses], perfect=True)
        tracker, track = _confirmed_glasses(room, detector)
        hidden_from = float(19)

        detector.people = [SimulatedPerson(glasses.position_world[:2])]  # leaning over the table
        for t in range(20, 200):
            tracker.update(detector.detect_all(float(t)), float(t))

        assert track.state is TrackState.CONFIRMED
        # Nor is it vouched for: nobody could see it, so it is "last seen" then.
        assert track.last_watched == hidden_from

    def test_a_person_the_detector_misses_now_and_then_still_hides_the_object(self, room):
        """Measured: with each camera missing the person one frame in twenty, a seated person's
        glasses were called gone within about a minute, because any camera without a box that
        frame counted as having looked."""
        glasses = _glasses(room)
        detector = MockDetector(cameras=room.cameras, objects=[glasses], perfect=True)
        tracker, track = _confirmed_glasses(room, detector)

        detector.perfect = False
        detector.profile = DetectorProfile(max_recall=1.0, size_at_half_recall_px=0.0, min_detectable_px=0.0,
                                           false_positive_rate=0.0, person_recall=0.8)
        detector.rng = np.random.default_rng(7)
        detector.people = [SimulatedPerson(glasses.position_world[:2])]
        for t in range(20, 620):
            tracker.update(detector.detect_all(float(t)), float(t))
        assert track.state is TrackState.CONFIRMED

    def test_people_never_become_tracks(self, room):
        detector = MockDetector(cameras=room.cameras, objects=[_glasses(room)],
                                people=[SimulatedPerson((3.5, 2.5))], perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        for t in range(60):
            tracker.update(detector.detect_all(float(t)), float(t))
        assert not [t for t in tracker.tracks if t.label == "person"]

    def test_one_blocked_camera_does_not_stop_the_others_noticing_a_removal(self, room):
        glasses = _glasses(room)
        detector = MockDetector(cameras=room.cameras, objects=[glasses], perfect=True)
        tracker, track = _confirmed_glasses(room, detector)
        person = _between(room, "cam_sw", glasses.centre_world)
        assert [n for n, c in room.cameras.items() if person.blocks(c, glasses.centre_world)] == ["cam_sw"]

        detector.people = [person]
        detector.remove("glasses")
        for t in range(20, 80):
            tracker.update(detector.detect_all(float(t)), float(t))
        assert track.state is TrackState.LOST

    def test_taken_while_someone_stood_there_is_reported_once_they_leave(self, room):
        glasses = _glasses(room)
        detector = MockDetector(cameras=room.cameras, objects=[glasses], perfect=True)
        tracker, track = _confirmed_glasses(room, detector)

        detector.people = [SimulatedPerson(glasses.position_world[:2])]
        detector.remove("glasses")
        for t in range(20, 120):
            tracker.update(detector.detect_all(float(t)), float(t))
        assert track.state is TrackState.CONFIRMED  # nobody could see the table

        detector.people = []
        lost_at = None
        for t in range(120, 200):
            tracker.update(detector.detect_all(float(t)), float(t))
            if lost_at is None and track.state is TrackState.LOST:
                lost_at = t
        # The price of the discount, and no more: the usual wait, plus the person box's hold.
        config = tracker.config
        assert lost_at is not None and lost_at - 120 <= config.lost_after_s + config.occluder_hold_s + 5
