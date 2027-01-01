"""Tracking -- spec §7.

The four requirements, each with the failure it exists to prevent:

- identity across frames and through occlusions -- or the person is told their
  glasses vanished and reappeared every time someone walks past,
- no track from a single spurious detection -- or the system reports objects
  that do not exist,
- not gone on the first missed frame -- which at this project's measured recall
  means waiting *much* longer than a general-purpose tracker would,
- smoothed positions -- or a stationary object writes a `moved` row every few
  frames as noise carries it back and forth across the threshold.

Plus the requirement the spec calls out as hard: a track whose appearance
signal is weak must stay **unidentified** rather than be bound to the wrong
item.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.detection import (
    Detection,
    DetectorProfile,
    MockDetector,
    SceneObject,
    random_embedding,
)
from perception.storage import ItemStore
from perception.tracking import (
    ObjectTracker,
    Track,
    TrackerConfig,
    TrackState,
    cluster_across_cameras,
    frames_for_confident_absence,
    seconds_for_confident_absence,
)


def scene_object(room, item_id, label, surface, size_m, embedding=None, u=0.5, v=0.5):
    return SceneObject(
        item_id=item_id,
        label=label,
        position_world=room.point_on(surface, u, v),
        size_m=size_m,
        embedding=embedding,
    )


def run_frames(tracker, detector, n, *, start=0.0, step=1.0):
    """Drive the tracker for n frames and return the timestamp of the last one."""
    timestamp = start
    for index in range(n):
        timestamp = start + index * step
        tracker.update(detector.detect_all(timestamp), timestamp)
    return timestamp


class TestAbsenceArithmetic:
    """How long to wait before believing an object is gone.

    Spec §7 forbids declaring absence on the first missed frame but does not
    say how many frames to wait, because the answer is not a constant -- it
    falls out of the detector's recall, and this project's recall is low.
    """

    def test_more_misses_are_needed_when_recall_is_lower(self):
        needed = [frames_for_confident_absence(r) for r in (0.95, 0.6, 0.33, 0.06)]
        assert needed == sorted(needed)

    def test_the_measured_recall_numbers_differ_by_almost_an_order_of_magnitude(self):
        # Glasses at a 640 px detector input have recall 0.33; the same glasses
        # at native resolution, 0.95. A tracker tuned for one is wrong for the
        # other, which is the point.
        at_native = frames_for_confident_absence(0.95)
        at_640 = frames_for_confident_absence(0.33)
        assert at_640 > 7 * at_native

    def test_a_perfect_detector_needs_only_one_miss(self):
        assert frames_for_confident_absence(1.0) == 1.0

    def test_a_detector_that_never_finds_it_can_never_prove_absence(self):
        # Honest rather than convenient: if recall is zero, no number of missed
        # frames is evidence of anything at all.
        assert frames_for_confident_absence(0.0) == float("inf")

    def test_higher_confidence_demands_more_misses(self):
        assert frames_for_confident_absence(0.5, 0.999) > frames_for_confident_absence(0.5, 0.9)

    def test_confidence_outside_the_open_unit_interval_is_refused(self):
        with pytest.raises(ValueError, match="confidence"):
            frames_for_confident_absence(0.5, 1.0)

    def test_seconds_scale_with_the_frame_interval(self):
        # Dropping the frame rate to save power must not silently change how
        # long an object has to be absent before the person is told.
        assert seconds_for_confident_absence(0.33, 2.0) == pytest.approx(
            2.0 * seconds_for_confident_absence(0.33, 1.0)
        )


class TestLifecycle:
    def _false_positive_run(self, room, seed, rate, frames=40):
        """Track one real object through a storm of false positives."""
        rng = np.random.default_rng(seed)
        real = scene_object(room, "glasses_1", "glasses", "dining_table", 0.14,
                            random_embedding(rng))
        detector = MockDetector(
            cameras=room.cameras,
            objects=[real],
            profile=DetectorProfile(
                false_positive_rate=rate, max_recall=1.0, min_detectable_px=1.0
            ),
            rng=rng,
        )
        tracker = ObjectTracker(estimator=room.estimator())
        spurious_boxes = 0
        for frame in range(frames):
            found = detector.detect_all(float(frame))
            spurious_boxes += sum(
                1 for boxes in found.values() for d in boxes
                if d.metadata["truth_item_id"] is None
            )
            tracker.update(found, float(frame))

        confirmed = [t for t in tracker.tracks if t.state is TrackState.CONFIRMED]
        genuine = [
            t for t in confirmed
            if np.linalg.norm(t.position_world - real.centre_world) < 0.20
        ]
        return spurious_boxes, genuine, len(confirmed) - len(genuine)

    def test_spurious_detections_never_become_objects(self, room):
        # Spec §7: "avoid promoting a single spurious detection into a tracked
        # object", at the detector profile's realistic false-positive rate.
        #
        # The mock places false positives relative to the real scene, so this
        # needs a real object present -- an empty room produces no false
        # positives at all and the test would assert nothing.
        for seed in range(6):
            _, genuine, spurious = self._false_positive_run(room, seed, rate=0.02)
            assert len(genuine) == 1, f"seed {seed} lost the real object"
            assert spurious == 0, f"seed {seed} invented {spurious} object(s)"

    def test_a_flood_of_false_positives_does_not_swamp_the_real_object(self, room):
        # 150x the realistic rate: about twelve spurious boxes per frame, five
        # hundred over the run. The real object must still be tracked, and
        # invented objects must stay rare.
        #
        # Rare, not impossible, and the test says so honestly. Under this much
        # rubbish a few spurious boxes will occasionally fall inside a gate on
        # consecutive frames and agree with each other well enough to confirm.
        # Requiring exactly zero here would be tuning the threshold to a seed
        # rather than measuring the behaviour.
        totals = []
        for seed in range(6):
            boxes, genuine, spurious = self._false_positive_run(room, seed, rate=3.0)
            assert boxes > 100, "the storm did not materialise"
            assert len(genuine) == 1, f"seed {seed} lost the real object"
            totals.append(spurious)
        assert sum(totals) <= 2, f"too many invented objects: {totals}"

    def test_a_real_object_is_confirmed_and_stays_one_track(self, room):
        objects = [scene_object(room, "glasses_1", "glasses", "dining_table", 0.14)]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        run_frames(tracker, detector, 6)

        confirmed = [t for t in tracker.tracks if t.state is TrackState.CONFIRMED]
        assert len(confirmed) == 1
        assert confirmed[0].hits == 6

    def test_confirmation_needs_the_configured_number_of_hits(self, room):
        objects = [scene_object(room, "glasses_1", "glasses", "dining_table", 0.14)]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(
            estimator=room.estimator(), config=TrackerConfig(min_hits_to_confirm=4)
        )

        run_frames(tracker, detector, 3)
        assert all(t.state is TrackState.TENTATIVE for t in tracker.tracks)
        run_frames(tracker, detector, 1, start=3.0)
        assert any(t.state is TrackState.CONFIRMED for t in tracker.tracks)

    def test_a_brief_occlusion_does_not_lose_the_track(self, room):
        # Spec §7: identity must survive brief occlusions. The object is hidden
        # for three frames, well inside lost_after_s.
        objects = [scene_object(room, "glasses_1", "glasses", "dining_table", 0.14)]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        run_frames(tracker, detector, 5)
        original = tracker.reportable_tracks[0]

        detector.remove("glasses_1")
        for frame in range(5, 8):
            tracker.update(detector.detect_all(float(frame)), float(frame))

        detector.set_objects(objects)
        tracker.update(detector.detect_all(8.0), 8.0)

        assert [t.track_id for t in tracker.reportable_tracks] == [original.track_id]
        assert tracker.reportable_tracks[0].state is TrackState.CONFIRMED

    def test_a_long_absence_marks_the_track_lost_but_keeps_it(self, room):
        objects = [scene_object(room, "glasses_1", "glasses", "dining_table", 0.14)]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(
            estimator=room.estimator(), config=TrackerConfig(lost_after_s=5.0)
        )
        run_frames(tracker, detector, 4)
        detector.remove("glasses_1")

        # One miss is one chance to see it, however long ago the last was: absence
        # takes a run of misses, as many as this track's own detection rate calls for.
        tracker.update({}, 20.0)
        assert tracker.reportable_tracks[0].state is TrackState.CONFIRMED
        for t in range(21, 25):
            tracker.update({}, float(t))
        lost = tracker.reportable_tracks
        assert len(lost) == 1
        assert lost[0].state is TrackState.LOST
        # The position survives, which is what lets the system answer "it was
        # on the dining table" rather than "I have no idea".
        assert lost[0].position_world is not None

    def test_an_object_that_returns_rejoins_its_old_track_with_its_identity(self, room):
        rng = np.random.default_rng(3)
        embedding = random_embedding(rng)
        objects = [
            scene_object(room, "glasses_1", "glasses", "dining_table", 0.14, embedding)
        ]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(
            estimator=room.estimator(), config=TrackerConfig(lost_after_s=5.0)
        )
        tracker.register_item("glasses_reading", "glasses", embedding)
        run_frames(tracker, detector, 5)
        original = tracker.reportable_tracks[0].track_id

        detector.remove("glasses_1")
        for t in range(30, 35):
            tracker.update({}, float(t))
        assert tracker.reportable_tracks[0].state is TrackState.LOST

        detector.set_objects(objects)
        tracker.update(detector.detect_all(40.0), 40.0)
        rejoined = tracker.reportable_tracks
        assert len(rejoined) == 1
        assert rejoined[0].track_id == original
        assert rejoined[0].state is TrackState.CONFIRMED
        assert rejoined[0].item_id == "glasses_reading"

    def test_a_track_is_eventually_forgotten(self, room):
        objects = [scene_object(room, "glasses_1", "glasses", "dining_table", 0.14)]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(
            estimator=room.estimator(),
            config=TrackerConfig(lost_after_s=5.0, forget_after_s=60.0),
        )
        run_frames(tracker, detector, 4)
        detector.remove("glasses_1")

        for t in range(20, 25):
            tracker.update({}, float(t))
        assert tracker.tracks
        for t in range(200, 205):
            tracker.update({}, float(t))
        assert tracker.tracks == []


def _turned_away(camera):
    """The same camera, facing the wall behind it."""
    from perception.geometry.camera import Camera
    from perception.geometry.frames import Pose

    turn = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    rotation = camera.pose.R_cam_from_world @ turn.T
    return Camera(camera.name, camera.intrinsics, Pose(rotation, -rotation @ camera.position_world))


class TestCamerasThatDidNotLook:
    """A frame nobody examined is not evidence that anything has gone."""

    def _tracker_with_glasses(self, room, cameras=None, **config):
        cameras = cameras or room.cameras
        objects = [scene_object(room, "glasses_1", "glasses", "dining_table", 0.14)]
        detector = MockDetector(cameras=cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(estimator=room.estimator(cameras=cameras),
                                config=TrackerConfig(lost_after_s=5.0, forget_after_s=60.0, **config))
        last = run_frames(tracker, detector, 5)
        assert tracker.reportable_tracks[0].state is TrackState.CONFIRMED
        detector.remove("glasses_1")
        return tracker, last

    def test_an_object_is_not_lost_while_no_camera_is_looking(self, room):
        tracker, last = self._tracker_with_glasses(room)
        for frame in range(5, 600):
            tracker.update({}, float(frame), looked=[])

        (track,) = tracker.reportable_tracks
        assert track.state is TrackState.CONFIRMED
        assert track.absent_s == 0.0
        assert track.last_watched == last and track.last_seen == last

    def test_absence_counts_only_once_cameras_are_looking_again(self, room):
        tracker, _ = self._tracker_with_glasses(room)
        for frame in range(5, 300):
            tracker.update({}, float(frame), looked=[])
        # Back on line after five minutes, and the glasses are no longer there.
        # The first miss must not be credited with the whole outage.
        for frame in range(300, 305):
            tracker.update({}, float(frame))
            assert tracker.reportable_tracks[0].state is TrackState.CONFIRMED
        tracker.update({}, 305.0)
        assert tracker.reportable_tracks[0].state is TrackState.LOST
        assert tracker.reportable_tracks[0].absent_s == pytest.approx(6.0)

    def test_a_camera_facing_elsewhere_is_no_witness(self, room):
        cameras = dict(room.cameras)
        cameras["cam_nw"] = _turned_away(cameras["cam_nw"])
        tracker, _ = self._tracker_with_glasses(room, cameras)
        for frame in range(5, 100):
            tracker.update({}, float(frame), looked=["cam_nw"])
        assert tracker.reportable_tracks[0].state is TrackState.CONFIRMED

        for frame in range(100, 107):
            tracker.update({}, float(frame), looked=["cam_sw"])
        assert tracker.reportable_tracks[0].state is TrackState.LOST

    def test_a_lost_track_is_not_forgotten_during_an_outage(self, room):
        tracker, _ = self._tracker_with_glasses(room)
        for t in range(20, 25):
            tracker.update({}, float(t))
        assert tracker.reportable_tracks[0].state is TrackState.LOST
        tracker.update({}, 5000.0, looked=[])
        assert tracker.tracks
        for t in range(5100, 5105):
            tracker.update({}, float(t))
        assert tracker.tracks == []

    def test_an_unconfirmed_track_gets_no_benefit_of_the_doubt(self, room):
        objects = [scene_object(room, "glasses_1", "glasses", "dining_table", 0.14)]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.update(detector.detect_all(0.0), 0.0)
        assert tracker.tracks[0].state is TrackState.TENTATIVE
        for frame in range(1, 5):
            tracker.update({}, float(frame), looked=[])
        assert tracker.tracks == []

    def test_looked_must_be_consistent_with_the_detections(self, room):
        detector = MockDetector(cameras=room.cameras, objects=[
            scene_object(room, "glasses_1", "glasses", "dining_table", 0.14)], perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        with pytest.raises(ValueError, match="unknown cameras"):
            tracker.update({}, 0.0, looked=["cam_attic"])
        with pytest.raises(ValueError, match="did not look"):
            tracker.update(detector.detect_all(0.0), 0.0, looked=["cam_sw"])


class TestSmoothing:
    """Spec §7: smooth rather than exposing raw per-frame jitter downstream."""

    def test_smoothing_beats_any_single_frame(self, room):
        objects = [scene_object(room, "glasses_1", "glasses", "dining_table", 0.14)]
        truth = objects[0].centre_world
        detector = MockDetector(
            cameras=room.cameras,
            objects=objects,
            profile=DetectorProfile(max_recall=1.0, min_detectable_px=1.0),
            rng=np.random.default_rng(5),
        )
        tracker = ObjectTracker(estimator=room.estimator())

        raw_errors = []
        for frame in range(20):
            tracker.update(detector.detect_all(float(frame)), float(frame))
            track = next((t for t in tracker.tracks if t.label == "glasses"), None)
            if track is not None and track.latest_fix is not None:
                raw_errors.append(
                    float(np.linalg.norm(track.latest_fix.point_world - truth))
                )

        track = next(t for t in tracker.reportable_tracks if t.label == "glasses")
        smoothed_error = float(np.linalg.norm(track.position_world - truth))
        assert smoothed_error < np.median(raw_errors)

    def test_a_stationary_object_does_not_drift(self, room):
        objects = [scene_object(room, "glasses_1", "glasses", "dining_table", 0.14)]
        truth = objects[0].centre_world
        detector = MockDetector(
            cameras=room.cameras,
            objects=objects,
            profile=DetectorProfile(max_recall=1.0, min_detectable_px=1.0),
            rng=np.random.default_rng(6),
        )
        tracker = ObjectTracker(estimator=room.estimator())
        run_frames(tracker, detector, 30)
        track = next(t for t in tracker.reportable_tracks if t.label == "glasses")
        assert np.linalg.norm(track.position_world - truth) < 0.05

    def test_a_single_outlier_fix_does_not_move_the_track(self):
        # A single-view fix that resolves against the wrong surface lands a
        # median of 0.58 m away. A stationary object must not be dragged there.
        track = _track_at([1.0, 1.0, 0.75], n=6)
        settled = track.position_world.copy()
        track.update(_fix([1.0, 1.6, 0.0]), 7.0)
        assert np.linalg.norm(track.position_world - settled) < 0.01

    def test_two_consecutive_disagreeing_fixes_are_a_move(self):
        track = _track_at([1.0, 1.0, 0.75], n=6)
        track.update(_fix([3.0, 2.0, 0.92]), 7.0)
        moved = track.update(_fix([3.0, 2.0, 0.92]), 8.0)
        assert moved
        assert np.allclose(track.position_world, [3.0, 2.0, 0.92], atol=1e-6)

    def test_a_move_is_not_averaged_with_the_old_position(self):
        # Averaging across a genuine move reports the object at a place it has
        # never been -- halfway between the table and the counter.
        track = _track_at([1.0, 1.0, 0.75], n=8)
        for frame in (9.0, 10.0):
            track.update(_fix([4.0, 1.0, 0.92]), frame)
        assert np.linalg.norm(track.position_world - np.array([4.0, 1.0, 0.92])) < 0.01

    def test_a_triangulated_fix_outweighs_several_surface_assumed_ones(self):
        # The two kinds of fix differ in accuracy by a factor of about fifty --
        # 1 cm against a 0.58 m median -- so averaging them as near-equals lets
        # the worse kind carry the answer whenever it is more numerous. At the
        # detector's measured recall it frequently is, because fewer cameras
        # see the object in any given frame.
        # Kept within the move threshold, so this is about averaging rather
        # than about the separate move-detection path.
        track = Track(track_id="t", label="glasses", created_at=0.0)
        track.update(_fix([1.0, 1.0, 0.75]), 0.0)
        for index in range(3):
            track.update(
                _fix([1.10, 1.0, 0.75], method="single_view", surface_assumed=True),
                float(index + 1),
            )
        # An unweighted mean would sit at 1.075; inverse-variance keeps it at 1.0.
        assert np.linalg.norm(track.position_world - np.array([1.0, 1.0, 0.75])) < 0.01

    def test_surface_assumed_fixes_are_used_when_they_are_all_there_is(self):
        # Down-weighting must not become ignoring: with no triangulation
        # available, single-view fixes are the only evidence and must be
        # averaged normally.
        track = Track(track_id="t", label="glasses", created_at=0.0)
        for index in range(4):
            track.update(
                _fix([2.0, 2.0, 0.75], method="single_view", surface_assumed=True),
                float(index),
            )
        assert np.allclose(track.position_world, [2.0, 2.0, 0.75], atol=1e-6)

    def test_a_triangulated_position_is_not_surrendered_to_two_vague_fixes(self):
        # A surface-assumed fix has a median error of 0.58 m -- four times the
        # movement threshold. Two of them resolving to the same wrong surface
        # agree with each other perfectly, because the geometry that misled the
        # first misleads the second, so their consistency is not evidence.
        track = Track(track_id="t", label="glasses", created_at=0.0)
        for index in range(4):
            track.update(_fix([1.0, 1.0, 0.75]), float(index))
        settled = track.position_world.copy()

        for index in range(2):
            track.update(
                _fix([1.0, 1.6, 0.0], method="single_view", surface_assumed=True),
                float(index + 4),
            )
        assert np.allclose(track.position_world, settled), "moved on weak evidence"

        # Enough of them and it does give way -- the object may really be there.
        for index in range(2):
            track.update(
                _fix([1.0, 1.6, 0.0], method="single_view", surface_assumed=True),
                float(index + 6),
            )
        assert np.linalg.norm(track.position_world - np.array([1.0, 1.6, 0.0])) < 0.01

    def test_two_triangulated_fixes_still_confirm_a_move_immediately(self):
        # The extra caution applies only to weak evidence; precise fixes move
        # the track at the normal threshold.
        track = Track(track_id="t", label="glasses", created_at=0.0)
        for index in range(4):
            track.update(_fix([1.0, 1.0, 0.75]), float(index))
        for index in range(2):
            track.update(_fix([3.0, 2.0, 0.92]), float(index + 4))
        assert np.allclose(track.position_world, [3.0, 2.0, 0.92], atol=1e-6)

    def test_confidence_rises_with_agreeing_observations(self):
        few = _track_at([1.0, 1.0, 0.75], n=2)
        many = _track_at([1.0, 1.0, 0.75], n=8)
        assert many.confidence > few.confidence

    def test_confidence_never_reaches_certainty(self):
        # Repetition averages away noise but not a bumped camera or a wrong
        # surface, so no number of agreeing frames justifies certainty.
        assert _track_at([1.0, 1.0, 0.75], n=200).confidence < 1.0

    def test_the_smoothed_fix_keeps_the_latest_method_and_cameras(self):
        track = _track_at([1.0, 1.0, 0.75], n=4)
        fix = track.current_fix()
        assert fix.method == "multi_view"
        assert fix.quality["smoothed_over"] == 4
        assert np.allclose(fix.point_world, track.position_world)


class TestCrossCameraAssociation:
    def test_one_object_in_four_cameras_is_one_track_not_four(self, room):
        # Spec §7: "Fuse observations of the same physical object seen
        # simultaneously by several cameras into one track, not several."
        objects = [scene_object(room, "glasses_1", "glasses", "dining_table", 0.14)]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        assert len(detector.detect_all(0.0)) == 4

        tracker = ObjectTracker(estimator=room.estimator())
        run_frames(tracker, detector, 5)
        assert len(tracker.reportable_tracks) == 1

    def test_two_nearby_objects_stay_two_tracks(self, room):
        # The failure this must not make: fusing two different objects gives a
        # confident position midway between them, where nothing is.
        rng = np.random.default_rng(8)
        a = scene_object(room, "mug_a", "mug", "dining_table", 0.10,
                         random_embedding(rng), u=0.35, v=0.5)
        b = scene_object(room, "mug_b", "mug", "dining_table", 0.10,
                         random_embedding(rng), u=0.65, v=0.5)
        detector = MockDetector(cameras=room.cameras, objects=[a, b], perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        run_frames(tracker, detector, 6)

        tracks = [t for t in tracker.reportable_tracks if t.label == "mug"]
        assert len(tracks) == 2
        positions = sorted(t.position_world[0] for t in tracks)
        truths = sorted((a.centre_world[0], b.centre_world[0]))
        assert np.allclose(positions, truths, atol=0.05)

    def test_a_cluster_never_contains_two_detections_from_one_camera(self, room):
        # One camera cannot see one object twice, so a cluster with two boxes
        # from the same camera would be two objects merged.
        rng = np.random.default_rng(9)
        objects = [
            scene_object(room, "mug_a", "mug", "dining_table", 0.10,
                         random_embedding(rng), u=0.3, v=0.5),
            scene_object(room, "mug_b", "mug", "dining_table", 0.10,
                         random_embedding(rng), u=0.7, v=0.5),
        ]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        clusters = cluster_across_cameras(detector.detect_all(0.0), room.cameras)
        for cluster in clusters:
            names = [observation.camera_name for observation in cluster]
            assert len(names) == len(set(names))

    def test_clustering_separates_objects_it_should_not_merge(self, room):
        rng = np.random.default_rng(10)
        objects = [
            scene_object(room, "mug_a", "mug", "dining_table", 0.10,
                         random_embedding(rng), u=0.2, v=0.5),
            scene_object(room, "mug_b", "mug", "dining_table", 0.10,
                         random_embedding(rng), u=0.8, v=0.5),
        ]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        clusters = cluster_across_cameras(detector.detect_all(0.0), room.cameras)
        assert len(clusters) == 2


class TestInstanceIdentity:
    """Spec §7's hard requirement: *their* glasses, not any glasses."""

    def test_a_distinctive_object_is_bound_to_its_item(self, room):
        rng = np.random.default_rng(12)
        embedding = random_embedding(rng)
        objects = [
            scene_object(room, "glasses_1", "glasses", "dining_table", 0.14, embedding)
        ]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("glasses_reading", "glasses", embedding)
        run_frames(tracker, detector, 5)
        assert tracker.reportable_tracks[0].item_id == "glasses_reading"

    def test_two_indistinguishable_objects_are_left_unidentified(self, room):
        # The case the spec singles out. Two near-identical pairs of glasses
        # produce two high similarities; binding to the higher one is a coin
        # flip presented as a fact, so neither may be bound.
        rng = np.random.default_rng(13)
        shared = random_embedding(rng)
        nearly = shared + 0.02 * rng.normal(size=shared.shape)
        objects = [
            scene_object(room, "g_a", "glasses", "dining_table", 0.14, shared, u=0.3),
            scene_object(room, "g_b", "glasses", "dining_table", 0.14, nearly, u=0.7),
        ]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("glasses_his", "glasses", shared)
        tracker.register_item("glasses_hers", "glasses", nearly)
        run_frames(tracker, detector, 5)

        tracks = [t for t in tracker.reportable_tracks if t.label == "glasses"]
        assert len(tracks) == 2
        assert all(t.item_id is None for t in tracks)
        # ...and the reason is recorded rather than silently dropped.
        assert all(t.identity_margin is not None for t in tracks)

    def test_a_track_without_appearance_is_never_bound(self, room):
        # No embedding means no evidence, and spec §7 says no evidence must
        # leave the track unidentified rather than fall back to the class label.
        objects = [scene_object(room, "glasses_1", "glasses", "dining_table", 0.14)]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("glasses_reading", "glasses", random_embedding(np.random.default_rng(1)))
        run_frames(tracker, detector, 5)
        assert tracker.reportable_tracks[0].item_id is None

    def test_an_unregistered_object_is_tracked_but_unidentified(self, room):
        rng = np.random.default_rng(14)
        objects = [
            scene_object(room, "mug_1", "mug", "dining_table", 0.10, random_embedding(rng))
        ]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        run_frames(tracker, detector, 5)
        track = tracker.reportable_tracks[0]
        assert track.state is TrackState.CONFIRMED
        assert track.item_id is None

    def test_identity_waits_for_enough_appearance_evidence(self, room):
        # The failure a margin test structurally cannot catch: a few noisy
        # crops can agree closely with each other and still average out nearer
        # the wrong item, putting the error in the mean rather than the spread.
        # Only more observations find that, so binding waits for them.
        rng = np.random.default_rng(17)
        embedding = random_embedding(rng)
        objects = [
            scene_object(room, "glasses_1", "glasses", "dining_table", 0.14, embedding)
        ]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(
            estimator=room.estimator(),
            config=TrackerConfig(min_hits_to_confirm=2, min_identity_observations=6),
        )
        tracker.register_item("glasses_reading", "glasses", embedding)

        run_frames(tracker, detector, 3)
        track = tracker.reportable_tracks[0]
        assert track.state is TrackState.CONFIRMED
        assert track.item_id is None, "bound before it had grounds to"

        run_frames(tracker, detector, 4, start=10.0)
        assert tracker.reportable_tracks[0].item_id == "glasses_reading"

    def _required_margin(self, room, embedding_noise, seed=18, frames=25):
        rng = np.random.default_rng(seed)
        embedding = random_embedding(rng)
        objects = [
            scene_object(room, "glasses_1", "glasses", "dining_table", 0.14, embedding)
        ]
        detector = MockDetector(
            cameras=room.cameras,
            objects=objects,
            profile=DetectorProfile(
                max_recall=1.0, min_detectable_px=1.0, embedding_noise=embedding_noise
            ),
            rng=rng,
        )
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("glasses_reading", "glasses", embedding)
        run_frames(tracker, detector, frames)
        return tracker.reportable_tracks[0].identity_margin_required

    def test_noisier_appearance_demands_a_wider_margin(self, room):
        # The adaptive part of the threshold. It scales with how noisy this
        # track's appearance observations are, which is what lets one setting
        # serve both a clean 32 px crop and a marginal 17 px one.
        #
        # Note it tracks the noise *level*, not the amount of evidence
        # accumulated -- see Track.embedding_standard_error for why the
        # 1/sqrt(n) the formula suggests does not materialise.
        clean = self._required_margin(room, embedding_noise=0.08)
        noisy = self._required_margin(room, embedding_noise=0.40)
        assert clean is not None and noisy is not None
        assert noisy > 2 * clean

    def test_why_a_track_is_unidentified_is_recorded_not_just_asserted(self, room):
        # "I am not sure which" is more useful when the reason survives: two
        # items genuinely alike, or simply not enough seen yet.
        rng = np.random.default_rng(19)
        shared = random_embedding(rng)
        objects = [
            scene_object(room, "g_a", "glasses", "dining_table", 0.14, shared, u=0.3),
        ]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("glasses_his", "glasses", shared)
        tracker.register_item("glasses_hers", "glasses", shared + 0.01 * rng.normal(size=shared.shape))
        run_frames(tracker, detector, 8)

        track = tracker.reportable_tracks[0]
        assert track.item_id is None
        assert track.identity_margin is not None
        assert track.identity_margin_required is not None
        assert track.identity_margin < track.identity_margin_required

    def test_an_item_carried_across_the_room_answers_from_where_it_now_is(self, room):
        # A move large enough that no track can follow it: the object vanishes
        # from one place and appears in another, with nothing in between,
        # because the person carrying it occludes it the whole way.
        #
        # The old track survives as LOST, holding its last position. If it also
        # kept the identity binding, the person would be sent to the room the
        # glasses left. The binding has to move to the live track.
        rng = np.random.default_rng(16)
        embedding = random_embedding(rng)
        objects = [
            scene_object(room, "glasses_1", "glasses", "dining_table", 0.14, embedding)
        ]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(
            estimator=room.estimator(), config=TrackerConfig(lost_after_s=5.0)
        )
        tracker.register_item("glasses_reading", "glasses", embedding)
        run_frames(tracker, detector, 5)

        was = tracker.track_for_item("glasses_reading").position_world.copy()
        counter = room.point_on("kitchen_counter", 0.5, 0.5)
        detector.move("glasses_1", counter)
        run_frames(tracker, detector, 5, start=100.0)

        now = tracker.track_for_item("glasses_reading")
        assert np.linalg.norm(now.position_world - counter) < 0.10
        assert np.linalg.norm(now.position_world - was) > 1.0
        # ...and exactly one track claims the item, not two.
        assert sum(t.item_id == "glasses_reading" for t in tracker.tracks) == 1

    def test_identity_does_not_cross_class_labels(self, room):
        rng = np.random.default_rng(15)
        embedding = random_embedding(rng)
        objects = [
            scene_object(room, "keys_1", "keys", "kitchen_counter", 0.08, embedding)
        ]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        # Same appearance vector, wrong class. A keys-shaped blob must never be
        # bound to the registered glasses however similar the embedding.
        tracker.register_item("glasses_reading", "glasses", embedding)
        run_frames(tracker, detector, 5)
        assert tracker.reportable_tracks[0].item_id is None


class TestEndToEnd:
    """Spec §9: mock detections through tracking into storage and back out."""

    def test_a_full_run_answers_where_it_was_and_how_long_ago(self, room, clock):
        rng = np.random.default_rng(21)
        embedding = random_embedding(rng)
        objects = [
            scene_object(room, "glasses_1", "glasses", "dining_table", 0.14, embedding)
        ]
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("glasses_reading", "glasses", embedding)

        store = ItemStore(clock=clock)
        store.register_item("glasses_reading", "glasses", "your reading glasses")

        def cycle(timestamp):
            tracks = tracker.update(detector.detect_all(timestamp), timestamp)
            seen = set()
            for track in tracks:
                if track.item_id and track.state is TrackState.CONFIRMED:
                    store.record_fix(track.item_id, track.current_fix(),
                                     timestamp=timestamp, track_id=track.track_id)
                    seen.add(track.item_id)
            for item_id in {"glasses_reading"} - seen:
                store.record_disappearance(item_id, timestamp=timestamp)

        for frame in range(8):
            clock.set(1_700_000_000.0 + frame)
            cycle(clock.now())

        status = store.where_is("glasses_reading")
        assert status.status == "visible"
        assert status.surface_name == "dining_table"
        assert np.linalg.norm(status.position_world - objects[0].centre_world) < 0.05

        # The object is taken away, then the person asks ten minutes later.
        detector.remove("glasses_1")
        for frame in range(8, 12):
            clock.set(1_700_000_000.0 + frame)
            cycle(clock.now())

        clock.advance(600.0)
        later = store.where_is("glasses_reading")
        assert later.status == "seen_earlier"
        assert later.age_seconds == pytest.approx(600.0, abs=15.0)
        assert "dining table" in later.describe()

    def test_a_stationary_object_writes_far_fewer_rows_than_frames(self, room, clock):
        # Smoothing is what makes this true: without it, noise carries the raw
        # position back and forth across the movement threshold and a
        # motionless object writes a `moved` row every few frames.
        rng = np.random.default_rng(22)
        embedding = random_embedding(rng)
        objects = [
            scene_object(room, "glasses_1", "glasses", "dining_table", 0.14, embedding)
        ]
        detector = MockDetector(
            cameras=room.cameras,
            objects=objects,
            profile=DetectorProfile(max_recall=1.0, min_detectable_px=1.0),
            rng=rng,
        )
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("glasses_reading", "glasses", embedding)
        store = ItemStore(clock=clock)
        store.register_item("glasses_reading", "glasses", "your reading glasses")

        for frame in range(60):
            timestamp = 1_700_000_000.0 + frame
            for track in tracker.update(detector.detect_all(timestamp), timestamp):
                if track.item_id:
                    store.record_fix(track.item_id, track.current_fix(), timestamp=timestamp)

        assert store.event_count("glasses_reading") == 1


def _fix(point, confidence=0.9, method="multi_view", surface_assumed=False):
    from perception.geometry.estimator import PositionFix

    return PositionFix(
        point_world=np.asarray(point, dtype=float),
        confidence=confidence,
        method=method,
        camera_names=("cam_sw",) if surface_assumed else ("cam_sw", "cam_ne"),
        surface_assumed=surface_assumed,
    )


def _track_at(point, *, n=4) -> Track:
    """A track settled at a position by n identical fixes."""
    track = Track(track_id="track_test", label="glasses", created_at=0.0)
    for index in range(n):
        track.update(_fix(point), float(index))
    return track


class TestItemSize:
    def test_small_box_is_followed_but_only_reported_without_a_size(self, room):
        box = scene_object(room, "toy", "suitcase", "coffee_table", 0.15)
        detector = MockDetector(cameras=room.cameras, objects=[box], perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("case", "suitcase", unique_in_home=True)
        run_frames(tracker, detector, 6)
        track = tracker.track_for_item("case")
        assert track is not None and track.is_reportable

        tracker.register_item("case", "suitcase", unique_in_home=True, size_m=(0.6, 0.4, 0.2))
        run_frames(tracker, detector, 1, start=6)
        assert tracker.tracks == [track] and track.too_small
        assert track.item_id is None and track.identity_basis is None
        assert not tracker.reportable_tracks

    @pytest.mark.parametrize("with_toy", [False, True])
    def test_only_the_suitcase_is_bound(self, room, with_toy):
        objects = [scene_object(room, "case", "suitcase", "coffee_table", 0.6)]
        if with_toy:
            objects.append(scene_object(room, "toy", "suitcase", "kitchen_counter", 0.15))
        detector = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("case", "suitcase", unique_in_home=True, size_m=(0.6, 0.4, 0.2))
        run_frames(tracker, detector, 6)
        track = tracker.track_for_item("case")
        assert track is not None and track.identity_basis == "unique_in_home"
        if with_toy:
            nearest = min(objects, key=lambda obj: np.linalg.norm(track.position_world - obj.centre_world))
            assert nearest.item_id == "case"
        assert tracker.reportable_tracks == [track]

    def test_appearance_overrides_size(self, room):
        embedding = random_embedding(np.random.default_rng(3))
        obj = scene_object(room, "case", "suitcase", "coffee_table", 0.15, embedding)
        detector = MockDetector(cameras=room.cameras, objects=[obj], perfect=True)
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("case", "suitcase", embedding, size_m=(0.6, 0.4, 0.2))
        run_frames(tracker, detector, 8)
        assert tracker.track_for_item("case").identity_basis == "appearance"


class TestUniqueInHome:
    """Binding without appearance, on the installer's word that there is only one.

    OWLv2 produces no embeddings, so without this no track could ever answer for
    a registered item. The rule must bind when it is safe and refuse the moment
    the evidence contradicts the installer.
    """

    def _tracker(self, room, **flags):
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("remote_tv", "remote", **flags)
        return tracker

    def test_without_the_flag_an_embeddingless_track_stays_unidentified(self, room):
        objects = [scene_object(room, "r", "remote", "coffee_table", 0.16)]
        tracker = self._tracker(room)
        run_frames(tracker, MockDetector(cameras=room.cameras, objects=objects, perfect=True), 6)
        assert tracker.reportable_tracks and tracker.track_for_item("remote_tv") is None

    def test_with_the_flag_the_only_remote_is_the_remote(self, room):
        objects = [scene_object(room, "r", "remote", "coffee_table", 0.16)]
        tracker = self._tracker(room, unique_in_home=True)
        run_frames(tracker, MockDetector(cameras=room.cameras, objects=objects, perfect=True), 6)
        track = tracker.track_for_item("remote_tv")
        assert track is not None and track.identity_basis == "unique_in_home"

    def test_two_remotes_appearing_together_are_not_guessed_between(self, room):
        objects = [
            scene_object(room, "r1", "remote", "coffee_table", 0.16),
            scene_object(room, "r2", "remote", "kitchen_counter", 0.16),
        ]
        tracker = self._tracker(room, unique_in_home=True)
        run_frames(tracker, MockDetector(cameras=room.cameras, objects=objects, perfect=True), 6)
        assert tracker.track_for_item("remote_tv") is None
        assert len([t for t in tracker.reportable_tracks if t.label == "remote"]) == 2

    def test_a_second_remote_arriving_does_not_steal_the_binding(self, room):
        # Continuity: tracking followed the first remote, so it keeps the name;
        # the newcomer stays unidentified rather than the answer flipping.
        first = scene_object(room, "r1", "remote", "coffee_table", 0.16)
        detector = MockDetector(cameras=room.cameras, objects=[first], perfect=True)
        tracker = self._tracker(room, unique_in_home=True)
        run_frames(tracker, detector, 6)
        bound = tracker.track_for_item("remote_tv")
        detector.set_objects([first, scene_object(room, "r2", "remote", "kitchen_counter", 0.16)])
        run_frames(tracker, detector, 6, start=6.0)
        assert tracker.track_for_item("remote_tv") is bound
        others = [t for t in tracker.reportable_tracks if t.label == "remote" and t is not bound]
        assert others and all(t.item_id is None for t in others)

    def test_the_flag_is_ignored_when_two_items_share_the_label(self, room):
        objects = [scene_object(room, "r", "remote", "coffee_table", 0.16)]
        tracker = self._tracker(room, unique_in_home=True)
        tracker.register_item("remote_hifi", "remote", unique_in_home=True)
        run_frames(tracker, MockDetector(cameras=room.cameras, objects=objects, perfect=True), 6)
        assert tracker.track_for_item("remote_tv") is None and tracker.track_for_item("remote_hifi") is None

    def test_a_moved_remote_answers_from_its_new_place(self, room):
        detector = MockDetector(cameras=room.cameras, perfect=True,
                                objects=[scene_object(room, "r", "remote", "coffee_table", 0.16)])
        tracker = ObjectTracker(estimator=room.estimator(), config=TrackerConfig(lost_after_s=3.0))
        tracker.register_item("remote_tv", "remote", unique_in_home=True)
        run_frames(tracker, detector, 6)
        detector.move("r", room.point_on("kitchen_counter", 0.5, 0.5))
        run_frames(tracker, detector, 12, start=6.0)
        track = tracker.track_for_item("remote_tv")
        assert track.state is TrackState.CONFIRMED
        assert track.current_fix().surface_name == "kitchen_counter"

    def test_an_appearance_reference_still_takes_precedence(self, room):
        # With a reference embedding the flag is not needed, and appearance
        # (with its margin guard) decides.
        rng = np.random.default_rng(3)
        embedding = random_embedding(rng)
        objects = [scene_object(room, "r", "remote", "coffee_table", 0.16, embedding)]
        tracker = ObjectTracker(estimator=room.estimator())
        tracker.register_item("remote_tv", "remote", embedding, unique_in_home=True)
        run_frames(tracker, MockDetector(cameras=room.cameras, objects=objects, perfect=True), 8)
        assert tracker.track_for_item("remote_tv").identity_basis == "appearance"
