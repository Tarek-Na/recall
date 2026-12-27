"""Correlated misses: a detector that misses the same object the same way, sweep after sweep.

The tracker's absence arithmetic assumes each sweep is an independent chance. A
real detector looking at an unchanged scene breaks that. ``miss_correlation_s``
lets the mock break it too, without changing how often it finds an object in
the long run -- so any change in absence timings is the correlation's doing.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.detection import DetectorProfile, MockDetector, SceneObject
from perception.simulation import default_room

SWEEP_S = 2.0


@pytest.fixture(scope="module")
def room():
    return default_room(with_distortion=True)


def _hits(room, correlation_s, frames, seed=0, camera="cam_ne"):
    phone = SceneObject("phone", "phone", room.point_on("dining_table", 0.5, 0.5), size_m=0.15)
    detector = MockDetector(cameras=room.cameras, objects=[phone],
                            profile=DetectorProfile.measured_per_item(false_positive_rate=0.0,
                                                                      miss_correlation_s=correlation_s),
                            rng=np.random.default_rng(seed))
    found = [any(d.label == "phone" for d in detector.detect(None, camera, t * SWEEP_S)) for t in range(frames)]
    return np.array(found), detector, phone


def _expected_recall(room, detector, phone, camera="cam_ne"):
    from perception.detection import apparent_size_px
    size = apparent_size_px(room.cameras[camera], phone.centre_world, phone.size_m)
    return detector.profile.recall_at(size, "phone")


def _mean_miss_run(found):
    runs, current = [], 0
    for hit in found:
        if hit:
            if current:
                runs.append(current)
            current = 0
        else:
            current += 1
    if current:
        runs.append(current)
    return float(np.mean(runs)) if runs else 0.0


def test_long_run_detection_rate_is_unchanged(room):
    found, detector, phone = _hits(room, correlation_s=20.0, frames=20000)
    assert found.mean() == pytest.approx(_expected_recall(room, detector, phone), abs=0.04)


def test_misses_come_in_longer_runs_as_correlation_grows(room):
    independent = _mean_miss_run(_hits(room, 0.0, 6000)[0])
    correlated = _mean_miss_run(_hits(room, 60.0, 6000)[0])
    assert correlated > 3 * independent


def test_runs_are_measured_in_seconds_not_frames(room):
    """Halving the frame rate must not halve how long the detector stays wrong."""
    phone = SceneObject("phone", "phone", room.point_on("dining_table", 0.5, 0.5), size_m=0.15)
    runs = []
    for interval in (1.0, 4.0):
        detector = MockDetector(cameras=room.cameras, objects=[phone],
                                profile=DetectorProfile.measured_per_item(false_positive_rate=0.0,
                                                                          miss_correlation_s=60.0),
                                rng=np.random.default_rng(1))
        found = [any(detector.detect(None, "cam_ne", t * interval)) for t in range(int(40000 / interval))]
        runs.append(_mean_miss_run(found) * interval)
    assert runs[0] == pytest.approx(runs[1], rel=0.35)


def test_moving_an_object_gives_the_detector_a_fresh_look(room):
    phone = SceneObject("phone", "phone", room.point_on("dining_table", 0.5, 0.5), size_m=0.15)
    detector = MockDetector(cameras=room.cameras, objects=[phone],
                            profile=DetectorProfile.measured_per_item(miss_correlation_s=600.0))
    detector.detect(None, "cam_ne", 0.0)
    assert detector._miss_state
    detector.move("phone", room.point_on("coffee_table", 0.5, 0.5))
    assert not any(key[1] == "phone" for key in detector._miss_state)


def _phone_on_the_table(room, detector_correlation_s, tracker_correlation_s, seed=4):
    from perception.tracking import ObjectTracker, TrackerConfig

    phone = SceneObject("phone", "phone", room.point_on("coffee_table", 0.5, 0.4), size_m=0.15)
    detector = MockDetector(cameras=room.cameras, objects=[phone],
                            profile=DetectorProfile.measured_per_item(false_positive_rate=0.0,
                                                                      miss_correlation_s=detector_correlation_s),
                            rng=np.random.default_rng(seed))
    tracker = ObjectTracker(estimator=room.estimator(),
                            config=TrackerConfig(detector_miss_correlation_s=tracker_correlation_s))
    return detector, tracker


def _times_called_gone(detector, tracker, sweeps, start=0):
    from perception.tracking import TrackState

    gone, previous = 0, {}
    for index in range(start, start + sweeps):
        t = index * SWEEP_S
        tracker.update(detector.detect_all(t), t)
        for track in tracker.tracks:
            if track.state is TrackState.LOST and previous.get(track.track_id) is TrackState.CONFIRMED:
                gone += 1
        previous = {track.track_id: track.state for track in tracker.tracks}
    return gone


def test_a_still_phone_is_called_gone_when_the_tracker_assumes_independence(room):
    """The failure the measurement found, pinned: misses persisting 30 s, a tracker assuming none."""
    detector, tracker = _phone_on_the_table(room, 30.0, 0.0)
    assert _times_called_gone(detector, tracker, sweeps=900) > 0


def test_counting_absence_in_correlation_times_keeps_a_still_phone(room):
    detector, tracker = _phone_on_the_table(room, 30.0, 30.0)
    assert _times_called_gone(detector, tracker, sweeps=900) == 0


def test_a_phone_really_taken_is_still_reported(room):
    from perception.tracking import TrackState

    detector, tracker = _phone_on_the_table(room, 30.0, 30.0)
    _times_called_gone(detector, tracker, sweeps=150)
    (track,) = [t for t in tracker.tracks if t.label == "phone" and t.state is TrackState.CONFIRMED]
    needed_s = tracker.misses_for_absence(track) * 30.0
    detector.set_objects([])
    lost_after = None
    for index in range(150, 150 + int(2 * needed_s / SWEEP_S) + 30):
        t = index * SWEEP_S
        tracker.update(detector.detect_all(t), t)
        if lost_after is None and track.state is TrackState.LOST:
            lost_after = t - 150 * SWEEP_S
    assert lost_after is not None
    assert lost_after <= needed_s + 2 * SWEEP_S


def test_the_real_detector_declares_the_measured_correlation_without_loading():
    from perception.detection.huggingface import MEASURED_MISS_CORRELATION_S, OpenVocabularyDetector

    detector = OpenVocabularyDetector()
    assert not detector.is_loaded
    assert detector.miss_correlation_s == MEASURED_MISS_CORRELATION_S["owlv2-base-patch16-ensemble"] == 60.0


def test_the_pipeline_counts_absence_in_the_detectors_own_correlation_time(room):
    from perception.clock import ManualClock
    from perception.config import ItemConfig, RoomConfig
    from perception.runtime.pipeline import PerceptionPipeline
    from perception.storage import ItemStore
    from perception.tracking import TrackerConfig

    config = RoomConfig(name="t", width_m=room.width_m, depth_m=room.depth_m, height_m=room.height_m,
                        surfaces=room.surface_model, cameras=room.cameras,
                        items=[ItemConfig("p", "phone", "the phone")])
    store = ItemStore(clock=ManualClock(1_700_000_000.0))
    correlated = MockDetector(cameras=room.cameras, profile=DetectorProfile(miss_correlation_s=45.0))
    assert PerceptionPipeline.from_config(config, correlated, store).tracker.config.detector_miss_correlation_s == 45.0
    independent = MockDetector(cameras=room.cameras)
    assert PerceptionPipeline.from_config(config, independent, store).tracker.config.detector_miss_correlation_s == 0.0
    explicit = PerceptionPipeline.from_config(config, correlated, store, TrackerConfig(lost_after_s=3.0))
    assert explicit.tracker.config.detector_miss_correlation_s == 0.0  # an explicit config is taken as given


def test_a_history_of_nothing_but_misses_asks_for_the_cap_not_a_crash(room):
    """Waiting out the correlation time lets a run of misses outgrow the look window; the
    rate estimate is then 0 and the misses needed infinite, which must mean the cap."""
    from perception.tracking import ObjectTracker, Track

    tracker = ObjectTracker(estimator=room.estimator())
    track = Track(track_id="t", label="phone", created_at=0.0)
    for t in range(70):
        track.mark_missed(float(t))
    assert tracker.misses_for_absence(track) == tracker.config.max_misses_for_absence


def test_a_long_run_of_misses_does_not_erase_the_rate_it_is_judged_against():
    """Measured: with 60 s per needed miss, taken glasses were never reported, because the run
    pushed every earlier hit out of the look window and the misses needed rose to the cap."""
    from perception.tracking import Track

    track = Track(track_id="t", label="glasses", created_at=0.0)
    for t in range(30):
        track._looks.append(True)
    track.mark_missed(30.0)
    at_start = track.detection_rate_lower_bound()
    for t in range(31, 200):
        track.mark_missed(float(t))
    assert track.detection_rate_lower_bound() == pytest.approx(at_start)


def test_glasses_really_taken_are_reported_at_the_measured_correlation_time(room):
    from perception.tracking import ObjectTracker, TrackerConfig, TrackState

    glasses = SceneObject("g", "glasses", room.point_on("dining_table", 0.5, 0.5), size_m=0.14)
    detector = MockDetector(cameras=room.cameras, objects=[glasses], perfect=True)
    tracker = ObjectTracker(estimator=room.estimator(), config=TrackerConfig(detector_miss_correlation_s=60.0))
    for index in range(60):
        tracker.update(detector.detect_all(index * SWEEP_S), index * SWEEP_S)
    (track,) = tracker.tracks
    needed_s = tracker.seconds_for_absence(track)
    detector.set_objects([])
    lost_after = None
    for index in range(60, 60 + int(needed_s / SWEEP_S) + 30):
        t = index * SWEEP_S
        tracker.update(detector.detect_all(t), t)
        if lost_after is None and track.state is TrackState.LOST:
            lost_after = t - 60 * SWEEP_S
    assert lost_after is not None and lost_after <= needed_s + 2 * SWEEP_S


def test_no_correlation_draws_exactly_as_before(room):
    """Every existing measurement keeps its random sequence."""
    phone = SceneObject("phone", "phone", room.point_on("dining_table", 0.5, 0.5), size_m=0.15)
    runs = []
    for profile in (DetectorProfile.measured_per_item(), DetectorProfile.measured_per_item(miss_correlation_s=0.0)):
        detector = MockDetector(cameras=room.cameras, objects=[phone], profile=profile, rng=np.random.default_rng(5))
        runs.append([len(detector.detect(None, name, t)) for t in range(30) for name in room.cameras])
    assert runs[0] == runs[1]
