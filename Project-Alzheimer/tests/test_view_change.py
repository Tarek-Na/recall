"""Pixels as a second witness to absence: has the spot an object lay on changed?

Counting absence in the detector's miss correlation time keeps still objects
from being called gone, and makes a real removal take minutes to report. A
changed spot is what lets a real removal be believed on the old schedule --
and only then.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.detection import Detection, DetectorProfile, MockDetector, SceneObject
from perception.runtime.change import ViewChangeMonitor, patch_difference
from perception.simulation import default_room
from perception.simulation.render import item_planes, render_planes
from perception.tracking import ObjectTracker, TrackerConfig, TrackState

SWEEP_S = 2.0


@pytest.fixture(scope="module")
def room():
    return default_room(with_distortion=True)


@pytest.fixture(scope="module")
def glasses(room):
    return SceneObject("g", "glasses", room.point_on("dining_table", 0.5, 0.5), size_m=0.14)


@pytest.fixture(scope="module")
def clean(room, glasses):
    """Noise-free renders of every camera, with and without the glasses: rendered once, noised per frame."""
    return {present: {name: render_planes(camera, item_planes([glasses]) if present else [], seed=3,
                                          noise_sigma=0).astype(np.float32)
                      for name, camera in room.cameras.items()}
            for present in (True, False)}


def _frames(clean, present, rng, gain=1.0):
    return {name: np.clip(image * gain + rng.normal(0, 3, image.shape), 0, 255).astype(np.uint8)
            for name, image in clean[present].items()}


def _tracker(room, correlation_s=60.0):
    return ObjectTracker(estimator=room.estimator(), config=TrackerConfig(detector_miss_correlation_s=correlation_s))


def _seen(room, glasses, clean, monitor, tracker, sweeps, rng, start=0):
    """Sweeps in which the glasses are there and found; the monitor learns as the pipeline would."""
    detector = MockDetector(cameras=room.cameras, objects=[glasses], perfect=True)
    for index in range(start, start + sweeps):
        t = index * SWEEP_S
        frames = _frames(clean, True, rng)
        tracker.update(detector.detect_all(t), t)
        monitor.remember(tracker, frames, list(room.cameras), t)
    return start + sweeps


# -- the comparison ---------------------------------------------------------------


def test_brightness_and_contrast_are_not_change():
    rng = np.random.default_rng(0)
    reference = rng.normal(100, 30, (32, 32))
    assert patch_difference(1.3 * reference + 12.0, reference) == pytest.approx(0.0, abs=1e-3)
    assert patch_difference(rng.normal(100, 30, (32, 32)), reference) > 10


def test_a_camera_with_no_history_never_calls_anything_changed(room, glasses, clean):
    rng = np.random.default_rng(1)
    monitor, tracker = ViewChangeMonitor(), _tracker(room)
    _seen(room, glasses, clean, monitor, tracker, sweeps=3, rng=rng)  # too few sightings to learn from
    assert monitor.changed(tracker, _frames(clean, False, rng), list(room.cameras)) == set()


def test_the_learned_threshold_sits_near_the_noise_not_the_tracks_wander(room, glasses, clean):
    """Measured: cutting each patch around the track's current position learned thresholds of 9-11
    levels on a camera whose unchanged spots differ by about 2, because the position shifts a few
    centimetres between sightings. Every comparison must be at the pixel the reference was taken at."""
    rng = np.random.default_rng(7)
    monitor, tracker = ViewChangeMonitor(), _tracker(room)
    detector = MockDetector(cameras=room.cameras, objects=[glasses], perfect=False,
                            profile=DetectorProfile(max_recall=1.0, size_at_half_recall_px=0.0, min_detectable_px=0.0,
                                                    false_positive_rate=0.0, localisation_noise_px=3.0),
                            rng=np.random.default_rng(8))
    for index in range(40):
        t = index * SWEEP_S
        frames = _frames(clean, True, rng)
        tracker.update(detector.detect_all(t), t)
        monitor.remember(tracker, frames, list(room.cameras), t)
    assert max(monitor.threshold(name) for name in room.cameras) < 4.0


def test_a_removed_object_changes_its_spot_and_noise_or_light_do_not(room, glasses, clean):
    rng = np.random.default_rng(2)
    monitor, tracker = ViewChangeMonitor(), _tracker(room)
    _seen(room, glasses, clean, monitor, tracker, sweeps=30, rng=rng)
    (track,) = tracker.tracks
    looked = list(room.cameras)
    assert monitor.changed(tracker, _frames(clean, True, rng), looked) == set()
    assert monitor.changed(tracker, _frames(clean, True, rng, gain=1.3), looked) == set()
    assert monitor.changed(tracker, _frames(clean, True, rng, gain=0.75), looked) == set()
    assert monitor.changed(tracker, _frames(clean, False, rng), looked) == {track.track_id}


def test_a_person_in_the_way_is_not_change(room, glasses, clean):
    rng = np.random.default_rng(3)
    monitor, tracker = ViewChangeMonitor(), _tracker(room)
    end = _seen(room, glasses, clean, monitor, tracker, sweeps=30, rng=rng)
    t = end * SWEEP_S
    # A person box over the glasses in every camera; the pixels there are whatever the person is.
    boxes = {}
    for name, camera in room.cameras.items():
        pixel, visible = camera.project_one(glasses.position_world)
        if visible:
            boxes[name] = [Detection(name, "person", 0.9, [pixel[0] - 80, pixel[1] - 200, pixel[0] + 80, pixel[1] + 60], t)]
    tracker.update(boxes, t)
    assert monitor.changed(tracker, _frames(clean, False, rng), list(room.cameras)) == set()


# -- the tracker's use of it ------------------------------------------------------


def _taken(room, glasses, clean, *, with_monitor, seed=4):
    rng = np.random.default_rng(seed)
    monitor, tracker = ViewChangeMonitor(), _tracker(room)
    end = _seen(room, glasses, clean, monitor, tracker, sweeps=40, rng=rng)
    (track,) = tracker.tracks
    detector = MockDetector(cameras=room.cameras, objects=[], perfect=True)
    for index in range(end, end + 300):
        t = index * SWEEP_S
        frames = _frames(clean, False, rng)
        changed = monitor.changed(tracker, frames, list(room.cameras)) if with_monitor else set()
        tracker.update(detector.detect_all(t), t, changed=changed)
        monitor.remember(tracker, frames, list(room.cameras), t)
        if track.state is TrackState.LOST:
            return t - end * SWEEP_S
    return None


def test_a_removal_the_pixels_confirm_is_reported_on_the_old_schedule(room, glasses, clean):
    after = _taken(room, glasses, clean, with_monitor=True)
    assert after is not None and after <= TrackerConfig().lost_after_s + 2 * SWEEP_S


def test_without_the_pixels_it_waits_out_the_correlation_time(room, glasses, clean):
    after = _taken(room, glasses, clean, with_monitor=False)
    assert after is None or after >= 60.0


def test_the_pipeline_uses_the_pixels(room, glasses, clean):
    """End to end: a detector declaring 60 s of miss correlation, real frames, glasses taken."""
    from perception.clock import ManualClock
    from perception.config import ItemConfig, RoomConfig
    from perception.runtime.pipeline import PerceptionPipeline
    from perception.storage import ItemStore

    config = RoomConfig(name="t", width_m=room.width_m, depth_m=room.depth_m, height_m=room.height_m,
                        surfaces=room.surface_model, cameras=room.cameras,
                        items=[ItemConfig("g", "glasses", "the glasses", unique_in_home=True)])
    clock, rng = ManualClock(1_700_000_000.0), np.random.default_rng(6)
    detector = MockDetector(cameras=room.cameras, objects=[glasses], perfect=True,
                            profile=DetectorProfile(miss_correlation_s=60.0))
    pipeline = PerceptionPipeline.from_config(config, detector, ItemStore(clock=clock))
    assert pipeline.tracker.config.detector_miss_correlation_s == 60.0
    for _ in range(40):
        pipeline.step(_frames(clean, True, rng), clock.now())
        clock.advance(SWEEP_S)
    detector.set_objects([])
    taken_at, reported = clock.now(), None
    for _ in range(60):
        now = clock.now()
        report = pipeline.step(_frames(clean, False, rng), now)
        clock.advance(SWEEP_S)
        if reported is None and any(line == "g disappeared" for line in report.events):
            reported = now - taken_at
    assert reported is not None and reported <= TrackerConfig().lost_after_s + 2 * SWEEP_S


def test_misses_on_an_unchanged_spot_still_wait(room, glasses, clean):
    """The detector repeating itself: object there, pixels unchanged, every sweep a miss."""
    rng = np.random.default_rng(5)
    monitor, tracker = ViewChangeMonitor(), _tracker(room)
    end = _seen(room, glasses, clean, monitor, tracker, sweeps=40, rng=rng)
    (track,) = tracker.tracks
    blind = MockDetector(cameras=room.cameras, objects=[], perfect=True)  # finds nothing, glasses still there
    for index in range(end, end + 30):
        t = index * SWEEP_S
        frames = _frames(clean, True, rng)
        tracker.update(blind.detect_all(t), t, changed=monitor.changed(tracker, frames, list(room.cameras)))
    assert track.state is TrackState.CONFIRMED
