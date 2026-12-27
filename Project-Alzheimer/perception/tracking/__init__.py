"""Turning per-frame detections into stable object identities -- spec §7.

    from perception.tracking import ObjectTracker

    tracker = ObjectTracker(estimator=room.estimator())
    tracker.register_item("glasses_reading", "glasses", reference_embedding)

    for frame_time in timeline:
        for track in tracker.update(detector.detect_all(frame_time), frame_time):
            if track.item_id:
                store.record_fix(track.item_id, track.current_fix(),
                                 timestamp=frame_time, track_id=track.track_id)

Three ideas do most of the work here, and all three are consequences of what
this system is actually watching rather than of tracking in general:

- **No velocity model.** Household objects are stationary until someone picks
  them up, at which point they are occluded and reappear elsewhere. See
  :mod:`~perception.tracking.track`.
- **Cross-camera association is a geometry question**, answered by how well
  the rays agree, not by appearance -- which is fortunate, because at these
  object sizes appearance is nearly no signal at all. See
  :mod:`~perception.tracking.association`.
- **Lifecycle thresholds follow from detector recall**, and this project's
  recall is low enough that the usual defaults are badly wrong. See
  :func:`~perception.tracking.tracker.frames_for_confident_absence`.
"""

from .association import (
    DEFAULT_APPEARANCE_WEIGHT,
    DEFAULT_GATE_PX,
    DEFAULT_MAX_RAY_RMS_M,
    Observation,
    cluster_across_cameras,
    match_to_tracks,
)
from .track import (
    DEFAULT_APPEARANCE_WINDOW,
    DEFAULT_MOVE_CONFIRM_COUNT,
    DEFAULT_MOVE_RESET_M,
    DEFAULT_SMOOTHING_WINDOW,
    Track,
    TrackState,
)
from .tracker import (
    ObjectTracker,
    RegisteredItem,
    TrackerConfig,
    frames_for_confident_absence,
    seconds_for_confident_absence,
)

__all__ = [
    "DEFAULT_APPEARANCE_WEIGHT",
    "DEFAULT_APPEARANCE_WINDOW",
    "DEFAULT_GATE_PX",
    "DEFAULT_MAX_RAY_RMS_M",
    "DEFAULT_MOVE_CONFIRM_COUNT",
    "DEFAULT_MOVE_RESET_M",
    "DEFAULT_SMOOTHING_WINDOW",
    "Observation",
    "ObjectTracker",
    "RegisteredItem",
    "Track",
    "TrackState",
    "TrackerConfig",
    "cluster_across_cameras",
    "frames_for_confident_absence",
    "match_to_tracks",
    "seconds_for_confident_absence",
]
