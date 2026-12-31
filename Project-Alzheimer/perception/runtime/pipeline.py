"""One sweep of the live system: a frame per camera in, events stored.

The same path ``demo.py`` walks with a mock detector -- detect, track, store --
extended to what a real detector needs:

- **Unidentified objects are stored as sightings.** OWLv2 produces no
  appearance signal, so most tracks can never be tied to a registered item.
  Spec §7 forbids guessing; spec §1 still wants the person helped. A track of
  glasses that belongs to nobody is recorded as "a pair of glasses", and the
  store offers it honestly when someone asks after theirs.
- **Cameras can be left out.** A camera with no fresh frame, one the drift
  check no longer trusts, or one whose frame the detector failed on
  contributes nothing to the sweep rather than stale or misplaced detections.
- **A camera that did not look is not evidence.** The tracker is told which
  cameras looked, and an object that none of them could see is neither
  re-confirmed nor reported gone: its record is left as it stands, so the
  person hears where it was last seen and how long ago. Without this, a frozen
  Wi-Fi stream would announce everything in its view as gone.

Frames are taken, not fetched: sources, timing and drift checking belong to
:mod:`perception.run`, which keeps this class testable with a mock detector
and no cameras at all.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from ..detection.base import Detector
from ..storage import ItemStore
from ..tracking import ObjectTracker, TrackerConfig, TrackState
from .change import ViewChangeMonitor

log = logging.getLogger("perception")


@dataclass(frozen=True)
class SweepReport:
    timestamp: float
    cameras_used: tuple[str, ...]
    cameras_skipped: dict[str, str]
    """Camera -> why it was left out of this sweep."""
    detections: dict[str, int]
    events: tuple[str, ...]
    """Human-readable lines for every row written this sweep."""
    unidentified_tracks: int
    seconds: float
    unwatched_tracks: int = 0
    """Confirmed objects no camera that looked this sweep had in view: kept as last seen."""


@dataclass
class PerceptionPipeline:
    detector: Detector
    tracker: ObjectTracker
    store: ItemStore
    item_ids: list[str]
    untrusted: dict[str, str] = field(default_factory=dict)
    """Camera -> reason it is currently excluded, e.g. a failed drift check."""
    view_changes: ViewChangeMonitor | None = field(default_factory=ViewChangeMonitor)
    """Whether the spot each object lay on still looks as it did; ``None`` to go without."""
    _open_sightings: set[str] = field(default_factory=set, repr=False)
    _dismissals_version: tuple | None = field(default=None, repr=False)

    @classmethod
    def from_config(cls, config, detector: Detector, store: ItemStore,
                    tracker_config: TrackerConfig | None = None) -> "PerceptionPipeline":
        """Wire a pipeline for a :class:`~perception.config.RoomConfig` installation.

        Track ids carry the run's start time, because the database outlives the
        process: see :attr:`~perception.tracking.ObjectTracker.id_prefix`.

        Unless a ``tracker_config`` is given, the tracker counts absence in the
        detector's own ``miss_correlation_s``: a detector whose misses persist
        must not have each miss taken as a fresh chance.
        """
        store.bind_room(config.name, config.width_m, config.depth_m, config.height_m,
                        config.marker_layout.origin_marker_id if config.marker_layout else None)
        run = time.strftime("%y%m%d%H%M%S", time.gmtime(store.clock.now()))
        if tracker_config is None:
            tracker_config = TrackerConfig(
                detector_miss_correlation_s=float(getattr(detector, "miss_correlation_s", 0.0)))
        tracker = ObjectTracker(estimator=config.estimator(), config=tracker_config,
                                id_prefix=f"track{run}")
        for item in config.items:
            tracker.register_item(item.item_id, item.label, unique_in_home=item.unique_in_home,
                                  size_m=item.size_m)
            store.register_item(item.item_id, item.label, item.display_name, aliases=item.aliases)
        return cls(detector, tracker, store, [item.item_id for item in config.items])

    def distrust(self, camera: str, reason: str) -> None:
        self.untrusted[camera] = reason

    def trust(self, camera: str) -> None:
        self.untrusted.pop(camera, None)

    def step(self, frames: dict, timestamp: float) -> SweepReport:
        """Detect in every usable frame, update the tracker, write what changed.

        ``frames`` maps camera name to an HxWx3 BGR frame, or ``None`` when
        that camera has nothing fresh to offer.
        """
        started = time.perf_counter()
        detections, used, skipped = {}, [], {}
        for name, frame in frames.items():
            if name in self.untrusted:
                skipped[name] = self.untrusted[name]
            elif frame is None:
                skipped[name] = "no fresh frame"
            elif name in self.tracker.cameras and _size(frame) != _calibrated_size(self.tracker.cameras[name]):
                # Every pixel coordinate would be wrong: a stream switched to its
                # sub-stream, or a camera replaced by a different model.
                width, height = _calibrated_size(self.tracker.cameras[name])
                skipped[name] = f"frame is {_size(frame)[0]}x{_size(frame)[1]} but it was calibrated at {width}x{height}"
            else:
                try:
                    detections[name] = self.detector.detect(frame, name, timestamp)
                except Exception as error:  # noqa: BLE001 - one camera's bad frame must not cost the others
                    log.debug("detector failed on %s", name, exc_info=True)
                    skipped[name] = f"detector failed: {type(error).__name__}: {error}"
                    continue
                used.append(name)

        version = self.store.dismissals_version()
        if version != self._dismissals_version:
            # Written by a person, from another process: picked up within a sweep.
            self.tracker.set_dismissals(self.store.dismissals())
            self._dismissals_version = version
        examined = {name: frames[name] for name in used}
        changed = self.view_changes.changed(self.tracker, examined, used) if self.view_changes else set()
        self.tracker.update(detections, timestamp, looked=used, changed=changed)
        if self.view_changes:
            self.view_changes.remember(self.tracker, examined, used, timestamp)
        events = self._record(timestamp)
        confirmed = [track for track in self.tracker.reportable_tracks if track.state is TrackState.CONFIRMED]
        unidentified = sum(1 for track in confirmed if track.item_id is None)
        return SweepReport(
            timestamp=timestamp,
            cameras_used=tuple(used),
            cameras_skipped=skipped,
            detections={name: len(found) for name, found in detections.items()},
            events=tuple(events),
            unidentified_tracks=unidentified,
            seconds=time.perf_counter() - started,
            unwatched_tracks=sum(1 for track in confirmed if track.last_watched < timestamp),
        )

    def _record(self, timestamp: float) -> list[str]:
        events = []
        for item_id in self.item_ids:
            track = self.tracker.track_for_item(item_id)
            confirmed = track is not None and track.state is TrackState.CONFIRMED
            if confirmed and track.last_seen < timestamp:
                # A tolerated miss keeps the track alive without refreshing the fix.
                continue
            fix = track.current_fix() if confirmed else None
            if fix is not None:
                event = self.store.record_fix(item_id, fix, timestamp=timestamp, track_id=track.track_id,
                                              identity_basis=track.identity_basis)
                if event:
                    events.append(f"{item_id} {event} on {_surface(fix)} ({track.identity_basis})")
                if track.track_id in self._open_sightings:
                    self.store.record_sighting_identified(track.track_id, item_id, timestamp=timestamp)
                    self._open_sightings.discard(track.track_id)
            elif self.store.record_disappearance(item_id, timestamp=timestamp,
                                                 track_id=track.track_id if track else None):
                events.append(f"{item_id} disappeared")

        still_open = set()
        for track in self.tracker.reportable_tracks:
            unwatched = track.state is TrackState.CONFIRMED and track.last_seen < timestamp
            if unwatched and track.track_id in self._open_sightings:
                still_open.add(track.track_id)  # neither seen nor gone this sweep
                continue
            if unwatched or track.item_id is not None or track.state is not TrackState.CONFIRMED:
                continue
            fix = track.current_fix()
            if fix is None:
                continue
            event = self.store.record_sighting(track.track_id, track.label, fix, timestamp=timestamp)
            if event:
                events.append(f"unidentified {track.label} {track.track_id} {event} on {_surface(fix)}")
            still_open.add(track.track_id)
        for track_id in self._open_sightings - still_open:
            if self.store.record_sighting_gone(track_id, timestamp=timestamp):
                events.append(f"unidentified {track_id} disappeared")
        self._open_sightings = still_open
        return events


def _size(frame) -> tuple[int, int]:
    return int(frame.shape[1]), int(frame.shape[0])


def _calibrated_size(camera) -> tuple[int, int]:
    return int(camera.intrinsics.width), int(camera.intrinsics.height)


def _surface(fix) -> str:
    return fix.surface_name.replace("_", " ") if fix.surface_name else "an unknown surface"
