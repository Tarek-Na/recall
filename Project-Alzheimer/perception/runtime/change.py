"""Has the spot an object was last seen on changed? Pixels, as a second witness to absence.

The tracker counts absence in the detector's miss correlation time, because a
detector looking at an unchanged scene misses the same object the same way,
sweep after sweep (``experiments/colab/miss_persistence.py``: about a minute
for OWLv2). That stops still objects being called gone, and it makes a real
removal of a poorly detected one take minutes to report.

The pixels can tell the two apart. If the patch of image where an object lay
looks as it did when the object was last seen, the misses are the detector
repeating itself. If it has plainly changed, something happened there, and
the misses are evidence. This module answers that question per camera and per
track; the tracker decides what to do with the answer.

Kept honest by three rules:

- **Brightness is not change.** Each patch has its mean taken out before
  comparison, so a lamp switched on or auto-exposure moving does not count.
- **A person in the way is not change.** A view the tracker holds as covered
  by a person box is neither compared nor used as a reference.
- **The reference is the last time it was seen.** Taken whenever the track is
  confirmed in a sweep, from every camera that looked and had the spot in view,
  so slow drift in light over a day does not accumulate against an old picture.

What it cannot tell: *why* the spot changed. Something put down on top of the
object changes it too. That is why a changed view only shortens the wait --
the tracker still needs its full count of misses -- and never by itself
declares anything gone.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

DEFAULT_HALF_SIZE_PX = 16
"""Half the side of the compared patch: about one small object's width at these distances."""
CHANGE_FACTOR = 1.5
"""A spot has changed when its difference exceeds this many times the camera's own 95th percentile
of differences between sightings of objects that were there all along."""
MIN_SAMPLES = 20
"""Sightings needed per camera before it can call anything changed. Until then it never does."""
SAMPLE_WINDOW = 200


def patch_difference(current: np.ndarray, reference: np.ndarray) -> float:
    """What is left of the difference once brightness and contrast are allowed for.

    The mean absolute residual of ``current`` against the reference under the
    best-fitting ``gain x reference + offset``, in 8-bit levels. Removing only
    the means was measured not to be enough: light 0.8-1.25 times as bright
    reached 9 levels on an unchanged spot, above the faintest removal (7.3).
    """
    a = np.asarray(current, dtype=np.float32)
    b = np.asarray(reference, dtype=np.float32)
    a, b = a - a.mean(), b - b.mean()
    power = float(np.sum(b * b))
    gain = float(np.sum(a * b)) / power if power > 0 else 0.0
    return float(np.mean(np.abs(a - gain * b)))


@dataclass
class ViewChangeMonitor:
    """Reference patches per track and camera, and whether each spot has changed since."""

    half_size_px: int = DEFAULT_HALF_SIZE_PX
    factor: float = CHANGE_FACTOR
    min_samples: int = MIN_SAMPLES
    _references: dict = field(default_factory=dict, repr=False)
    """(track_id, camera) -> (pixel, grey patch) from the last sweep the track was seen in.

    The pixel is kept so every later comparison is cut at the same place. Cut
    around the track's *current* position instead, the patches were measured to
    misalign by the few centimetres a position moves between sightings: learned
    thresholds came out at 9-11 levels on a camera whose unchanged spots differ
    by about 2, and most removals fell under them.
    """
    _unchanged: dict = field(default_factory=dict, repr=False)
    """camera -> recent differences between two sightings of an object that was there both times."""

    def threshold(self, camera_name: str) -> float:
        """This camera's level for "changed", learned from its own sightings; infinite until it has enough.

        Not a fixed number, because the noise floor is the camera's: measured on
        rendered frames with 3-level sensor noise, unchanged spots differed by
        1.6-2.5 levels and removals by 3.2-15.6. A real camera's noise and video
        compression will put that floor somewhere else, and a fixed threshold
        tuned on simulated noise would be a guess. Every time an object is seen
        again, its new patch against its last one is a sample of "unchanged" on
        exactly this camera.
        """
        samples = self._unchanged.get(camera_name)
        if samples is None or len(samples) < self.min_samples:
            return float("inf")
        return self.factor * float(np.quantile(np.asarray(samples), 0.95))

    def _patch(self, frame, pixel):
        if frame is None or getattr(frame, "ndim", 0) < 2:
            return None
        height, width = frame.shape[:2]
        x, y, h = int(round(pixel[0])), int(round(pixel[1])), self.half_size_px
        if x - h < 0 or y - h < 0 or x + h > width or y + h > height:
            return None
        patch = frame[y - h:y + h, x - h:x + h]
        return patch.mean(axis=2) if patch.ndim == 3 else patch

    def _usable(self, tracker, looked, name, pixel) -> bool:
        return name in looked and name in tracker.cameras and not tracker.covered(name, pixel)

    def changed(self, tracker, frames: dict, looked) -> set[str]:
        """Tracks whose spot, in some camera that looked and could see it, differs from its reference."""
        changed = set()
        for (track_id, name), (pixel, reference) in self._references.items():
            if track_id in changed or not self._usable(tracker, looked, name, pixel):
                continue
            patch = self._patch(frames.get(name), pixel)
            if patch is not None and patch_difference(patch, reference) > self.threshold(name):
                changed.add(track_id)
        return changed

    def remember(self, tracker, frames: dict, looked, timestamp: float) -> None:
        """Take references for every track seen this sweep; forget tracks that are gone.

        Before a reference is replaced, the same spot -- at the reference's own
        pixel -- is compared with it: the object was there both times, so the
        difference is a sample of "unchanged" on this camera.
        """
        live = {track.track_id for track in tracker.tracks}
        self._references = {key: value for key, value in self._references.items() if key[0] in live}
        for track in tracker.tracks:
            if track.last_seen != timestamp or track.position_world is None:
                continue
            for name in looked:
                if name not in tracker.cameras:
                    continue
                previous = self._references.get((track.track_id, name))
                if previous is not None and self._usable(tracker, looked, name, previous[0]):
                    again = self._patch(frames.get(name), previous[0])
                    if again is not None:
                        samples = self._unchanged.setdefault(name, deque(maxlen=SAMPLE_WINDOW))
                        samples.append(patch_difference(again, previous[1]))
                pixel, visible = tracker.cameras[name].project_one(track.position_world)
                if not visible or tracker.covered(name, pixel):
                    continue
                patch = self._patch(frames.get(name), pixel)
                if patch is not None:
                    self._references[(track.track_id, name)] = (np.asarray(pixel, dtype=float).copy(), patch.copy())
