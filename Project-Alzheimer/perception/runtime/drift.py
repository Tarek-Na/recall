"""Noticing a camera that has been knocked since it was calibrated.

A one-degree knock moves triangulated positions by about 5 cm, too little for
the tracker to notice and plenty to put an object on the wrong side of a table.
The permanent markers make it visible: each should appear exactly where the
calibrated camera projects it. See
:func:`perception.geometry.calibration.calibration_drift_px` for the
measurements behind the budget.

With several markers in view, a knocked camera moves all of them. If only some
have moved, the likelier story is that a marker itself was moved -- someone
straightened a picture -- so that is reported as inconsistent rather than as
drift, and the camera is not thrown out for it.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..geometry.calibration import DEFAULT_DRIFT_BUDGET_PX, CalibrationError, MarkerLayout, calibration_drift_px
from ..geometry.camera import Camera
from ..geometry.markers import DEFAULT_DICTIONARY, DuplicateMarkerError, detect_markers

DRIFT_OK = "ok"
DRIFTED = "drifted"
INCONSISTENT = "inconsistent"
NO_MARKER = "no_marker"


@dataclass(frozen=True)
class DriftCheck:
    camera: str
    marker_px: dict[int, float]
    """Permanent marker id -> RMS corner error in pixels, for each one found."""
    budget_px: float
    note: str | None = None

    @property
    def status(self) -> str:
        if not self.marker_px:
            return NO_MARKER
        over = [px > self.budget_px for px in self.marker_px.values()]
        if all(over):
            return DRIFTED
        return INCONSISTENT if any(over) else DRIFT_OK

    @property
    def worst_px(self) -> float | None:
        return max(self.marker_px.values()) if self.marker_px else None

    def describe(self) -> str:
        if self.status == NO_MARKER:
            return f"{self.camera}: no permanent marker visible ({self.note or 'occluded?'}); drift unchecked"
        shown = ", ".join(f"#{m} {px:.1f} px" for m, px in sorted(self.marker_px.items()))
        verdicts = {
            DRIFT_OK: "within budget",
            DRIFTED: "the camera has moved since calibration; recalibrate it",
            INCONSISTENT: "markers disagree; one may have been moved rather than the camera",
        }
        return f"{self.camera}: {shown} (budget {self.budget_px:g} px) -- {verdicts[self.status]}"


@dataclass
class DriftMonitor:
    cameras: dict[str, Camera]
    layout: MarkerLayout
    marker_ids: list[int]
    budget_px: float = DEFAULT_DRIFT_BUDGET_PX
    dictionary: str = DEFAULT_DICTIONARY

    def check(self, camera_name: str, frame) -> DriftCheck:
        try:
            found = detect_markers(frame, self.dictionary)
        except DuplicateMarkerError as error:
            return DriftCheck(camera_name, {}, self.budget_px, note=str(error))
        camera = self.cameras[camera_name]
        measured = {}
        for marker_id in self.marker_ids:
            if marker_id not in found:
                continue
            try:
                measured[marker_id] = calibration_drift_px(camera, self.layout.corners_world(marker_id), found[marker_id])
            except CalibrationError:
                measured[marker_id] = float("inf")
        return DriftCheck(camera_name, measured, self.budget_px)
