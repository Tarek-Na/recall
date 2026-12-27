"""Geometry failure modes.

Spec §5: degenerate geometry must raise, not return a plausible-looking
number. These exceptions exist so that "I don't know" propagates upward as a
control-flow event that a caller has to handle, rather than as a float that
looks exactly like a good answer.
"""

from __future__ import annotations


class GeometryError(Exception):
    """Base class for every geometric failure in this package."""


class DegenerateGeometryError(GeometryError):
    """The requested estimate is not numerically meaningful.

    Raised when:
      * a viewing ray is too close to parallel with the surface it is being
        intersected with (grazing incidence -> unbounded horizontal error),
      * the intersection lies behind the camera,
      * the rays given to a multi-view estimate are too close to parallel for
        the intersection to mean anything.
    """


class OutOfBoundsError(GeometryError):
    """The ray met the surface's plane, but outside the surface's extent.

    The maths worked; the answer is off the edge of the table. Distinct from
    a degenerate geometry because the caller may reasonably try another
    surface.
    """


class CalibrationError(GeometryError):
    """A camera pose could not be solved, or did not meet the error budget.

    Spec §5: reject a calibration that misses the reprojection error budget
    rather than returning a bad pose silently.
    """

    def __init__(self, message: str, *, reprojection_rms_px: float | None = None,
                 budget_px: float | None = None) -> None:
        super().__init__(message)
        self.reprojection_rms_px = reprojection_rms_px
        self.budget_px = budget_px
