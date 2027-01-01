"""Synthetic room and synthetic observations.

Spec §9: "Build a synthetic room -- roughly 5 m x 4 m, 2.8 m ceiling, several
cameras in corners looking obliquely down -- project known 3D points into it,
and verify they can be recovered."

This lives in the package rather than in ``tests/`` because the experiments
that produce the report's measured figures need exactly the same room as the
tests do, and a room that drifts between the two would make the figures
describe something the tests never checked.
"""

from .marker_view import PHONE_MARKER_ID, render_marker_view
from .people import SimulatedPerson
from .room import SyntheticRoom, default_room

__all__ = ["PHONE_MARKER_ID", "SimulatedPerson", "SyntheticRoom", "default_room", "render_marker_view"]
