"""The live system: camera streams through detection, tracking and storage.

:mod:`.pipeline` is one sweep, :mod:`.sources` reads cameras, :mod:`.drift`
checks each camera against its permanent markers, and ``perception.run`` is the
command that runs them in a loop.
"""

from .drift import DRIFT_OK, DRIFTED, INCONSISTENT, NO_MARKER, DriftCheck, DriftMonitor
from .pipeline import PerceptionPipeline, SweepReport
from .sources import LiveSource, SourceHealth, VideoFileSource, open_source

__all__ = [
    "DRIFT_OK",
    "DRIFTED",
    "INCONSISTENT",
    "NO_MARKER",
    "DriftCheck",
    "DriftMonitor",
    "LiveSource",
    "PerceptionPipeline",
    "SourceHealth",
    "SweepReport",
    "VideoFileSource",
    "open_source",
]
