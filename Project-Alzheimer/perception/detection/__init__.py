"""Object detection: the interface, and a mock that needs no model.

Spec §3 builds this before any real detector exists, and spec §11 requires
that "a real detector can be substituted without changes to tracking or
storage". Everything above this package consumes :class:`Detection` objects
and never learns what produced them.

See ``docs/DETECTOR_SELECTION.md`` for which real models are candidates, and
why the licence constraint in spec §2 rules out the obvious one.
"""

from .base import Detection, Detector, filter_by_score, non_max_suppress
from .mock import (
    OWLV2_B16_RECALL,
    Confuser,
    TYPICAL_OBJECT_SIZES_M,
    DetectorProfile,
    MockDetector,
    RecallCurve,
    SceneObject,
    apparent_size_px,
    random_embedding,
)

__all__ = [
    "Detection",
    "Detector",
    "filter_by_score",
    "non_max_suppress",
    "Confuser",
    "MockDetector",
    "DetectorProfile",
    "RecallCurve",
    "OWLV2_B16_RECALL",
    "SceneObject",
    "apparent_size_px",
    "random_embedding",
    "TYPICAL_OBJECT_SIZES_M",
]
