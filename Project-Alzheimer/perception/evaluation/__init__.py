"""Measuring a detector on labelled photographs of the real room.

The LVIS benchmark ranks models; this measures the installation. Label format
in :mod:`.labels`, the labelling window in :mod:`.labeller`, scoring in
:mod:`.scoring`, and the workflow in ``experiments/room_photos.py``.
"""

from .labels import (
    ITEMS,
    LabelError,
    LabelledBox,
    PhotoLabels,
    StaleLabelsError,
    find_photos,
    load_labels,
    load_photo,
    new_labels,
    save_labels,
)
from .scoring import score_photo, summarise

__all__ = [
    "ITEMS",
    "LabelError",
    "LabelledBox",
    "PhotoLabels",
    "StaleLabelsError",
    "find_photos",
    "load_labels",
    "load_photo",
    "new_labels",
    "save_labels",
    "score_photo",
    "summarise",
]
