"""Timestamped, confidence-carrying record of where things are.

Spec §6. The interface other components use is
:meth:`~perception.storage.store.ItemStore.where_is`, which always returns an
:class:`~perception.storage.store.ItemStatus` carrying the age of its own
information -- so a caller cannot accidentally present a stale position as a
current fact.
"""

from .store import (
    DEFAULT_DISMISSAL_RADIUS_M,
    DEFAULT_MOVEMENT_THRESHOLD_M,
    DEFAULT_VISIBLE_TIMEOUT_S,
    EVENT_APPEARED,
    EVENT_DISAPPEARED,
    EVENT_MOVED,
    STATUS_SEEN_EARLIER,
    STATUS_UNKNOWN,
    STATUS_VISIBLE,
    Dismissal,
    ItemStatus,
    ItemStore,
    Sighting,
    StoredEvent,
)

__all__ = [
    "ItemStore",
    "ItemStatus",
    "StoredEvent",
    "Sighting",
    "Dismissal",
    "DEFAULT_DISMISSAL_RADIUS_M",
    "EVENT_APPEARED",
    "EVENT_MOVED",
    "EVENT_DISAPPEARED",
    "STATUS_VISIBLE",
    "STATUS_SEEN_EARLIER",
    "STATUS_UNKNOWN",
    "DEFAULT_MOVEMENT_THRESHOLD_M",
    "DEFAULT_VISIBLE_TIMEOUT_S",
]
