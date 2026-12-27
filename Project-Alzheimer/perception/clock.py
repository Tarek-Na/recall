"""Time source.

Spec §4: time is UTC epoch seconds as a float. Never local time, never naive
datetimes. Spec §9: information age must be computed against an injectable
clock so it is testable.

Every module that needs the current time takes a ``Clock`` rather than calling
``time.time()`` directly, so tests can advance time deliberately instead of
sleeping.
"""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    """Anything that can report the current UTC epoch time in seconds."""

    def now(self) -> float:
        """Return UTC epoch seconds as a float."""
        ...


class SystemClock:
    """The real clock. UTC epoch seconds, from ``time.time()``."""

    __slots__ = ()

    def now(self) -> float:
        return time.time()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "SystemClock()"


class ManualClock:
    """A clock that only moves when a test tells it to.

    >>> c = ManualClock(1000.0)
    >>> c.now()
    1000.0
    >>> c.advance(30.0)
    1030.0
    """

    __slots__ = ("_now",)

    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        """Move the clock forward. Returns the new time."""
        if seconds < 0:
            raise ValueError("ManualClock cannot go backwards")
        self._now += float(seconds)
        return self._now

    def set(self, epoch_seconds: float) -> float:
        """Jump to an absolute time. Returns the new time."""
        self._now = float(epoch_seconds)
        return self._now

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ManualClock({self._now!r})"


DEFAULT_CLOCK = SystemClock()
