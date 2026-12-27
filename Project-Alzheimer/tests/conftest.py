"""Shared fixtures.

Every test that needs geometry works against the same synthetic room, so an
error figure measured in one test means the same thing as in another.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.clock import ManualClock
from perception.simulation import SyntheticRoom, default_room


@pytest.fixture
def room() -> SyntheticRoom:
    """The spec §9 room: 5 x 4 x 2.8 m, four oblique corner cameras."""
    return default_room()


@pytest.fixture
def ideal_room() -> SyntheticRoom:
    """The same room with distortion-free lenses.

    Used where a test is about geometry rather than about lens modelling, so a
    failure points at the thing under test.
    """
    return default_room(with_distortion=False)


@pytest.fixture
def single_camera_room() -> SyntheticRoom:
    """One camera only -- forces the single-view support-plane path."""
    return default_room(n_cameras=1)


@pytest.fixture
def rng() -> np.random.Generator:
    """A seeded generator, so a failing test fails the same way twice."""
    return np.random.default_rng(20240501)


@pytest.fixture
def clock() -> ManualClock:
    """A clock starting at a fixed, obviously-synthetic UTC epoch time."""
    return ManualClock(1_700_000_000.0)
