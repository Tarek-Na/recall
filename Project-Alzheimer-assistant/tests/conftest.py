"""A simulated perception database: written by the real ItemStore, read back read-only."""

from __future__ import annotations

import numpy as np
import pytest

from perception.clock import ManualClock
from perception.geometry.estimator import METHOD_MULTI_VIEW, METHOD_SINGLE_VIEW, PositionFix
from perception.storage.store import ItemStore

ITEMS = [
    ("glasses_reading", "glasses", "your reading glasses"),
    ("keys_front_door", "keys", "your door keys"),
    ("remote_tv", "remote", "the TV remote"),
    ("phone_mobile", "phone", "your phone"),
    ("wallet", "wallet", "your wallet"),
]


def multi_view(x, y, z, surface):
    return PositionFix(np.array([x, y, z]), 0.9, METHOD_MULTI_VIEW, ("cam_sw", "cam_ne"),
                       surface_name=surface, surface_assumed=False)


def single_view(x, y, z, surface):
    return PositionFix(np.array([x, y, z]), 0.6, METHOD_SINGLE_VIEW, ("cam_sw",),
                       surface_name=surface, surface_assumed=True)


class Home:
    """The server side: register items, record what the cameras saw."""

    def __init__(self, path, clock, items=ITEMS):
        self.path, self.clock = path, clock
        self.writer = ItemStore(path, clock=clock)
        for item_id, label, name in items:
            self.writer.register_item(item_id, label, name)

    def seen(self, item_id, fix):
        self.writer.record_fix(item_id, fix)

    def gone(self, item_id):
        self.writer.record_disappearance(item_id)

    def reader(self):
        return ItemStore(self.path, clock=self.clock, read_only=True)


@pytest.fixture
def clock():
    return ManualClock(1_800_000_000.0)


@pytest.fixture
def home(tmp_path, clock):
    h = Home(str(tmp_path / "items.sqlite"), clock)
    yield h
    h.writer.close()
