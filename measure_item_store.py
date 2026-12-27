"""Measure the on-disk SQLite store with synthetic object positions."""
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from recall_demo import ItemStore, ManualClock, np
from perception.geometry.estimator import METHOD_MULTI_VIEW, PositionFix


def main():
    clock = ManualClock(1_800_000_000.)
    ids = [f"item_{i}" for i in range(20)]
    fixes = [
        PositionFix(np.array([x, 2, .8]), .9, METHOD_MULTI_VIEW, ("a", "b"))
        for x in (1., 2.)
    ]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "items.sqlite"
        with ItemStore(path, clock=clock) as writer:
            for item_id in ids:
                writer.register_item(item_id, "remote")
            for sweep in range(500):
                clock.advance(1.)
                for item_id in ids:
                    writer.record_fix(item_id, fixes[sweep % 2])
            assert writer.event_count() == 10_000
            with ItemStore(path, clock=clock, read_only=True) as reader:
                times = []
                for index in range(1000):
                    start = perf_counter()
                    status = reader.where_is(ids[index % len(ids)])
                    times.append(1000 * (perf_counter() - start))
                    assert status.status == "visible" and status.position_world[0] == 2.
        print(f"20 items, 10,000 position events, {path.stat().st_size:,} bytes after closing")
        print(f"1,000 lookups, median {median(times):.3f} ms, p95 {sorted(times)[949]:.3f} ms")


if __name__ == "__main__":
    main()
