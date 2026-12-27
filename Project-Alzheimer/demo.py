"""A runnable walk through everything built so far.

    python demo.py

Stages a small drama in the synthetic room -- glasses are put on the dining
table, later moved to the kitchen counter, and finally pocketed -- and shows
what the system records and what it would tell the person at each point.

No camera, no GPU, no trained model. Everything here runs on numpy, scipy and
opencv, which is the whole argument of spec section 3's build order: the parts
that decide whether this project works can be built and validated today.

The full path is real: mock detections -> association -> tracking -> geometry
-> storage -> a spoken-style answer. The only thing standing in for production
is the detector itself, and it is behind an interface the real one will
implement.
"""

from __future__ import annotations

import numpy as np

from perception.clock import ManualClock
from perception.detection import MockDetector, SceneObject, random_embedding
from perception.simulation import default_room
from perception.storage import ItemStore
from perception.tracking import ObjectTracker, TrackerConfig, TrackState

ITEM_ID = "glasses_reading"
DISPLAY_NAME = "your reading glasses"


def perception_cycle(detector, tracker, store, clock, *, label: str) -> None:
    """One full cycle: detect everywhere, track, then store only if it matters."""
    timestamp = clock.now()
    tracker.update(detector.detect_all(timestamp), timestamp)
    track = tracker.track_for_item(ITEM_ID)

    if track is None or track.state is not TrackState.CONFIRMED:
        state = "no track" if track is None else track.state.value
        wrote = store.record_disappearance(ITEM_ID, timestamp=timestamp)
        outcome = "DISAPPEARED recorded" if wrote else "nothing written"
        print(f"  {label:<20} {state:<12} -> {outcome}")
        return

    event = store.record_fix(
        ITEM_ID, track.current_fix(), timestamp=timestamp, track_id=track.track_id
    )
    print(
        f"  {label:<20} {track.state.value:<12} -> "
        f"{(event or 'nothing written'):<22} "
        f"{track.max_cameras_seen} cams, confidence {track.confidence:.2f}"
    )


def main() -> None:
    clock = ManualClock(1_700_000_000.0)
    room = default_room()
    rng = np.random.default_rng(42)

    embedding = random_embedding(rng)
    glasses = SceneObject(
        item_id="glasses_on_the_table",
        label="glasses",
        position_world=room.point_on("dining_table", 0.4, 0.5),
        size_m=0.14,
        embedding=embedding,
    )
    detector = MockDetector(cameras=room.cameras, objects=[glasses], rng=rng)

    tracker = ObjectTracker(
        estimator=room.estimator(), config=TrackerConfig(lost_after_s=30.0)
    )
    # The reference appearance of *this person's* glasses. Without it the
    # tracker would still follow the object, but could never say whose it is.
    tracker.register_item(ITEM_ID, "glasses", embedding)

    store = ItemStore(clock=clock)
    store.register_item(ITEM_ID, "glasses", DISPLAY_NAME)

    print(f"Room: {room.width_m} x {room.depth_m} x {room.height_m} m, "
          f"{len(room.cameras)} cameras, {len(room.surface_model)} surfaces")
    print(f"Truth: glasses on the dining table at "
          f"{np.round(glasses.centre_world, 3)}\n")

    # One frame per second, which is a realistic rate for objects that sit
    # still for hours. The clock then jumps between scenes, so the ages the
    # system reports at the end are the ages a person would actually see.
    frames_per_scene = 8
    cycles = 0

    def scene(heading: str) -> None:
        nonlocal cycles
        print(heading)
        for index in range(frames_per_scene):
            perception_cycle(detector, tracker, store, clock, label=f"frame {index}")
            clock.advance(1.0)
            cycles += 1

    scene("On the dining table, eight frames at 1 Hz:\n"
          "  (the first frames: a track is not believed on one sighting, and\n"
          "   identity waits for enough appearance evidence to be sure whose)")

    clock.advance(300.0)
    detector.move("glasses_on_the_table", room.point_on("kitchen_counter", 0.5, 0.5))
    scene("\nFive minutes later, someone has moved them to the kitchen counter:")

    clock.advance(300.0)
    detector.remove("glasses_on_the_table")
    scene("\nFive minutes after that, they have been pocketed and left the room:")

    print(f"\nRows written across all {cycles} cycles: {store.event_count()} "
          "(event-driven, not per-frame -- spec section 6)")

    print("\n--- What the person is told, over time ---")
    for wait_minutes in (0, 10, 120):
        clock.advance(wait_minutes * 60.0)
        status = store.where_is(ITEM_ID)
        print(f"  [{status.status:<13}] {status.describe()}")

    print("\n--- What was actually stored ---")
    for event in reversed(store.history(ITEM_ID)):
        where = (
            "  (no position -- that is the point of a disappearance row)"
            if event.position_world is None
            else f"  at ({event.position_world[0]:.2f}, {event.position_world[1]:.2f}, "
                 f"{event.position_world[2]:.2f}) on {event.surface_name}"
        )
        print(f"  {event.event:<12} t={event.timestamp:.0f}{where}")

    print("\n--- An item that was never seen ---")
    store.register_item("keys_front_door", "keys", "your door keys")
    unknown = store.where_is("keys_front_door")
    print(f"  [{unknown.status:<13}] {unknown.describe()}")
    print("  No exception, no None, no invented coordinate.")

    store.close()


if __name__ == "__main__":
    main()
