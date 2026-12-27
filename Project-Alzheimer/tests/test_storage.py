"""Storage -- spec §6, and the §9 criteria that go with it.

Covers:
* "Sub-threshold movement produces no stored record; supra-threshold movement does."
* "Querying an item that was never observed returns *unknown* cleanly."
* "Information age is computed against an injectable clock, so it is testable."
* "an object that leaves is declared gone exactly once"

and the requirement underneath all of them: never fabricate a position, and
never return a last-known value stripped of its age.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.geometry.estimator import METHOD_MULTI_VIEW, PositionFix
from perception.storage import (
    EVENT_APPEARED,
    EVENT_DISAPPEARED,
    EVENT_MOVED,
    STATUS_SEEN_EARLIER,
    STATUS_UNKNOWN,
    STATUS_VISIBLE,
    ItemStatus,
    ItemStore,
)


def make_fix(x: float, y: float, z: float = 0.75, *, confidence: float = 0.9,
             surface: str | None = "dining_table") -> PositionFix:
    return PositionFix(
        point_world=np.array([x, y, z]),
        confidence=confidence,
        method=METHOD_MULTI_VIEW,
        camera_names=("cam_sw", "cam_ne"),
        surface_name=surface,
        surface_assumed=False,
        quality={"ray_rms_distance_m": 0.004},
    )


@pytest.fixture
def store(clock) -> ItemStore:
    store = ItemStore(clock=clock)
    store.register_item("glasses_1", "glasses", "your reading glasses")
    yield store
    store.close()


class TestUnknownIsFirstClass:
    """Spec §9: "Querying an item that was never observed returns *unknown*
    cleanly."
    """

    def test_never_observed_registered_item(self, store):
        status = store.where_is("glasses_1")
        assert status.status == STATUS_UNKNOWN
        assert status.position_world is None
        assert not status.is_known

    def test_completely_unknown_item_does_not_raise(self, store):
        # No registration, no observation. Still an ItemStatus, not an
        # exception and not None -- spec §6 wants no special-case handling.
        status = store.where_is("never_heard_of_this")
        assert status.status == STATUS_UNKNOWN
        assert status.position_world is None

    def test_unknown_describes_itself_honestly(self, store):
        assert "don't know" in store.where_is("glasses_1").describe()

    def test_disappearance_of_an_unseen_item_writes_nothing(self, store):
        # There is nothing to have left. Writing a departure would imply a
        # sighting that never happened.
        assert store.record_disappearance("glasses_1") is False
        assert store.event_count() == 0


def test_database_cannot_be_reassigned_to_a_different_room(store):
    store.bind_room("living", 5, 4, 3, 0)
    store.bind_room("living", 5., 4., 3., 0)
    with pytest.raises(ValueError, match="Room frame"):
        store.bind_room("bedroom", 5, 4, 3, 0)


def test_failed_move_does_not_refresh_prior_position(store, clock, monkeypatch):
    store.record_fix("glasses_1", make_fix(1, 2))
    clock.advance(600)
    def failed(*args, **kwargs):
        raise RuntimeError("disk full")
    monkeypatch.setattr(store, "_write_event", failed)
    with pytest.raises(RuntimeError):
        store.record_fix("glasses_1", make_fix(3, 2))
    assert store.where_is("glasses_1").age_seconds == 600


def test_dismissal_never_refreshes_earlier_surface(store, clock):
    store.record_fix("glasses_1", make_fix(1, 2))
    clock.advance(600)
    store.record_fix("glasses_1", make_fix(3, 2))
    store.dismiss("glasses", (3, 2, .75))
    status = store.where_is("glasses_1")
    assert status.status == "seen_earlier" and status.age_seconds == 600


def test_late_event_cannot_resurrect_stale_location(store, clock):
    store.record_fix("glasses_1", make_fix(1, 2))
    clock.advance(60)
    store.record_fix("glasses_1", make_fix(1, 2))
    store.record_fix("glasses_1", make_fix(4, 2), timestamp=clock.now()-10)
    assert store.where_is("glasses_1").position_world[0] == 1
    assert not store.record_disappearance("glasses_1", timestamp=clock.now()-9)


def test_close_guess_never_renews_measured_position(store, clock):
    from dataclasses import replace
    stored = make_fix(1, 2)
    store.record_fix("glasses_1", stored)
    clock.advance(60)
    store.record_fix("glasses_1", replace(stored, surface_assumed=True, camera_names=("one",)))
    assert store.where_is("glasses_1").surface_assumed


def test_new_support_near_previous_position_is_meaningful(store):
    store.record_fix("glasses_1", make_fix(1, 2))
    store.record_fix("glasses_1", make_fix(1.08, 2, surface="sideboard"))
    assert store.where_is("glasses_1").surface_name == "sideboard"


class TestEventDrivenWrites:
    """Spec §6: "Writes must be event-driven, not per-frame."
    """

    def test_first_sighting_is_an_appearance(self, store):
        assert store.record_fix("glasses_1", make_fix(2.0, 1.3)) == EVENT_APPEARED
        assert store.event_count() == 1

    def test_sub_threshold_movement_writes_nothing(self, store):
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        # 5 cm, below the 15 cm threshold: estimation jitter, not movement.
        assert store.record_fix("glasses_1", make_fix(2.05, 1.3)) is None
        assert store.event_count() == 1

    def test_supra_threshold_movement_is_recorded(self, store):
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        assert store.record_fix("glasses_1", make_fix(2.5, 1.3)) == EVENT_MOVED
        assert store.event_count() == 2

    def test_a_static_object_polled_repeatedly_produces_one_row(self, store, clock, rng):
        # The failure this design exists to prevent: an object sitting still
        # for an hour must not generate an hour of rows.
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        for _ in range(500):
            clock.advance(1.0)
            jitter = rng.normal(0.0, 0.02, size=2)
            store.record_fix("glasses_1", make_fix(2.0 + jitter[0], 1.3 + jitter[1]))
        assert store.event_count() == 1

    def test_slow_drift_accumulates_against_the_last_stored_position(self, store):
        # Comparing against the last *stored* position, not the last observed
        # one, means a slow drift is eventually recorded rather than never
        # crossing the threshold.
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        for step in range(1, 6):
            store.record_fix("glasses_1", make_fix(2.0 + 0.04 * step, 1.3))
        assert store.event_count() == 2

    def test_threshold_is_configurable(self, clock):
        with ItemStore(clock=clock, movement_threshold_m=0.01) as store:
            store.register_item("keys_1", "keys")
            store.record_fix("keys_1", make_fix(1.0, 1.0))
            assert store.record_fix("keys_1", make_fix(1.05, 1.0)) == EVENT_MOVED

    def test_events_for_unregistered_items_are_refused(self, store):
        with pytest.raises(KeyError, match="unregistered item"):
            store.record_fix("ghost_item", make_fix(1.0, 1.0))


class TestDisappearance:
    """Spec §6: "Disappearance is the most valuable event in the system."
    """

    def test_disappearance_is_recorded(self, store):
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        assert store.record_disappearance("glasses_1") is True
        assert store.history("glasses_1")[0].event == EVENT_DISAPPEARED

    def test_declared_gone_exactly_once(self, store, clock):
        # Spec §9. A tracker reporting absence every frame must not fill the log.
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        assert store.record_disappearance("glasses_1") is True
        for _ in range(20):
            clock.advance(1.0)
            assert store.record_disappearance("glasses_1") is False
        assert sum(
            1 for event in store.history("glasses_1") if event.event == EVENT_DISAPPEARED
        ) == 1

    def test_the_last_known_position_survives_the_disappearance(self, store, clock):
        # "Last seen on the counter at 14:32, not visible since" -- the whole
        # point. The departure row carries no position, so the query has to
        # reach past it to the last sighting.
        store.record_fix("glasses_1", make_fix(2.0, 1.3, surface="kitchen_counter"))
        clock.advance(60.0)
        store.record_disappearance("glasses_1")
        clock.advance(600.0)

        status = store.where_is("glasses_1")
        assert status.status == STATUS_SEEN_EARLIER
        assert np.allclose(status.position_world[:2], [2.0, 1.3])
        assert status.surface_name == "kitchen_counter"
        assert status.disappeared_at is not None
        assert status.age_seconds == pytest.approx(660.0)

    def test_the_departure_row_itself_carries_no_position(self, store):
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        store.record_disappearance("glasses_1")
        assert store.history("glasses_1")[0].position_world is None

    def test_reappearance_after_absence_is_an_appearance(self, store, clock):
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        store.record_disappearance("glasses_1")
        clock.advance(300.0)
        assert store.record_fix("glasses_1", make_fix(2.02, 1.31)) == EVENT_APPEARED

    def test_status_returns_to_visible_after_reappearance(self, store, clock):
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        store.record_disappearance("glasses_1")
        clock.advance(300.0)
        store.record_fix("glasses_1", make_fix(4.0, 0.4))
        status = store.where_is("glasses_1")
        assert status.status == STATUS_VISIBLE
        assert status.disappeared_at is None


class TestInformationAge:
    """Spec §9: "Information age is computed against an injectable clock"."""

    def test_age_grows_with_the_clock(self, store, clock):
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        assert store.where_is("glasses_1").age_seconds == pytest.approx(0.0)
        clock.advance(45.0)
        assert store.where_is("glasses_1").age_seconds == pytest.approx(45.0)
        clock.advance(600.0)
        assert store.where_is("glasses_1").age_seconds == pytest.approx(645.0)

    def test_fresh_information_is_visible(self, store, clock):
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        clock.advance(5.0)
        assert store.where_is("glasses_1").status == STATUS_VISIBLE

    def test_stale_information_is_not_claimed_as_visible(self, store, clock):
        # The tracker stopped confirming without reporting a departure -- a
        # crash, or a camera outage. Claiming visibility would assert
        # something no longer being checked.
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        clock.advance(3600.0)
        assert store.where_is("glasses_1").status == STATUS_SEEN_EARLIER

    def test_a_position_can_never_arrive_without_its_age(self):
        # The invariant that stops a stale record becoming a confident lie.
        with pytest.raises(ValueError, match="must carry its age"):
            ItemStatus(
                item_id="x",
                status=STATUS_SEEN_EARLIER,
                position_world=np.zeros(3),
                age_seconds=None,
            )

    @pytest.mark.parametrize(
        "seconds, expected",
        [
            (10.0, "just now"),
            (600.0, "about 10 minutes ago"),
            (7200.0, "about 2 hours ago"),
            (180000.0, "about 2 days ago"),
        ],
    )
    def test_age_is_described_vaguely_not_numerically(self, store, clock, seconds, expected):
        # "about ten minutes ago", never "612 seconds ago". Spec §1.
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        store.record_disappearance("glasses_1")
        clock.advance(seconds)
        assert expected in store.where_is("glasses_1").describe()


class TestWhatIsRecorded:
    """Spec §6: "which item, where, when, how confident, which cameras
    contributed, and which surface the estimate relied on (if any)"."""

    def test_every_required_field_round_trips(self, store):
        fix = make_fix(2.0, 1.3, confidence=0.82, surface="dining_table")
        store.record_fix("glasses_1", fix, track_id="track_7")
        event = store.history("glasses_1")[0]

        assert event.item_id == "glasses_1"
        assert np.allclose(event.position_world, fix.point_world)
        assert event.timestamp == pytest.approx(store.clock.now())
        assert event.confidence == pytest.approx(0.82)
        assert event.camera_names == ("cam_sw", "cam_ne")
        assert event.surface_name == "dining_table"
        assert event.track_id == "track_7"

    def test_whether_the_surface_was_assumed_is_recorded(self, store):
        # A single-view fix depends on the surface being right; a multi-view
        # one merely labels it. Reading a record back later, that distinction
        # decides how much to trust the position.
        single = PositionFix(
            point_world=np.array([2.0, 1.3, 0.75]),
            confidence=0.5,
            method="single_view",
            camera_names=("cam_sw",),
            surface_name="dining_table",
            surface_assumed=True,
        )
        store.record_fix("glasses_1", single)
        assert store.history("glasses_1")[0].surface_assumed is True

    def test_quality_diagnostics_survive(self, store):
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        assert store.history("glasses_1")[0].quality["ray_rms_distance_m"] == pytest.approx(0.004)

    def test_numpy_values_in_quality_do_not_break_serialisation(self, store):
        fix = PositionFix(
            point_world=np.array([2.0, 1.3, 0.75]),
            confidence=np.float64(0.9),
            method=METHOD_MULTI_VIEW,
            camera_names=("cam_sw",),
            quality={"angle": np.float32(31.5), "n": np.int64(2),
                     "names": ["a"], "bad": np.float64("nan")},
        )
        store.record_fix("glasses_1", fix)
        assert store.history("glasses_1")[0].quality["n"] == 2


class TestQueryInterface:
    def test_status_serialises_for_the_interaction_layer(self, store):
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        data = store.where_is("glasses_1").to_dict()
        # The age travels with the position across the process boundary, so
        # the other process cannot present it as current either.
        assert data["age_seconds"] is not None
        assert data["position_world"] is not None
        assert "description" in data

    def test_where_are_covers_every_registered_item(self, store):
        store.register_item("keys_1", "keys", "your keys")
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        statuses = store.where_are()
        assert set(statuses) == {"glasses_1", "keys_1"}
        assert statuses["keys_1"].status == STATUS_UNKNOWN

    def test_history_is_newest_first(self, store, clock):
        store.record_fix("glasses_1", make_fix(2.0, 1.3))
        clock.advance(30.0)
        store.record_fix("glasses_1", make_fix(4.0, 0.4))
        history = store.history("glasses_1")
        assert [event.event for event in history] == [EVENT_MOVED, EVENT_APPEARED]

    def test_describe_uses_the_display_name_and_the_surface(self, store, clock):
        store.record_fix("glasses_1", make_fix(4.0, 0.4, surface="kitchen_counter"))
        store.record_disappearance("glasses_1")
        clock.advance(600.0)
        text = store.where_is("glasses_1").describe()
        assert "your reading glasses" in text
        assert "kitchen counter" in text
        assert "10 minutes ago" in text


class TestPersistence:
    def test_a_database_survives_being_reopened(self, tmp_path, clock):
        path = tmp_path / "items.db"
        with ItemStore(path, clock=clock) as store:
            store.register_item("glasses_1", "glasses", "your reading glasses")
            store.record_fix("glasses_1", make_fix(2.0, 1.3))
        clock.advance(120.0)
        with ItemStore(path, clock=clock) as reopened:
            status = reopened.where_is("glasses_1")
            assert np.allclose(status.position_world[:2], [2.0, 1.3])
            assert status.age_seconds == pytest.approx(120.0)


class TestSharedWithTheInteractionLayer:
    """The server writes the file; another process reads it at the same time."""

    @pytest.fixture
    def server(self, tmp_path, clock):
        with ItemStore(tmp_path / "items.sqlite", clock=clock) as store:
            store.register_item("glasses_1", "glasses", "your reading glasses")
            store.record_fix("glasses_1", make_fix(2.0, 1.3))
            yield store

    def test_a_reader_sees_the_servers_writes_as_they_happen(self, server, clock):
        with ItemStore(server.path, clock=clock, read_only=True) as reader:
            assert reader.where_is("glasses_1").status == STATUS_VISIBLE
            server.record_fix("glasses_1", make_fix(4.0, 3.0))
            assert np.allclose(reader.where_is("glasses_1").position_world[:2], [4.0, 3.0])

    def test_a_reader_mid_read_does_not_hold_up_the_server(self, server, clock):
        server._connection.execute("PRAGMA busy_timeout = 200")
        with ItemStore(server.path, clock=clock, read_only=True) as reader:
            reader._connection.execute("BEGIN")
            reader._connection.execute("SELECT * FROM events").fetchone()  # a read left open
            assert server.record_fix("glasses_1", make_fix(4.0, 3.0)) == EVENT_MOVED
            # ...and the open read keeps its consistent snapshot until it ends.
            assert reader._connection.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
            reader._connection.execute("COMMIT")
            assert reader._connection.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2

    def test_a_reader_cannot_write(self, server, clock):
        import sqlite3

        with ItemStore(server.path, clock=clock, read_only=True) as reader:
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                reader.record_fix("glasses_1", make_fix(4.0, 3.0))
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                reader.register_item("keys_1", "keys")

    def test_a_reader_still_answers_when_the_server_has_stopped(self, server, clock):
        path = server.path
        server.close()
        clock.advance(600.0)
        with ItemStore(path, clock=clock, read_only=True) as reader:
            assert "about 10 minutes ago" in reader.where_is("glasses_1").describe()

    def test_a_reader_is_told_plainly_when_there_is_no_database(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="has the perception server run yet"):
            ItemStore(tmp_path / "nothing.sqlite", read_only=True)
        with pytest.raises(ValueError, match="needs the path"):
            ItemStore(":memory:", read_only=True)


class TestStationaryObjects:
    """An object that does not move writes one row -- and must still read as visible."""

    def test_an_object_confirmed_every_frame_stays_visible_without_new_rows(self, store, clock):
        store.record_fix("glasses_1", make_fix(1.0, 1.0))
        for _ in range(3600):  # an hour of 1 Hz confirmations, nothing moving
            clock.advance(1.0)
            store.record_fix("glasses_1", make_fix(1.0, 1.0))
        status = store.where_is("glasses_1")
        assert status.status == STATUS_VISIBLE and status.age_seconds == pytest.approx(0.0)
        assert store.event_count("glasses_1") == 1

    def test_once_confirmations_stop_the_age_counts_from_the_last_one(self, store, clock):
        store.record_fix("glasses_1", make_fix(1.0, 1.0))
        clock.advance(600.0)
        store.record_fix("glasses_1", make_fix(1.0, 1.0))
        clock.advance(120.0)
        status = store.where_is("glasses_1")
        assert status.status == STATUS_SEEN_EARLIER and status.age_seconds == pytest.approx(120.0)

    def test_a_departure_ends_the_sighting_at_the_last_confirmation(self, store, clock):
        store.record_fix("glasses_1", make_fix(1.0, 1.0))
        clock.advance(300.0)
        store.record_fix("glasses_1", make_fix(1.0, 1.0))
        clock.advance(30.0)
        store.record_disappearance("glasses_1")
        clock.advance(600.0)
        status = store.where_is("glasses_1")
        assert status.status == STATUS_SEEN_EARLIER
        assert status.age_seconds == pytest.approx(630.0)


class TestUnidentifiedSightings:
    """Spec §7 forbids naming an object whose owner cannot be told; spec §1 still
    wants the person helped. "A pair of glasses is on the table, I can't tell
    whose" does both."""

    def test_a_sighting_is_written_event_by_event_like_an_item(self, store, clock):
        assert store.record_sighting("track_7", "glasses", make_fix(2.0, 1.0)) == EVENT_APPEARED
        assert store.record_sighting("track_7", "glasses", make_fix(2.05, 1.0)) is None
        assert store.record_sighting("track_7", "glasses", make_fix(2.5, 1.0)) == EVENT_MOVED
        assert store.record_sighting_gone("track_7") is True
        assert store.record_sighting_gone("track_7") is False

    def test_an_unknown_item_mentions_a_visible_object_of_its_kind(self, clock):
        store = ItemStore(clock=clock)
        store.register_item("keys_door", "keys", "your door keys")
        store.record_sighting("track_3", "keys", make_fix(4.3, 0.4, 0.92, surface="kitchen_counter"))
        status = store.where_is("keys_door")
        assert status.status == STATUS_UNKNOWN and status.position_world is None
        assert status.describe() == (
            "I don't know where to find your door keys. I haven't seen it recently. "
            "I can see some keys on the kitchen counter right now, but I can't tell whose."
        )

    def test_an_item_seen_earlier_mentions_only_later_sightings(self, store, clock):
        store.record_fix("glasses_1", make_fix(4.3, 0.4, 0.92, surface="kitchen_counter"))
        store.record_disappearance("glasses_1")
        store.record_sighting("track_old", "glasses", make_fix(1.0, 3.0, 0.42, surface="coffee_table"),
                              timestamp=clock.now() - 3600)
        clock.advance(7200.0)
        store.record_sighting("track_new", "glasses", make_fix(2.0, 1.3))
        store.record_sighting_gone("track_new")
        clock.advance(600.0)
        status = store.where_is("glasses_1")
        assert [s.track_id for s in status.unidentified_sightings] == ["track_new"]
        assert status.describe().endswith(
            "Since then I've seen a pair of glasses on the dining table, about 10 minutes ago, "
            "but I couldn't tell whose."
        )

    def test_a_visible_item_does_not_mention_other_objects(self, store):
        store.record_sighting("track_9", "glasses", make_fix(2.0, 1.3))
        store.record_fix("glasses_1", make_fix(4.3, 0.4))
        status = store.where_is("glasses_1")
        assert status.status == STATUS_VISIBLE and status.unidentified_sightings == ()

    def test_a_track_later_identified_is_no_longer_offered_as_unknown(self, clock):
        store = ItemStore(clock=clock)
        store.register_item("glasses_1", "glasses", "your reading glasses")
        store.register_item("phone_1", "phone", "your phone")
        store.record_sighting("track_2", "glasses", make_fix(2.0, 1.3))
        assert store.record_sighting_identified("track_2", "glasses_1") is True
        assert store.unidentified_sightings("glasses") == []
        assert store.record_sighting("track_2", "glasses", make_fix(3.0, 1.3)) is None

    def test_old_sightings_fall_out_of_the_window(self, clock):
        store = ItemStore(clock=clock, unidentified_window_s=3600.0)
        store.register_item("glasses_1", "glasses", "your reading glasses")
        store.record_sighting("track_1", "glasses", make_fix(2.0, 1.3))
        store.record_sighting_gone("track_1")
        clock.advance(7200.0)
        assert store.where_is("glasses_1").unidentified_sightings == ()

    def test_sightings_serialise_for_the_interaction_layer(self, store):
        store.record_sighting("track_4", "glasses", make_fix(2.0, 1.3))
        payload = store.where_is("glasses_1").to_dict()
        assert payload["unidentified_sightings"][0]["label"] == "glasses"
        assert "can't tell whose" in payload["description"]

    def test_how_an_item_was_identified_is_recorded(self, store):
        store.record_fix("glasses_1", make_fix(1.0, 1.0), identity_basis="unique_in_home")
        assert store.where_is("glasses_1").identity_basis == "unique_in_home"
        assert store.where_is("glasses_1").to_dict()["identity_basis"] == "unique_in_home"


class TestRestart:
    def test_sightings_left_open_are_closed_when_last_seen_not_at_restart(self, tmp_path, clock):
        path = tmp_path / "items.sqlite"
        first = ItemStore(path, clock=clock)
        first.register_item("glasses_1", "glasses", "your reading glasses")
        first.record_sighting("track_1", "glasses", make_fix(2.0, 1.3))
        clock.advance(120.0)
        first.record_sighting("track_1", "glasses", make_fix(2.0, 1.3))  # still there, confirmed
        seen_until = clock.now()
        first.close()

        clock.advance(3600.0)  # the server was down for an hour
        second = ItemStore(path, clock=clock)
        assert second.close_open_sightings() == 1
        assert second.close_open_sightings() == 0
        sighting = second.where_is("glasses_1").unidentified_sightings[0]
        assert sighting.status == "seen_earlier"
        assert sighting.last_seen_at == pytest.approx(seen_until)
        second.close()
