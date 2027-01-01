import pytest

from assistant.assistant import Assistant
from assistant.dialogue import Dialogue
from conftest import Home, multi_view


@pytest.mark.parametrize("text", [
    "no", "no thanks", "not now", "stop", "stop looking", "no, that's not it",
])
def test_refusal_discards_pending_confirmation(home, clock, text):
    with home.reader() as db:
        chat = Dialogue(Assistant(db), now=clock.now, confirm_all=True)
        assert chat.handle("find my phone").intent.kind == "confirm"
        assert chat.handle(text).intent.kind == "cancel"
        assert chat.pending is None
        assert not chat.handle("yes").statuses


@pytest.mark.parametrize("confirm_all", [False, True])
def test_rejection_with_new_request_replaces_pending_choice(tmp_path, clock, confirm_all):
    home = Home(str(tmp_path / "items.sqlite"), clock, [
        ("phone_mobile", "phone", "your phone"),
        ("keys_house", "keys", "your house keys"),
    ])
    try:
        with home.reader() as db:
            chat = Dialogue(Assistant(db), now=clock.now, confirm_all=confirm_all)
            assert chat.handle("my daughter will call me on the phone later").intent.kind == "confirm"
            response = chat.handle("No, where are my keys?")
            assert response.intent.kind == ("confirm" if confirm_all else "find")
            assert response.intent.item_ids == ("keys_house",)
            if confirm_all:
                assert chat.handle("yes").intent.item_ids == ("keys_house",)
            assert chat.pending is None
    finally:
        home.writer.close()


def test_confirm_rechecks_current_position(home, clock):
    home.seen("remote_tv", multi_view(1, 3, .5, "coffee_table"))
    with home.reader() as db:
        chat = Dialogue(Assistant(db), now=clock.now)
        assert chat.handle("the remote is on the table").area is None
        assert chat.handle("yes please").area.item_id == "remote_tv"
        assert chat.handle("yes").area is None
        chat.handle("the remote is on the table")
        home.gone("remote_tv")
        assert chat.handle("yes").area is None


def test_voice_confirmation_cancel_timeout_and_negation(home, clock):
    with home.reader() as db:
        chat = Dialogue(Assistant(db), now=clock.now, confirm_all=True)
        for cancel in ("no", "stop", "never mind", "cancel", "don't find my phone"):
            assert chat.handle("find my phone").intent.kind == "confirm"
            assert chat.handle(cancel).intent.kind == "cancel"
            assert not chat.handle("yes").statuses
        chat.handle("find my phone")
        clock.advance(60)
        assert not chat.handle("yes").statuses


def test_resolve_follow_up_using_name(home):
    home.writer.register_item("spare", "glasses", "your spare glasses")
    with home.reader() as db:
        chat = Dialogue(Assistant(db))
        assert chat.handle("find my glasses").intent.kind == "clarify"
        assert chat.handle("spare").intent.item_ids == ("spare",)


def test_future_sightings_never_get_a_destination(home):
    home.writer.record_fix("phone_mobile", multi_view(1, 3, .5, "coffee_table"),
                           timestamp=home.clock.now()+5)
    with home.reader() as db:
        assert Assistant(db).handle("find my phone").area is None


def test_negative_requests_and_a_correction_never_dispatch_old_target(home):
    home.seen("phone_mobile", multi_view(1, 3, .5, "coffee_table"))
    with home.reader() as db:
        chat = Dialogue(Assistant(db))
        for phrase in ("not my phone", "stop looking for my phone", "cancel phone", "no phone"):
            assert chat.handle(phrase).area is None
        chat.handle("the remote is on the table")
        assert chat.handle("no, my phone").area is None
        assert chat.handle("yes").area is None


def test_silence_discards_confirmation_and_does_not_call_model(home):
    class Picker:
        def pick(self, text):
            assert text.strip()
            return "phone"
    with home.reader() as db:
        chat = Dialogue(Assistant(db, picker=Picker()), confirm_all=True)
        assert chat.handle("find my phone").intent.kind == "confirm"
        assert chat.handle("").intent.kind == "not_understood"
        assert not chat.handle("yes").statuses
