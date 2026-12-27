import pytest
from assistant.assistant import Assistant
from assistant.dialogue import Dialogue
from conftest import multi_view


class Guess:
    def pick(self, text):
        return "phone"


@pytest.mark.parametrize("text", [
    "my daughter will phone me later", "the remote is on the table, don't worry",
    "my phone rang", "my phone is charging", "the keys work", "call my son",
    "it is raining", "read a book to me", "turn on my phone", "everything looks fine",
    "I know where my phone is", "I was looking for my phone yesterday",
    "can you tell me the time on my phone", "please do not search for my phone",
])
def test_no_search_does_not_query_or_offer_a_target(text, home, monkeypatch):
    with home.reader() as db:
        def reject(*a, **kw):
            pytest.fail("unexpected coordinate query")
        monkeypatch.setattr(db, "where_is", reject)
        monkeypatch.setattr(db, "where_are", reject)
        chat = Dialogue(Assistant(db, picker=Guess()), confirm_all=True)
        response = chat.handle(text)
        assert response.intent.kind in ("no_search", "cancel", "not_understood")
        assert not chat.pending and not response.statuses


def test_custom_item_names_and_aliases_are_not_sql(home):
    home.writer.register_item("inhaler_1", "inhaler", "your blue inhaler")
    home.seen("inhaler_1", multi_view(1, 2, .5, "sideboard"))
    with home.reader() as db:
        result = Dialogue(Assistant(db)).handle("please find my blue inhaler")
        assert result.area.item_id == "inhaler_1"


def test_unregistered_item_cannot_be_redirected_by_picker(home):
    with home.reader() as db:
        chat = Dialogue(Assistant(db, picker=Guess()))
        assert chat.handle("where is my umbrella").intent.kind == "unsupported"
        assert not chat.pending


def test_only_positive_clause_is_used(home):
    with home.reader() as db:
        chat = Dialogue(Assistant(db))
        assert chat.handle("find my glasses, not my keys").intent.item_ids == ("glasses_reading",)
        assert chat.handle("I found my phone but where are my keys").intent.item_ids == ("keys_front_door",)


def test_personal_names_select_only_registered_item_and_conflicts_ask(home):
    home.writer.register_item("backup", "glasses", "your spare glasses",
                              aliases=["blue pair", "my readers"])
    home.writer.register_item("glasses_reading", "glasses", "your reading glasses",
                              aliases=["my readers"])
    home.seen("backup", multi_view(1, 2, .5, "sideboard"))
    with home.reader() as db:
        chat = Dialogue(Assistant(db))
        assert chat.handle("where is my blue pair").area.item_id == "backup"
        response = chat.handle("find my readers")
        assert response.intent.kind == "clarify" and response.area is None
        assert chat.handle("spare").area.item_id == "backup"


def test_model_abstention_and_invalid_target(home):
    from assistant.language import decode
    class Router:
        def classify(self, text):
            return decode("unknown-model-output" if "gadget" in text else "no_search")
    with home.reader() as db:
        chat = Dialogue(Assistant(db, picker=Router()))
        assert chat.handle("where are my glasses").intent.kind == "no_search"
        assert not chat.handle("where is my gadget").statuses


def test_confirmed_model_match_reports_the_location_directly(home):
    home.seen("phone_mobile", multi_view(1, 2, .5, "sideboard"))
    with home.reader() as db:
        chat = Dialogue(Assistant(db, picker=Guess()), confirm_all=True)
        assert chat.handle("Where is the thing I use to call my sister?").area is None
        answer = chat.handle("Yes please.")
        assert answer.intent.source == "model"
        assert answer.area.item_id == "phone_mobile"
        assert answer.text == "I can see your phone now, on the sideboard."


def test_description_fallback_confirms_before_revealing_coordinates(home):
    class AbstainingModel:
        def pick(self, text):
            return None
    home.seen("glasses_reading", multi_view(1, 2, .5, "sideboard"))
    with home.reader() as db:
        chat = Dialogue(Assistant(db, picker=AbstainingModel()))
        result = chat.handle("Where did I put the things I read with?")
        assert result.intent.kind == "confirm" and result.intent.source == "description"
        assert result.area is None and not result.statuses
        assert chat.handle("yes").area.item_id == "glasses_reading"
        assert chat.handle("Where did I put my classes?").area is None
