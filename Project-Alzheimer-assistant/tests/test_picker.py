"""MiniLM picks, the word list cross-checks -- the rule measured in results/ITEM_PICKER.md."""

import pytest

from assistant import Assistant, intent as I
from assistant.semantic import DEFAULT_MODEL_DIR
from conftest import ITEMS, multi_view

REGISTERED = [{"item_id": i, "label": l, "display_name": n} for i, l, n in ITEMS]


class Fixed:
    """A stand-in model that always picks the same label (or nothing)."""

    def __init__(self, label):
        self.label = label

    def pick(self, text):
        return self.label


def test_the_model_resolves_what_the_word_list_cannot():
    result = I.resolve("I can't read the newspaper, where are my reading things", REGISTERED, Fixed("glasses"))
    assert result.kind == I.FIND
    assert result.item_ids == ("glasses_reading",)
    assert result.source == "model"


def test_agreement_is_a_plain_find():
    result = I.resolve("where are my keys", REGISTERED, Fixed("keys"))
    assert result.kind == I.FIND and result.source == "both"


def test_disagreement_asks_which():
    result = I.resolve("where are my keys", REGISTERED, Fixed("wallet"))
    assert result.kind == I.CLARIFY
    assert set(result.options) == {"keys_front_door", "wallet"}


def test_the_word_list_still_answers_when_the_model_is_unsure():
    result = I.resolve("where are my keys", REGISTERED, Fixed(None))
    assert result.kind == I.FIND and result.item_ids == ("keys_front_door",)


def test_found_it_cancels_whatever_the_model_thinks():
    assert I.resolve("I found my glasses, thanks", REGISTERED, Fixed("glasses")).kind == I.CANCEL


def test_naming_without_asking_is_still_checked_not_searched():
    result = I.resolve("my daughter will call me on the phone later", REGISTERED, Fixed("phone"))
    assert result.kind == I.CONFIRM


def test_a_model_pick_of_an_unregistered_kind_is_refused():
    no_wallet = [item for item in REGISTERED if item["label"] != "wallet"]
    assert I.resolve("where is the leather thing with my money", no_wallet, Fixed("wallet")).kind == I.UNSUPPORTED


def test_an_answer_resting_on_the_model_says_what_it_understood(home):
    home.seen("glasses_reading", multi_view(1.2, 3.1, 0.42, "coffee_table"))
    with home.reader() as store:
        response = Assistant(store, picker=Fixed("glasses")).handle("I can't read the newspaper, where are my reading things")
    assert response.text.startswith("If you mean your reading glasses: ")
    assert response.area is not None


needs_model = pytest.mark.skipif(not DEFAULT_MODEL_DIR.is_dir(), reason="MiniLM not downloaded")


@needs_model
@pytest.mark.parametrize("text, label", [
    ("I can't read the newspaper, where are my reading things", "glasses"),
    ("I want to change the channel, where is the thing for the TV", "remote"),
    ("I need to pay the delivery man, where is my money", "wallet"),
])
def test_real_minilm_ranks_indirect_requests_right(text, label):
    from assistant.semantic import MiniLMPicker
    scores = MiniLMPicker().similarities(text)
    assert max(scores, key=scores.get) == label


@needs_model
def test_real_minilm_answers_a_clear_one_and_abstains_below_the_measured_threshold():
    # The newspaper sentence ranks glasses first at 0.31, under the tuned 0.359:
    # the assistant asks back rather than guess. Lowering the threshold to pass
    # this would trade it for wrong picks measured on the tuning half.
    from assistant.semantic import MiniLMPicker
    picker = MiniLMPicker()
    assert picker.pick("I want to change the channel, where is the thing for the TV") == "remote"
    assert picker.pick("I can't read the newspaper, where are my reading things") is None


@needs_model
def test_real_minilm_abstains_on_small_talk():
    from assistant.semantic import MiniLMPicker
    assert MiniLMPicker().pick("what time is it") is None
