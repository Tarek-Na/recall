import pytest

from assistant import intent as I
from conftest import ITEMS

REGISTERED = [{"item_id": i, "label": l, "display_name": n} for i, l, n in ITEMS]


def resolve(text, items=REGISTERED):
    return I.resolve(text, items)


@pytest.mark.parametrize("text, item_id", [
    ("I can't find my glasses", "glasses_reading"),
    ("where are my specs", "glasses_reading"),
    ("Where did I put my spectacles?", "glasses_reading"),
    ("have you seen my keys", "keys_front_door"),
    ("I lost my house keys again", "keys_front_door"),
    ("where's my mobile", "phone_mobile"),
    ("I need my phone", "phone_mobile"),
    ("where is the clicker", "remote_tv"),
    ("I can't find the TV remote", "remote_tv"),
    ("where's my purse", "wallet"),
    ("glasses?", "glasses_reading"),
    ("wallet", "wallet"),
    ("I haven't found my glasses", "glasses_reading"),
])
def test_everyday_requests_name_the_right_item(text, item_id):
    result = resolve(text)
    assert result.kind == I.FIND
    assert result.item_ids == (item_id,)


@pytest.mark.parametrize("text, item_id", [
    ("where are my glases", "glasses_reading"),
    ("i cant find my walet", "wallet"),
])
def test_misheard_spellings_still_match(text, item_id):
    assert resolve(text).item_ids == (item_id,)


def test_a_drinking_glass_is_not_glasses():
    assert resolve("where is my glass").kind == I.UNSUPPORTED


def test_two_items_in_one_request():
    result = resolve("where are my keys and my wallet")
    assert result.kind == I.FIND
    assert result.item_ids == ("keys_front_door", "wallet")


@pytest.mark.parametrize("text", ["I found my glasses", "never mind", "got it, thanks", "forget it"])
def test_found_or_never_mind_cancels(text):
    assert resolve(text).kind == I.CANCEL


@pytest.mark.parametrize("text, item_id", [
    ("Have you found my glasses?", "glasses_reading"),
    ("Did you find my phone?", "phone_mobile"),
    ("Has anyone found my keys?", "keys_house"),
    ("Not sure where I put my keys", "keys_house"),
    ("No, where are my keys?", "keys_house"),
    ("Where are my glasses? I found my keys", "glasses_reading"),
    ("I found my keys. Where are my glasses?", "glasses_reading"),
    ("I found my keys where are my glasses", "glasses_reading"),
    ("Where are my glasses and I found my keys", "glasses_reading"),
])
def test_search_requests_with_negative_or_found_phrases(text, item_id):
    items = [
        {"item_id": "glasses_reading", "label": "glasses"},
        {"item_id": "keys_house", "label": "keys"},
        {"item_id": "phone_mobile", "label": "phone"},
    ]
    result = resolve(text, items)
    assert result.kind == I.FIND
    assert result.item_ids == (item_id,)


@pytest.mark.parametrize("text", [
    "no", "no thanks", "not now", "stop", "stop looking", "no, that's not it",
    "not my phone", "no phone", "stop looking for my phone",
    "Where are my keys? I found my keys",
    "Where are my keys? I found them",
])
def test_refusals_still_cancel(text):
    assert resolve(text).kind == I.CANCEL


def test_found_clause_cannot_select_a_pair_of_glasses():
    result = resolve("Where are my glasses? I found my reading glasses", TWO_GLASSES)
    assert result.kind == I.CLARIFY
    assert set(result.options) == {"glasses_reading", "glasses_sun"}


def test_an_untracked_thing_is_refused_not_guessed():
    assert resolve("where is my umbrella").kind == I.UNSUPPORTED


def test_a_kind_that_is_not_registered_is_refused():
    no_wallet = [item for item in REGISTERED if item["label"] != "wallet"]
    assert resolve("where is my wallet", no_wallet).kind == I.UNSUPPORTED


def test_naming_an_item_without_asking_is_checked_not_searched():
    result = resolve("my daughter will call me on the phone later")
    assert result.kind == I.CONFIRM
    assert result.item_ids == ("phone_mobile",)


def test_everything():
    result = resolve("where is everything")
    assert result.kind == I.FIND_ALL
    assert set(result.item_ids) == {item["item_id"] for item in REGISTERED}


def test_nonsense_is_not_understood():
    assert resolve("hmm").kind == I.NOT_UNDERSTOOD
    assert resolve("").kind == I.NOT_UNDERSTOOD


TWO_GLASSES = REGISTERED + [{"item_id": "glasses_sun", "label": "glasses", "display_name": "your sunglasses"}]


def test_two_pairs_of_glasses_ask_which():
    result = resolve("where are my glasses", TWO_GLASSES)
    assert result.kind == I.CLARIFY
    assert set(result.options) == {"glasses_reading", "glasses_sun"}


def test_two_pairs_of_glasses_resolved_by_the_name_used():
    result = resolve("where are my reading glasses", TWO_GLASSES)
    assert result.kind == I.FIND
    assert result.item_ids == ("glasses_reading",)
