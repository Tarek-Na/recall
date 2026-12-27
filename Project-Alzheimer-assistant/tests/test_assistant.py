import pytest

from assistant import AreaPolicy, Assistant
from assistant.area import DEFAULT_RADIUS_M, GONE, NO_POSITION, NOT_CURRENT, SURFACE_ASSUMED
from conftest import multi_view, single_view


def ask(home, text, **policy):
    with home.reader() as store:
        return Assistant(store, AreaPolicy(**policy)).handle(text)


def test_a_visible_item_gets_an_answer_and_a_small_search_area(home):
    home.seen("glasses_reading", multi_view(1.2, 3.1, 0.42, "coffee_table"))
    response = ask(home, "I can't find my glasses")
    assert "coffee table" in response.text
    area = response.area
    assert area is not None
    assert area.centre_xy == pytest.approx((1.2, 3.1))
    assert area.radius_m == DEFAULT_RADIUS_M
    assert area.age_seconds is not None


def test_the_radius_is_a_setting(home):
    home.seen("glasses_reading", multi_view(1.2, 3.1, 0.42, "coffee_table"))
    assert ask(home, "where are my glasses", radius_m=0.5).area.radius_m == 0.5


def test_a_never_seen_item_is_i_dont_know_and_no_area(home):
    response = ask(home, "where is my wallet")
    assert "don't know" in response.text
    assert response.area is None
    assert response.no_area_reason == NO_POSITION


def test_an_item_that_was_taken_gets_its_last_place_but_no_area(home, clock):
    home.seen("keys_front_door", multi_view(4.2, 0.4, 0.92, "kitchen_counter"))
    clock.advance(600)
    home.gone("keys_front_door")
    response = ask(home, "where are my keys")
    assert "last saw" in response.text and "kitchen counter" in response.text
    assert response.area is None
    assert response.no_area_reason == GONE


def test_a_stale_sighting_is_not_sent_to_the_robot(home, clock):
    home.seen("phone_mobile", multi_view(2.0, 1.2, 0.75, "dining_table"))
    clock.advance(3600)  # the server stopped confirming it, without saying it went
    response = ask(home, "where's my phone")
    assert response.area is None
    assert response.no_area_reason == NOT_CURRENT
    assert "last saw" in response.text


def test_a_guessed_surface_is_hedged_and_not_sent_to_the_robot(home):
    home.seen("remote_tv", single_view(1.0, 3.0, 0.42, "coffee_table"))
    response = ask(home, "where is the remote")
    assert "probably" in response.text
    assert response.area is None
    assert response.no_area_reason == SURFACE_ASSUMED


def test_two_items_get_two_answers_and_no_single_goal(home):
    home.seen("keys_front_door", multi_view(4.2, 0.4, 0.92, "kitchen_counter"))
    home.seen("wallet", multi_view(0.2, 2.0, 0.8, "sideboard"))
    response = ask(home, "where are my keys and my wallet")
    assert "kitchen counter" in response.text and "sideboard" in response.text
    assert response.area is None


def test_unclear_requests_ask_rather_than_answer(home):
    home.seen("phone_mobile", multi_view(2.0, 1.2, 0.75, "dining_table"))
    response = ask(home, "my daughter will call me on the phone later")
    assert response.text.startswith("Are you looking for")
    assert response.statuses == () and response.area is None


def test_untracked_things_are_refused(home):
    response = ask(home, "where is my umbrella")
    assert "can't keep track" in response.text
    assert response.area is None


def test_the_assistant_never_writes(home):
    home.seen("glasses_reading", multi_view(1.2, 3.1, 0.42, "coffee_table"))
    before = home.writer.event_count()
    ask(home, "where are my glasses")
    ask(home, "I found my glasses")
    assert home.writer.event_count() == before


def test_a_bad_radius_is_refused():
    with pytest.raises(ValueError):
        AreaPolicy(radius_m=0)
    with pytest.raises(ValueError):
        AreaPolicy(radius_m=float("nan"))


def test_refusal_sentences_never_agree_a_pronoun_with_the_item(home, clock):
    from assistant.assistant import _WHY_NOT_GOING
    for sentence in _WHY_NOT_GOING.values():
        words = set(sentence.lower().replace(",", " ").replace(".", " ").split())
        assert not words & {"it", "they", "them", "its", "their"}, sentence


def test_the_area_carries_the_name_to_say_out_loud(home):
    home.seen("glasses_reading", multi_view(1.2, 3.1, 0.42, "coffee_table"))
    assert ask(home, "where are my glasses").area.display_name == "your reading glasses"
