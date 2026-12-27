"""From a sentence to an answer and, when it is safe, a search area.

The words of an answer about an item come from the perception server's own
``ItemStatus.describe()``, which already refuses to state a stale position as
current and hedges a guessed surface. This layer adds only what the perception
server cannot know: what was asked, and what to say when the request itself is
unclear.
"""

from __future__ import annotations

from dataclasses import dataclass

from perception.storage.store import ItemStatus, ItemStore

from . import intent as intents
from .area import GONE, NOT_CURRENT, SURFACE_ASSUMED, AreaPolicy, NoArea, SearchArea, search_area


@dataclass(frozen=True)
class Response:
    text: str
    intent: intents.Intent
    statuses: tuple[ItemStatus, ...] = ()
    area: SearchArea | None = None
    """Set only when exactly one item was asked for and its position is good enough."""
    no_area_reason: str | None = None


_WHY_NOT_GOING = {
    # No pronouns: "glasses" and "keys" are plural, "phone" is singular.
    GONE: "That spot is out of date, so I won't take you there.",
    NOT_CURRENT: "That may be out of date, so I won't take you there.",
    SURFACE_ASSUMED: "I'm not sure enough of the exact spot to take you there.",
}


def _names(items: list[dict], item_ids) -> str:
    by_id = {item["item_id"]: item.get("display_name") or item["item_id"] for item in items}
    names = [by_id.get(item_id, item_id) for item_id in item_ids]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


def _tracked_kinds(items: list[dict]) -> str:
    kinds = sorted({item["label"] for item in items})
    if not kinds:
        return "nothing yet"
    return kinds[0] if len(kinds) == 1 else ", ".join(kinds[:-1]) + " and " + kinds[-1]


class Assistant:
    """Answers "where is my ...?" from the perception server's database.

    Open the database read-only: ``ItemStore(path, read_only=True)``. This
    layer never writes.
    """

    def __init__(self, store: ItemStore, policy: AreaPolicy = AreaPolicy(), picker=None) -> None:
        self.store = store
        self.policy = policy
        self.picker = picker
        """Optional model for requests that do not name the item (assistant.semantic)."""

    def handle(self, text: str) -> Response:
        items = self.store.items()
        intent = intents.resolve(text, items, self.picker)
        return self.answer(intent, items)

    def answer(self, intent: intents.Intent, items=None, *, confirmed=False) -> Response:
        """Look up the evidence at answer time, including after confirmation."""
        if items is None:
            items = self.store.items()
        kind = intent.kind

        if kind == intents.CANCEL:
            return Response("All right.", intent)
        if kind == intents.NO_SEARCH:
            return Response("I'm here if you need help finding something.", intent)
        if kind == intents.NOT_UNDERSTOOD:
            return Response(f"Sorry, I didn't catch that. I can help you find your {_tracked_kinds(items)}.",
                            intent)
        if kind == intents.UNSUPPORTED:
            return Response(f"I'm sorry, I can't keep track of that. I can look for your "
                            f"{_tracked_kinds(items)}.", intent)
        if kind == intents.CLARIFY:
            return Response(f"Do you mean {_names(items, intent.options)}?", intent)
        if kind == intents.CONFIRM:
            return Response(f"Are you looking for {_names(items, intent.item_ids)}?", intent)

        if kind not in (intents.FIND, intents.FIND_ALL) or not intent.item_ids:
            return Response("Which item would you like to find?", intent)
        registered = {item["item_id"] for item in items}
        if not set(intent.item_ids) <= registered:
            return Response("I don't recognize that item.", intent)
        statuses = tuple(self.store.where_are(intent.item_ids).values())
        text_out = " ".join(status.describe() for status in statuses)
        if intent.source == "model" and not confirmed:
            # Only the model decided: say what was understood, so a wrong
            # guess can be corrected before anyone goes looking.
            text_out = f"If you mean {_names(items, intent.item_ids)}: {text_out}"
        if kind == intents.FIND_ALL or len(statuses) != 1:
            # The robot goes to one place at a time.
            return Response(text_out, intent, statuses)

        result = search_area(statuses[0], self.policy)
        if isinstance(result, NoArea):
            reason = _WHY_NOT_GOING.get(result.reason)
            if reason and statuses[0].is_known:
                text_out += " " + reason
            return Response(text_out, intent, statuses, no_area_reason=result.reason)
        return Response(text_out, intent, statuses, area=result)
