"""One local session. Pending intent is held in memory without a position."""
import time
from dataclasses import replace

from . import intent as i
from .assistant import Assistant


class Dialogue:
    def __init__(self, assistant: Assistant, *, now=time.monotonic, confirm_all=False,
                 timeout_s=30):
        self.assistant = assistant
        self.now = now
        self.confirm_all = confirm_all
        self.timeout_s = timeout_s
        self.pending = None
        self.started = 0

    def handle(self, text):
        words = i.normalise(text)
        phrase = " ".join(words)
        pending, self.pending = self.pending, None
        if not 0 <= self.now() - self.started < self.timeout_s:
            pending = None
        if ((words and words[0] in {"no", "not", "stop"})
                or "cancel" in words
                or i._has_any(words, ("do not find", "do not look", "do not need",
                                      "do not want", "stop looking", "cancel search"))):
            return self.assistant.answer(i.Intent(i.CANCEL, heard=text))
        items = self.assistant.store.items()
        if phrase in {"yes", "yes please", "correct", "that is right"}:
            if pending and pending.kind == i.CONFIRM and set(pending.item_ids) <= {
                    item["item_id"] for item in items}:
                return self.assistant.answer(replace(pending, kind=i.FIND, heard=text), confirmed=True)
            return self.assistant.answer(i.Intent(i.NOT_UNDERSTOOD, heard=text))

        request = i.resolve(text, items, self.assistant.picker, conversational=True)
        if pending and pending.kind == i.CLARIFY and request.kind in (i.NOT_UNDERSTOOD, i.NO_SEARCH):
            options = [item for item in items if item["item_id"] in pending.options]
            matches = i._narrow_by_name(words, options) if len(options) > 1 else []
            if len(matches) == 1 and set(words) <= set(i.normalise(matches[0]["display_name"])) | i._FILLER | {"one", "please"}:
                request = i.Intent(i.FIND, item_ids=(matches[0]["item_id"],), heard=text)
        if request.kind == i.FIND and (self.confirm_all or request.source in {"model", "description"}):
            request = replace(request, kind=i.CONFIRM)
        if request.kind in (i.CONFIRM, i.CLARIFY):
            self.pending, self.started = replace(request, heard=""), self.now()
        return self.assistant.answer(request)
