"""What is the person asking for?

Turns an English sentence ("I can't find my glasses", "where did I put my
specs") into one of the items the perception server tracks.

Two pickers, combined by the rule measured in results/ITEM_PICKER.md:

* a **word list**, testable line by line, which cannot hallucinate an item and
  catches speech recognition errors ("glases", "walet") by close spelling;
* an optional **model** (:class:`assistant.semantic.MiniLMPicker`) for
  requests that never name the item ("I can't read the paper, where are my
  reading things").

The word list overrules the model on "found it / never mind", and when both
name different items the assistant asks which.

The same rule as the perception server applies here: when the words do not
decide, ask. A wrong item sends the person looking for the wrong thing.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

# Intent kinds.
FIND = "find"                    # look up these items
FIND_ALL = "find_all"            # "where is everything"
CONFIRM = "confirm"              # an item was named but no request was heard
CLARIFY = "clarify"              # the words fit more than one registered item
CANCEL = "cancel"                # "I found them", "never mind"
UNSUPPORTED = "unsupported"      # a search request for something not tracked
NOT_UNDERSTOOD = "not_understood"
NO_SEARCH = "no_search"

# Everyday English for each kind of item, keyed by the perception label.
# Multi-word phrases are matched as whole word sequences.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "glasses": ("glasses", "eyeglasses", "spectacles", "specs", "reading glasses", "eye glasses"),
    "keys": ("keys", "key", "keyring", "key ring", "house keys", "door keys", "car keys"),
    "phone": ("phone", "phones", "mobile", "cellphone", "cell phone", "smartphone", "telephone",
              "iphone", "mobile phone"),
    "remote": ("remote", "remote control", "remotes", "clicker", "tv remote", "controller", "zapper"),
    "wallet": ("wallet", "purse", "billfold", "bill fold", "money clip"),
}

# Words that make a sentence a search request.
_FIND_CUES = (
    "where", "find", "lost", "lose", "losing", "misplaced", "missing", "looking for", "look for",
    "seen", "see my", "put my", "left my", "need my", "get my", "bring my", "help me",
    "locate", "gone", "can not find", "found",
)
_ALL_CUES = ("everything", "all my things", "all my stuff", "what can you see", "all of my things")
_CANCEL_CUES = ("found", "got it", "got them", "never mind", "nevermind", "forget it", "no need",
                "it is ok", "it is okay", "it is fine")
_NEGATIONS = {"not", "never", "no", "cannot"}
_FOUND_QUESTIONS = ("have you found", "have we found", "have they found", "has anyone found",
                    "has anybody found", "has someone found", "has somebody found")
# Words left out when matching a display name ("your reading glasses").
_FILLER = {"my", "your", "the", "a", "an", "of", "our", "his", "her"}

_CONTRACTIONS = {
    "can't": "can not", "cant": "can not", "cannot": "can not", "won't": "will not",
    "don't": "do not", "dont": "do not", "didn't": "did not", "haven't": "have not",
    "havent": "have not", "hasn't": "has not", "isn't": "is not", "aren't": "are not",
    "where's": "where is", "wheres": "where is", "what's": "what is", "it's": "it is",
    "i've": "i have", "i'm": "i am",
}

FUZZY_CUTOFF = 0.88
"""How close a misspelt word must be to a synonym. 'glases' (0.92) and 'walet'
(0.91) pass; 'glass' (0.83) does not, because a drinking glass is not glasses."""


@dataclass(frozen=True)
class Intent:
    kind: str
    item_ids: tuple[str, ...] = ()
    options: tuple[str, ...] = ()
    """For CLARIFY: the registered items the words could mean."""
    heard: str = ""
    labels: tuple[str, ...] = field(default=())
    """The kinds of item named, whether or not one is registered."""
    source: str = "words"
    """What decided the item: ``words``, ``model`` or ``both``."""


def normalise(text: str) -> list[str]:
    text = text.lower().replace("\u2019", "'")
    for short, full in _CONTRACTIONS.items():
        text = re.sub(rf"\b{re.escape(short)}\b", full, text)
    text = re.sub(r"[^a-z0-9' ]+", " ", text).replace("'", "")
    return text.split()


def _contains(tokens: list[str], phrase: str) -> list[int]:
    """Start positions of a phrase as a whole-word sequence."""
    words = phrase.split()
    n = len(words)
    return [i for i in range(len(tokens) - n + 1) if tokens[i:i + n] == words]


def _has_any(tokens: list[str], phrases) -> bool:
    return any(_contains(tokens, phrase) for phrase in phrases)


def _labels_named(tokens: list[str]) -> list[str]:
    """Which kinds of item the sentence names, in order of first mention."""
    found: dict[str, int] = {}
    for label, phrases in SYNONYMS.items():
        positions = [p for phrase in phrases for p in _contains(tokens, phrase)]
        if positions:
            found[label] = min(positions)
    vocabulary = {word: label for label, phrases in SYNONYMS.items()
                  for phrase in phrases for word in [phrase] if " " not in phrase}
    for index, token in enumerate(tokens):
        if len(token) < 4 or token in vocabulary:
            continue
        close = difflib.get_close_matches(token, list(vocabulary), n=1, cutoff=FUZZY_CUTOFF)
        if close:
            label = vocabulary[close[0]]
            found.setdefault(label, index)
    return sorted(found, key=found.get)


def _is_cancel(tokens: list[str]) -> bool:
    for cue in _CANCEL_CUES:
        for start in _contains(tokens, cue):
            if cue == "found" and _has_any(tokens[max(0, start - 2):start + 1], _FOUND_QUESTIONS):
                continue
            before = set(tokens[max(0, start - 3):start])
            if not before & _NEGATIONS:
                return True
    return False


def _terms(item):
    label = item["label"]
    name = " ".join(w for w in normalise(item.get("display_name") or "") if w not in _FILLER)
    return tuple(term for term in (*SYNONYMS.get(label, ()), label.replace("_", " "), name,
                                    *_aliases(item)) if term)


def _aliases(item):
    for alias in item.get("aliases", ()):
        phrase = " ".join(w for w in normalise(alias) if w not in _FILLER)
        if phrase:
            yield phrase


def _item_labels(tokens, items):
    labels = _labels_named(tokens)
    for item in items:
        if item["label"] not in labels and _has_any(tokens, _terms(item)):
            labels.append(item["label"])
    return labels


def _clause_targets(tokens, items):
    """Compare mentions at item level when a label covers several items."""
    targets = {}
    for label in _item_labels(tokens, items):
        candidates = [item for item in items if item["label"] == label]
        if len(candidates) > 1:
            candidates = _narrow_by_name(tokens, candidates)
        targets[label] = {item["item_id"] for item in candidates} or {None}
    return targets


def _search_clause(text, items):
    tokens = normalise(text)
    # Keep the boundary between a request and a report of a found item.
    # Speech transcripts can omit punctuation between the two clauses.
    if "found" in tokens:
        parts = re.split(r"[.!?;,]+|(?:\b(?:and|but)\s+)?(?=\bi\s+(?:have\s+)?found\b|\bwhere\b)",
                         text, flags=re.IGNORECASE)
        clauses = [normalise(part) for part in parts]
        reports = [clause for clause in clauses if "found" in clause and _is_cancel(clause)]
        if reports:
            remaining = [word for clause in clauses if clause not in reports for word in clause]
            # A report about the requested item, or an unnamed "I found it",
            # still cancels. Only drop reports about separately named items.
            requested = _clause_targets(remaining, items)
            reported = [_clause_targets(report, items) for report in reports]
            if (requested and _has_any(remaining, _FIND_CUES) and all(reported)
                    and all(not choices <= report.get(label, set())
                            for label, choices in requested.items() for report in reported)):
                tokens = remaining

    # A resolved search can be followed by a new, different request.
    for conjunction in ("but", "instead"):
        if conjunction in tokens:
            tail = tokens[tokens.index(conjunction)+1:]
            if _has_any(tail, _FIND_CUES) and _labels_named(tail):
                tokens = tail
    for j, token in enumerate(tokens):
        if token == "not" and _labels_named(tokens[:j]) and _labels_named(tokens[j+1:]):
            return tokens[:j]
    return tokens


def _described_item(tokens):
    """Resolve function descriptions only when the request leaves the noun open."""
    reading = ("reading things", "things i read with", "things i wear to read")
    lock = ("thing i unlock", "things i unlock", "thing that unlocks",
            "thing for the lock", "metal tag")
    calls = ("need to ring", "need to call", "use to ring", "use to call")
    guesses = set()
    if _has_any(tokens, reading):
        guesses.add("glasses")
    if _has_any(tokens, lock) and _has_any(tokens, ("door", "lock", "shed", "get into")):
        guesses.add("keys")
    if _has_any(tokens, calls) and _has_any(tokens, ("leave it", "put it", "find it")):
        guesses.add("phone")
    return next(iter(guesses)) if len(guesses) == 1 else None


def resolve(text: str, items: list[dict], picker=None, *, conversational=False) -> Intent:
    """Map a sentence onto the registered items.

    ``items`` is ``ItemStore.items()``: dicts with ``item_id``, ``label`` and
    ``display_name``. ``picker``, if given, has ``pick(text) -> label | None``.
    """
    tokens = _search_clause(text, items)
    if not tokens or tokens in (["hmm"], ["um"], ["uh"]):
        return Intent(NOT_UNDERSTOOD, heard=text)

    if tokens[0] == "no" and _has_any(tokens[1:], _FIND_CUES):
        tokens = tokens[1:]
    if (_is_cancel(tokens) or tokens[0] == "stop" or "cancel" in tokens
            or tokens[0] == "no"
            or (tokens[0] == "not" and tokens[1:2] != ["sure"])
            or _has_any(tokens, ("do not find", "do not search", "do not look", "do not need",
                                 "do not want", "stop looking", "never mind"))):
        return Intent(CANCEL, heard=text)
    if _has_any(tokens, ("i know where", "do not worry", "no longer looking", "was looking for",
                         "used to have", "already have", "will phone", "will ring", "is charging")):
        return Intent(NO_SEARCH, heard=text)
    phrase = " ".join(tokens)
    if phrase in _ALL_CUES or any(phrase.endswith(" "+cue) for cue in _ALL_CUES
                                  if _has_any(tokens, _FIND_CUES)):
        return Intent(FIND_ALL, item_ids=tuple(item["item_id"] for item in items), heard=text)

    labels = _item_labels(tokens, items)
    personal = [item for item in items if _has_any(tokens, _aliases(item))]
    asking = _has_any(tokens, _FIND_CUES)
    bare = " ".join(w for w in tokens if w not in _FILLER | {"please"})
    named = any(bare in _terms(item) for item in items)
    need = _has_any(tokens, ("i need", "i want", "i can not", "i have lost", "help me",
                             "i have misplaced", "looking for", "too loud", "too small"))
    if not asking and not named and not need:
        if not labels or len(tokens) <= 3 or (conversational and picker is not None):
            return Intent(NO_SEARCH, heard=text)
    if not labels and _has_any(tokens, ("umbrella", "slippers", "glass of water", "pills",
                                          "medication", "walking stick", "cup of tea")):
        return Intent(UNSUPPORTED, heard=text)
    if not labels and not (asking or need):
        return Intent(NO_SEARCH, heard=text)
    # Neither names nor coordinates from the database enter a language model.
    if personal:
        choices = [item["item_id"] for item in personal]
        if len(choices) > 1:
            return Intent(CLARIFY, options=tuple(choices), heard=text)
        if len(labels) == 1:
            return Intent(FIND if asking or named else CONFIRM,
                          item_ids=tuple(choices), heard=text, labels=tuple(labels))
    if picker is not None and hasattr(picker, "classify"):
        decision = picker.classify(phrase)
        if decision.kind == "no_search":
            return Intent(NO_SEARCH, heard=text, source="model")
        if decision.kind == "unsupported" and not labels:
            return Intent(UNSUPPORTED, heard=text, source="model")
        if decision.kind != "search" and not labels:
            return Intent(NOT_UNDERSTOOD, heard=text, source="model")
        model_label = decision.label
    else:
        model_label = picker.pick(phrase) if picker is not None else None

    if not labels:
        if model_label is None and asking and picker is not None and not hasattr(picker, "classify"):
            model_label = _described_item(tokens)
            if model_label is not None:
                return _by_label(model_label, tokens, items, text, source="description")
        if model_label is not None:
            return _by_label(model_label, tokens, items, text, source="model")
        return Intent(UNSUPPORTED if asking else NOT_UNDERSTOOD, heard=text)

    if asking and model_label is not None and len(labels) == 1 and model_label != labels[0]:
        # The words name one item, the model hears another: ask, don't pick.
        options = [item["item_id"] for item in items if item["label"] in (labels[0], model_label)]
        if len(options) > 1:
            return Intent(CLARIFY, options=tuple(options), heard=text, labels=tuple(labels))

    chosen: list[str] = []
    for label in labels:
        candidates = [item for item in items if item["label"] == label]
        if not candidates:
            continue
        if len(candidates) > 1:
            candidates = _narrow_by_name(tokens, candidates)
        if len(candidates) > 1:
            return Intent(CLARIFY, options=tuple(item["item_id"] for item in candidates),
                          heard=text, labels=tuple(labels))
        chosen.append(candidates[0]["item_id"])

    if not chosen:
        return Intent(UNSUPPORTED, heard=text, labels=tuple(labels))
    # A sentence that names an item without asking for it ("call me on the
    # phone") is not a search. A bare item name ("glasses?") is.
    if not asking and not named:
        return Intent(CONFIRM, item_ids=tuple(chosen), heard=text, labels=tuple(labels))
    source = "both" if model_label is not None and labels == [model_label] else "words"
    return Intent(FIND, item_ids=tuple(chosen), heard=text, labels=tuple(labels), source=source)


def _by_label(label: str, tokens: list[str], items: list[dict], text: str, source: str) -> Intent:
    candidates = [item for item in items if item["label"] == label]
    if not candidates:
        return Intent(UNSUPPORTED, heard=text, labels=(label,))
    if len(candidates) > 1:
        candidates = _narrow_by_name(tokens, candidates)
    if len(candidates) > 1:
        return Intent(CLARIFY, options=tuple(item["item_id"] for item in candidates),
                      heard=text, labels=(label,))
    return Intent(FIND, item_ids=(candidates[0]["item_id"],), heard=text, labels=(label,), source=source)


def _narrow_by_name(tokens: list[str], candidates: list[dict]) -> list[dict]:
    """Two pairs of glasses: keep the ones whose display name the sentence uses."""
    said = set(tokens)
    scored = []
    for item in candidates:
        words = set(normalise(item.get("display_name") or "")) - _FILLER
        words -= set(SYNONYMS.get(item["label"], ()))
        scored.append((len(words & said), item))
    best = max(score for score, _ in scored)
    if best == 0:
        return candidates
    return [item for score, item in scored if score == best]
