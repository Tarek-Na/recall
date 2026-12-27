"""Replay the same previously synthesized sentences without recording a person."""
from collections import Counter
import json
from pathlib import Path

from assistant.assistant import Assistant
from assistant.dialogue import Dialogue
from assistant.semantic import MiniLMPicker
from perception.storage import ItemStore
from .phrases import LABELS


def grade(records, assistant, field):
    counts = Counter()
    errors = []
    for row in records:
        chat = Dialogue(assistant, confirm_all=True)
        response = chat.handle(row[field])
        assert not response.area
        intent = response.intent
        candidate = intent.item_ids[0] if intent.kind == "confirm" and len(intent.item_ids) == 1 else None
        expected = row["expected"]
        if candidate == expected:
            counts["right" if candidate else "correct_abstention"] += 1
        else:
            counts["wrong" if candidate else "missed"] += 1
            errors.append([row[field], expected, candidate])
    return dict(counts=dict(counts), errors=errors)


def main():
    cases = json.loads(Path("results/local_voice.json").read_text())["records"]
    with ItemStore() as db:
        for label in LABELS:
            db.register_item(label, label, "your " + label)
        report = {}
        for name, picker in [("words", None), ("words_minilm", MiniLMPicker())]:
            assistant = Assistant(db, picker=picker)
            for field in ("phrase", "heard"):
                key = name + "_" + field
                report[key] = grade(cases, assistant, field)
                print(key, report[key]["counts"])
    Path("results/route_replay.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
