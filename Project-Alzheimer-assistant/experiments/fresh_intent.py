"""Additional text cases. Keep separate from the synthetic transcript replay."""
import json
from pathlib import Path

from assistant.assistant import Assistant
from assistant.semantic import MiniLMPicker
from perception.storage import ItemStore
from .phrases import LABELS
from .route_replay import grade


CASES = [
    ("Where did I put the things I read with?", "glasses"),
    ("Where are my spectacles? I have something to read.", "glasses"),
    ("I need my eyewear. Can you find it?", "glasses"),
    ("Where's the thing that unlocks the back door?", "keys"),
    ("Could you help me find the car key?", "keys"),
    ("What did I do with the little thing for the front door lock?", "keys"),
    ("I need to call my sister. Where did I put it?", "phone"),
    ("Where did I leave my mobile?", "phone"),
    ("Could you locate my smartphone?", "phone"),
    ("Have you seen the zapper anywhere?", "remote"),
    ("Where did I put the clicker for the TV?", "remote"),
    ("I misplaced the remote control again.", "remote"),
    ("Where's my little bill fold?", "wallet"),
    ("Have you seen my purse today?", "wallet"),
    ("I misplaced my wallet after lunch.", "wallet"),
    ("The phone is ringing in the kitchen.", None),
    ("My keys are on the hook.", None),
    ("Please change the channel.", None),
    ("My sister will ring in ten minutes.", None),
    ("Have you seen my walking stick?", None),
    ("Where did I leave my umbrella?", None),
    ("I found my glasses in the drawer.", None),
    ("How long have I had this remote?", None),
    ("I already have the thing for the lock.", None),
    ("My phone is charging now.", None),
    ("Don't look for my wallet.", None),
    ("I know where I left the glasses.", None),
    ("The back door is unlocked.", None),
    ("Yesterday I was looking for my purse.", None),
    ("I need help finding my reading lamp.", None),
]


def main():
    records = [{"phrase": phrase, "expected": label} for phrase, label in CASES]
    with ItemStore() as db:
        for label in LABELS:
            db.register_item(label, label)
        report = grade(records, Assistant(db, picker=MiniLMPicker()), "phrase")
    report["cases"] = records
    Path("results/fresh_intent.json").write_text(json.dumps(report, indent=2))
    print(report["counts"])
    print(report["errors"])


if __name__ == "__main__":
    main()
