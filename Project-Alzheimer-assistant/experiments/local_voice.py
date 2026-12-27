"""Two Windows voices alternating across 100 previously written English sentences."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from assistant.assistant import Assistant
from assistant.dialogue import Dialogue
from assistant.semantic import MiniLMPicker
from assistant.speech import Listener, speak
from perception.storage import ItemStore
from .phrases import LABELS, PHRASES

VOICES = ("Microsoft David Desktop", "Microsoft Zira Desktop")


def outcome(asked, expected):
    if asked == expected:
        return "correct_suggestion" if expected else "correct_abstention"
    return "wrong_suggestion" if asked else "missed_request"


def main(python):
    records = []
    with TemporaryDirectory() as directory, ItemStore() as store, Listener(python=python) as listener:
        for label in LABELS:
            store.register_item(label, label, "your " + label)
        assistant = Assistant(store, picker=MiniLMPicker())
        for index, (phrase, expected, kind) in enumerate(PHRASES):
            path = Path(directory) / f"{index}.wav"
            voice = VOICES[index % 2]
            speak(phrase, path, voice)
            start = perf_counter()
            heard = listener.listen(path)
            seconds = perf_counter() - start
            result = Dialogue(assistant, confirm_all=True).handle(heard)
            if result.area:
                raise RuntimeError("Unexpected destination before confirmation")
            ids = result.intent.item_ids
            candidate = ids[0] if result.intent.kind == "confirm" and len(ids) == 1 else None
            records.append(dict(phrase=phrase, expected=expected, voice=voice, kind=kind, heard=heard,
                                seconds=seconds, candidate=candidate, outcome=outcome(candidate, expected)))
            if (index + 1) % 10 == 0:
                print(index+1, "of", len(PHRASES), flush=True)
    totals = dict(Counter(record["outcome"] for record in records))
    summary = dict(totals=totals, median_transcription_s=median(r["seconds"] for r in records))
    print(summary)
    Path("results/local_voice.json").write_text(json.dumps(dict(**summary, records=records), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech-python", required=True)
    main(parser.parse_args().speech_python)
