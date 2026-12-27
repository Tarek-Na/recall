"""Local synthesis and round-trip intelligibility checks. Temporary audio only."""
import json
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
import wave

from assistant.speech import Listener, speak

SENTENCES = (
    "I can see your reading glasses now, on the dining table.",
    "Are you looking for your door keys?",
    "I last saw your phone on the kitchen counter, about ten minutes ago.",
    "I don't know where to find your wallet.",
    "The TV remote should be around here, on the coffee table.",
    "I can see a phone on the sideboard, but I can't tell whose.",
)


def words(text):
    return re.findall("[a-z0-9']+", text.lower().replace("10", "ten").replace("’", "'"))


def edits(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a):
        next_row = [i+1]
        for j, y in enumerate(b):
            next_row.append(min(row[j+1]+1, next_row[-1]+1, row[j]+int(x!=y)))
        row = next_row
    return row[-1]


def main():
    results = {}
    with Listener() as listener, TemporaryDirectory() as directory:
        for engine, voice, rate in [("windows", "Microsoft David Desktop", 1.),
                                    ("windows", "Microsoft Zira Desktop", 1.),
                                    ("piper", None, 1.), ("piper", None, .9)]:
            rows = []
            for index, text in enumerate(SENTENCES):
                path = Path(directory) / f"reply-{index}.wav"
                start = perf_counter()
                speak(text, path, voice=voice, engine=engine, rate=rate)
                elapsed = perf_counter() - start
                with wave.open(str(path)) as f:
                    duration = f.getnframes()/f.getframerate()
                heard = listener.listen(path)
                rows.append(dict(input=text, heard=heard, seconds=elapsed, duration=duration,
                                 errors=edits(words(text),words(heard)), words=len(words(text))))
            key = f"{voice or 'Piper Lessac'} x{rate}"
            stats = dict(median_generation_s=median(x["seconds"] for x in rows),
                         errors=sum(x["errors"] for x in rows), words=sum(x["words"] for x in rows),
                         words_per_minute=60*sum(x["words"] for x in rows)/sum(x["duration"] for x in rows))
            print(key, stats, flush=True)
            results[key] = dict(**stats, samples=rows)
    Path("results/voice_output.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
