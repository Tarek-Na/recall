"""Offline synthetic speech -> confirmation -> simulated rover. No microphone."""
import argparse
from contextlib import nullcontext
import time
import wave
from tempfile import TemporaryDirectory
from pathlib import Path

from recall_demo import simulated_home
from assistant.speech import Listener, SPEECH_PYTHON, speak
from assistant.semantic import MiniLMPicker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech-python", default=SPEECH_PYTHON)
    parser.add_argument("--whisper", default="base")
    parser.add_argument("--voice", default=None)
    parser.add_argument("--tts", choices=("windows", "piper"), default="windows",
                        help="engine for assistant and rover replies")
    parser.add_argument("--output", type=Path, help="new directory to keep synthetic WAVs")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir()
    output = nullcontext(args.output) if args.output else TemporaryDirectory()
    with simulated_home(voice=True, picker=MiniLMPicker()) as home, output as directory, \
            Listener(args.whisper, args.speech_python) as listener:
        silence = Path(directory) / "silence.wav"
        with wave.open(str(silence), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "uncompressed"))
            wav.writeframes(bytes(32000))
        if listener.listen(silence):
            raise RuntimeError("Silent audio produced a transcript")
        turns = (
            ("I want to change the channel. Where is the thing for the TV?", "confirm", "remote_tv", None),
            ("Yes please.", "find", "remote_tv", "arrived"),
            ("My daughter will phone me later.", "no_search", None, None),
            ("Where are my keys?", "confirm", "keys_front_door", None),
            ("No thanks.", "cancel", None, None),
        )
        for index, (phrase, kind, item, status) in enumerate(turns, 1):
            path = Path(directory) / f"{index:02d}-user.wav"
            speak(phrase, path, args.voice)
            start = time.perf_counter()
            heard = listener.listen(path)
            print(f"{phrase} -> {heard!r} ({time.perf_counter() - start:.2f} s)")
            def reply(response):
                print("Assistant:", response.text)
                speak(response.text, Path(directory) / f"{index:02d}-assistant.wav",
                      engine=args.tts, python=args.speech_python)

            response, mission = home.ask(heard, on_reply=reply)
            expected_ids = (item,) if item else ()
            if (response.intent.kind, response.intent.item_ids) != (kind, expected_ids):
                raise RuntimeError(f"Unexpected intent for turn {index}: {response.intent}")
            if kind == "confirm" and item == "remote_tv" and response.intent.source != "model":
                raise RuntimeError("The indirect request did not exercise the semantic model")
            if status != (mission.status if mission else None):
                raise RuntimeError(f"Unexpected mission in turn {index}")
            if mission:
                print("Simulated rover:", mission.status, mission.phrase or mission.reason)
                if not mission.phrase or response.area.item_id != item:
                    raise RuntimeError("The rover arrived without the expected destination and line")
                speak(mission.phrase, Path(directory) / f"{index:02d}-rover.wav",
                      engine=args.tts, python=args.speech_python)


if __name__ == "__main__":
    main()
