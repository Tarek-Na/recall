"""Ask the assistant a question in text.

    python -m assistant --db ../Project-Alzheimer/data/items.sqlite "where are my glasses"
    python -m assistant --db ../Project-Alzheimer/data/items.sqlite        # type questions, empty line quits

The database is opened read-only. Nothing leaves this machine.
"""

from __future__ import annotations

import argparse

from perception.storage.store import ItemStore

from .area import DEFAULT_RADIUS_M, AreaPolicy
from .assistant import Assistant
from .semantic import DEFAULT_MODEL_DIR
from .dialogue import Dialogue
from .speech import Listener, SPEECH_PYTHON, speak


def _show(response) -> None:
    print(response.text)
    if response.area is not None:
        a = response.area
        print(f"  [robot goal] near ({a.centre_xy[0]:.2f}, {a.centre_xy[1]:.2f}) m, "
              f"within {a.radius_m:.2f} m, on {a.surface_name}, {a.age_seconds:.0f} s old")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", required=True, help="the perception server's item database")
    parser.add_argument("--radius", type=float, default=DEFAULT_RADIUS_M, help="search radius in metres")
    parser.add_argument("--no-model", action="store_true", help="word list only, no MiniLM")
    parser.add_argument("--qwen", metavar="FOLDER", help="complete local Qwen Instruct model")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--wav", nargs="+", help="local speech files in turn order")
    inputs.add_argument("--mic", action="store_true", help="press Enter for each four-second recording")
    parser.add_argument("--speak", action="store_true", help="read replies aloud")
    parser.add_argument("--tts", choices=["windows", "piper"], default="windows")
    parser.add_argument("--rate", type=float, default=1.)
    parser.add_argument("--speech-python", default=SPEECH_PYTHON)
    parser.add_argument("--whisper", default="base", help="cached model name or local directory")
    parser.add_argument("question", nargs="*")
    args = parser.parse_args(argv)

    with ItemStore(args.db, read_only=True) as store:
        picker = None
        if args.qwen:
            if args.no_model:
                parser.error("--no-model and --qwen cannot be used together")
            from .language import QwenRouter
            try:
                picker = QwenRouter(args.qwen)
            except (ValueError, OSError) as error:
                parser.error(str(error))
        elif not args.no_model and DEFAULT_MODEL_DIR.is_dir():
            from .semantic import MiniLMPicker
            picker = MiniLMPicker()
        assistant = Dialogue(Assistant(store, AreaPolicy(radius_m=args.radius), picker=picker),
                             confirm_all=bool(args.wav or args.mic))

        def answer(text):
            response = assistant.handle(text)
            _show(response)
            if args.speak:
                speak(response.text, engine=args.tts, rate=args.rate, python=args.speech_python)

        if args.wav or args.mic:
            with Listener(args.whisper, args.speech_python) as listener:
                if args.wav:
                    for path in args.wav:
                        answer(listener.listen(path))
                else:
                    while input("Enter to record 4 seconds, q to exit > ").strip().lower() != "q":
                        answer(listener.listen())
            return
        if args.question:
            answer(" ".join(args.question))
            return
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if not line:
                break
            answer(line)


if __name__ == "__main__":
    main()
