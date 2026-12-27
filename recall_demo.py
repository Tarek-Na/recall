"""Hardware-free Recall session with a real SQLite writer, reader and rover."""
import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
for project in ("Project-Alzheimer", "Project-Alzheimer-assistant", "Project-Alzheimer-rover"):
    sys.path.insert(0, str(ROOT / project))

from assistant.assistant import Assistant
from assistant.dialogue import Dialogue
from assistant.intent import normalise
from assistant.speech import Listener, SPEECH_PYTHON, speak
from perception.clock import ManualClock
from perception.config import RoomConfig
from perception.detection import MockDetector, SceneObject
from perception.runtime import PerceptionPipeline
from perception.simulation import default_room
from perception.storage import ItemStore
from rover import Mission, load_room
from rover.world import DEFAULT_ROOM_FILE


class Session:
    def __init__(self, writer, reader, clock, *, picker=None, voice=False):
        cfg = RoomConfig.load(DEFAULT_ROOM_FILE)
        self.clock = clock
        rng = np.random.default_rng(42)
        embedding = rng.normal(size=128)
        embedding /= np.linalg.norm(embedding)
        room = default_room()
        objects = [
            SceneObject("pair", "glasses", room.point_on("dining_table", .4, .5),
                        size_m=.14, embedding=embedding),
            SceneObject("remote", "remote", room.point_on("coffee_table", .5, .5), size_m=.16),
            SceneObject("unknown", "phone", room.point_on("kitchen_counter", .5, .5), size_m=.15),
        ]
        detector = MockDetector(cameras=cfg.cameras, objects=objects, rng=rng)
        self.pipeline = PerceptionPipeline.from_config(cfg, detector, writer)
        self.pipeline.tracker.register_item("glasses_reading", "glasses", embedding)
        self.frames = {name: np.zeros((cam.intrinsics.height, cam.intrinsics.width, 3), np.uint8)
                       for name, cam in cfg.cameras.items()}
        self.chat = Dialogue(Assistant(reader, picker=picker), confirm_all=voice)
        self.mission = Mission(load_room(), now=clock.now)
        self.xy = (3.2, 2.4)
        self.observe()

    def observe(self, sweeps=10):
        for _ in range(sweeps):
            report = self.pipeline.step(self.frames, self.clock.now())
            if report.cameras_skipped:
                raise RuntimeError(report.cameras_skipped)
            self.clock.advance(1.)

    def ask(self, text, person=None, *, on_reply=None, keep_going=None):
        response = self.chat.handle(text)
        if on_reply is not None:
            on_reply(response)
        if response.area is None:
            return response, None
        result = self.mission.run(response.area, self.xy, person=person, keep_going=keep_going)
        if result.trajectory:
            self.xy = tuple(result.trajectory[-1][1:])
            self.clock.advance(result.duration_s)
        return response, result


@contextmanager
def simulated_home(**options):
    clock = ManualClock(1_800_000_000.)
    with TemporaryDirectory() as folder:
        path = str(Path(folder) / "demo.sqlite")
        with ItemStore(path, clock=clock) as writer:
            with ItemStore(path, clock=clock, read_only=True) as reader:
                yield Session(writer, reader, clock, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--semantic", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--mic", action="store_true", help="press Enter to record a four-second turn")
    source.add_argument("--wav", nargs="+", type=Path, help="local recorded requests in turn order")
    parser.add_argument("--interrupt-wav", type=Path, help="recorded utterance delivered during the first trip")
    parser.add_argument("--interrupt-at", type=float, default=2., help="trip time for interrupt playback")
    parser.add_argument("--speak", action="store_true", help="read replies aloud on Windows")
    parser.add_argument("--tts", choices=["windows", "piper"], default="windows")
    parser.add_argument("--rate", type=float, default=1.)
    parser.add_argument("--speech-python", default=SPEECH_PYTHON)
    parser.add_argument("--whisper", default="base")
    args = parser.parse_args()
    if args.interrupt_wav and (not args.wav or not np.isfinite(args.interrupt_at) or args.interrupt_at <= 0):
        parser.error("--interrupt-wav requires --wav and a positive finite --interrupt-at")
    if args.interrupt_wav and not args.interrupt_wav.is_file():
        parser.error("--interrupt-wav must point to a local audio file")
    picker = None
    if args.semantic:
        from assistant.semantic import MiniLMPicker
        picker = MiniLMPicker()
    voice_input = args.mic or bool(args.wav)
    speech = Listener(args.whisper, args.speech_python) if voice_input else nullcontext()
    with speech as listener, simulated_home(picker=picker, voice=voice_input) as home:
        interruption_used = False
        step_deadline = 0.

        def keep_going(elapsed):
            nonlocal interruption_used, step_deadline
            if args.mic and sys.platform == "win32":
                import msvcrt
                now = time.monotonic()
                if elapsed == 0:
                    print("Trip started. Press Enter to speak a stop command.")
                    step_deadline = now
                time.sleep(max(0., step_deadline - now))
                step_deadline = time.monotonic() + home.mission.config.dt_s
                if not msvcrt.kbhit() or msvcrt.getwch() != "\r":
                    return True
                print("Paused for a four-second voice command.")
                heard = listener.listen()
                print("Trip interruption:", heard)
                return not is_trip_cancel(heard)
            if interruption_used or not args.interrupt_wav or elapsed < args.interrupt_at:
                return True
            interruption_used = True
            heard = listener.listen(args.interrupt_wav)
            print(f"Trip interruption at {elapsed:.1f} s: {heard}")
            return not is_trip_cancel(heard)

        def reply(answer):
            print("Recall:", answer.text)
            if args.speak:
                speak(answer.text, engine=args.tts, rate=args.rate, python=args.speech_python)

        def ask(text):
            print("You:", text)
            _, mission = home.ask(text, on_reply=reply, keep_going=keep_going)
            if mission:
                print("Simulated rover:", mission.status, mission.phrase or mission.reason)
                if args.speak and mission.phrase:
                    speak(mission.phrase, engine=args.tts, rate=args.rate, python=args.speech_python)
                elif args.speak and mission.status == "cancelled":
                    speak("I stopped.", engine=args.tts, rate=args.rate, python=args.speech_python)
        if args.wav:
            for path in args.wav:
                ask(listener.listen(path))
        elif listener:
            while input("Enter to record 4 seconds, q to exit > ").strip().lower() != "q":
                text = listener.listen()
                home.observe()
                ask(text)
        elif args.interactive:
            print("Simulation. /observe takes fresh frames, /wait skips 10 minutes. Empty line exits.")
            while line := input("> ").strip():
                if line == "/wait":
                    home.clock.advance(600)
                elif line == "/observe":
                    home.observe()
                else:
                    ask(line)
        else:
            ask("Where are my glasses?")
            home.observe()
            ask("Find my phone")
            ask("Where are my keys?")
            home.clock.advance(600)
            ask("Where are my glasses?")


def is_trip_cancel(text):
    """The in-motion command set is independent of item inference."""
    words = [word for word in normalise(text) if word != "please"]
    return " ".join(words) in {
        "stop", "stop now", "stop the rover", "cancel", "cancel the trip",
        "never mind", "no thanks", "wait", "wait here",
    }


if __name__ == "__main__":
    main()
