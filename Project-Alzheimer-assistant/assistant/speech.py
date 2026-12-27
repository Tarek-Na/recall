"""Local speech adapters. No microphone access unless explicitly requested."""
import json
import os
from pathlib import Path
import subprocess
import sys

_workspace = Path(__file__).resolve().parents[2]
_isolated = _workspace / ".venv-speech" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
SPEECH_PYTHON = str(_isolated) if _isolated.is_file() else sys.executable
PIPER_DIR = Path(__file__).resolve().parents[1] / "models/vits-piper-en_US-lessac-medium"


def speak(text, output=None, voice=None, *, engine="windows", rate=1., python=SPEECH_PYTHON):
    """Render a local voice to a file or the speaker."""
    if engine == "piper":
        command = [str(python), str(Path(__file__).with_name("neural_voice.py")),
                   str(voice or PIPER_DIR), "--rate", str(rate)]
        if output:
            command.extend(["--output", str(output)])
        subprocess.run(command, input=text.encode("utf-8"), check=True, timeout=90)
        return
    if engine != "windows" or not .65 <= rate <= 1.4:
        raise ValueError("Invalid voice engine or speaking rate")
    script = """
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $speaker.Rate = [int]$env:RECALL_RATE
    if ($env:RECALL_VOICE) { $speaker.SelectVoice($env:RECALL_VOICE) }
    if ($env:RECALL_WAV) { $speaker.SetOutputToWaveFile($env:RECALL_WAV) }
    $speaker.Speak([Console]::In.ReadToEnd())
} finally { $speaker.Dispose() }
"""
    env = dict(os.environ, RECALL_WAV=str(output or ""), RECALL_VOICE=voice or "",
               RECALL_RATE=str(round((rate - 1.) * 10)))
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                   input=text.encode("utf-8"), check=True, env=env, timeout=60)


class Listener:
    """Keep one local model loaded even when speech uses a separate Python."""
    def __init__(self, model="base", python=SPEECH_PYTHON):
        self.process = subprocess.Popen(
            [str(python), "-B", "-u", str(Path(__file__).resolve()), str(model)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            env=dict(os.environ, HF_HUB_OFFLINE="1"))
        if self.process.stdout.readline().strip() != "ready":
            self.__exit__()
            raise RuntimeError("Speech unavailable. Check the speech Python and local model.")

    def listen(self, wav=None):
        """Read one file, or capture four seconds after the user presses Enter."""
        if wav is not None:
            path = Path(wav)
            if not path.is_file():
                raise ValueError("Expected a local audio file")
            wav = path.resolve()
        self.process.stdin.write(json.dumps(str(wav) if wav is not None else None) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Speech worker stopped. Check the interpreter and cached model.")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["text"]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        p = self.process
        try:
            p.stdin.close()
            p.wait(timeout=5)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            p.kill()
            p.wait()
        finally:
            p.stdout.close()


def worker(model_name):
    import numpy as np
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio

    model = WhisperModel(model_name, device="cpu", compute_type="int8",
                         cpu_threads=2, local_files_only=True)
    print("ready", flush=True)
    for line in sys.stdin:
        try:
            path = json.loads(line)
            if path is None:
                import sounddevice as sd
                audio = sd.rec(4 * 16000, samplerate=16000, channels=1,
                               dtype="float32", blocking=True).ravel()
            else:
                with open(path, "rb") as local_audio:
                    audio = decode_audio(local_audio, sampling_rate=16000)
            if not len(audio) or not np.all(np.isfinite(audio)) or np.max(np.abs(audio)) < .001:
                text = ""
            else:
                segments, _ = model.transcribe(audio, language="en", beam_size=1,
                                              vad_filter=True, condition_on_previous_text=False)
                text = " ".join(s.text.strip() for s in segments if s.no_speech_prob < .6)
            print(json.dumps({"text": text}), flush=True)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}), flush=True)


if __name__ == "__main__":
    worker(sys.argv[1])
