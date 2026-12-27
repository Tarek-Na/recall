"""Local Piper VITS synthesis in the isolated speech interpreter."""
from pathlib import Path
import argparse
import sys
import wave

import numpy as np


class Voice:
    def __init__(self, folder):
        import sherpa_onnx as sherpa
        folder = Path(folder)
        files = list(folder.glob("*.onnx"))
        if len(files) != 1:
            raise ValueError("Expected one Piper ONNX model in the selected voice folder")
        vits = sherpa.OfflineTtsVitsModelConfig(
            model=str(files[0]), tokens=str(folder/"tokens.txt"),
            data_dir=str(folder/"espeak-ng-data"), noise_scale=.5, noise_scale_w=.5)
        config = sherpa.OfflineTtsConfig(model=sherpa.OfflineTtsModelConfig(
            vits=vits, num_threads=2, provider="cpu"))
        if not config.validate():
            raise ValueError("Missing local voice files")
        self.tts = sherpa.OfflineTts(config)

    def generate(self, text, rate=1., output=None):
        if not .65 <= rate <= 1.4 or not text.strip():
            raise ValueError("Provide text and a speaking rate from 0.65 to 1.4")
        audio = self.tts.generate(text, sid=0, speed=rate)
        wave_data = np.asarray(audio.samples, dtype=np.float32)
        if not wave_data.size or not np.isfinite(wave_data).all() or abs(wave_data).max() < .001:
            raise ValueError("No usable speech generated")
        if output:
            with wave.open(str(output), "wb") as file:
                file.setparams((1, 2, audio.sample_rate, 0, "NONE", "uncompressed"))
                file.writeframes((np.clip(wave_data, -1., 1.) * 32767).astype("<i2").tobytes())
        else:
            import sounddevice as sd
            sd.play(wave_data, samplerate=audio.sample_rate, blocking=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--output")
    parser.add_argument("--rate", type=float, default=1.)
    args = parser.parse_args()
    Voice(args.folder).generate(sys.stdin.buffer.read().decode("utf8"), args.rate, args.output)
