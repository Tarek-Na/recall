"""What a real detector costs on this machine -- the deployment question.

Everything else measured in this project is geometry and could have been
computed on any hardware. This one cannot: it is a timing of actual forward
passes on the CPU of the machine the project is being developed on, which has
integrated graphics and no CUDA device.

It exists to answer one question that decides the architecture. Tiling runs the
detector once per tile instead of once per frame, and
``experiments/tiling_benefit.py`` measures what that buys: very little at 720p,
where DETR's own resize already upscales the frame, and a 1.3x recall gain at
2560 px, where the camera resolves more than the model consumes. Whether that
is affordable is not a matter of opinion, so here it is timed.

The thing that makes the answer come out favourably is what this system
watches. Household objects sit still for hours. A frame every few seconds is
ample, so several seconds of inference per frame is a real option in a way it
never would be for tracking people or vehicles -- which is precisely why
general-purpose detectors default to resizing.
"""

from __future__ import annotations

import os
import time

import numpy as np

from perception.detection.tiling import TiledDetector

FRAME_SIZE = (720, 1280)
"""The camera resolution assumed throughout this project."""

INPUT_SIZES_PX = (320, 480, 640, 800, 1080)
REPEATS = 3

# Kept small and local so this runs without a network. Which models are
# actually present is discovered at run time; missing ones are skipped and
# reported as such rather than silently omitted.
CANDIDATES = (
    ("hustvl/yolos-tiny", "YOLOS-tiny", "smallest useful COCO detector"),
    ("facebook/detr-resnet-50", "DETR-R50", "standard COCO baseline"),
)

# The open-vocabulary model is timed separately because it has no equivalent
# input-resolution knob -- OWL-ViT resizes to a fixed 768x768 whatever it is
# given -- so the sweep above does not apply to it. Checked as a local
# directory first: its weights had to be fetched with curl rather than through
# the hub client, which stalls on this connection.
OPEN_VOCAB_CANDIDATES = (
    ("models/owlvit-base-patch32", "OWL-ViT B/32"),
    ("google/owlvit-base-patch32", "OWL-ViT B/32"),
)


def _test_frame(rng) -> np.ndarray:
    """A frame with structure, so the timing is not measuring a trivial input.

    Content does not affect a transformer detector's runtime -- the compute is
    the same whatever the pixels -- but a constant image would be a poor
    advertisement for the measurement's seriousness.
    """
    frame = rng.integers(40, 90, (*FRAME_SIZE, 3), dtype=np.uint8)
    for _ in range(12):
        x, y = rng.integers(0, 1100), rng.integers(0, 600)
        w, h = rng.integers(20, 120), rng.integers(20, 120)
        frame[y:y + h, x:x + w] = rng.integers(120, 255, 3, dtype=np.uint8)
    return frame


def _is_available(model_name: str) -> bool:
    """Whether the model can be loaded from disk. Never triggers a download.

    Asks the question that matters -- does loading work offline -- rather than
    whether the local snapshot matches the full remote file list. These weights
    are fetched with ``allow_patterns`` to skip duplicate TensorFlow and Flax
    copies, so the snapshot is deliberately incomplete and a completeness check
    reports every model as missing.
    """
    try:
        from transformers import AutoConfig

        AutoConfig.from_pretrained(model_name, local_files_only=True)
        return True
    except Exception:
        return False


def _time_detector(detector, frame, repeats=REPEATS) -> float:
    """Median seconds per forward pass, after a warm-up."""
    detector.detect(frame, "cam_sw", 0.0)  # warm up lazy kernels and caches
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        detector.detect(frame, "cam_sw", 0.0)
        timings.append(time.perf_counter() - started)
    return float(np.median(timings))


def run() -> dict:
    # Strictly offline. Loading a cached model still asks the Hub whether a
    # newer revision exists, and on a slow link that turns a timing experiment
    # into a network test -- or hangs it outright. Nothing here should ever
    # download: what is on disk is exactly what is being measured.
    os.environ["HF_HUB_OFFLINE"] = "1"

    from perception.detection.huggingface import ClosedVocabularyDetector

    rng = np.random.default_rng(0)
    frame = _test_frame(rng)
    height, width = FRAME_SIZE

    models = []
    for model_name, short, why in CANDIDATES:
        if not _is_available(model_name):
            models.append({"model": short, "available": False, "why": why})
            continue

        detector = ClosedVocabularyDetector(model_name=model_name).load()
        by_size = []
        for size_px in INPUT_SIZES_PX:
            detector.input_size_px = size_px
            by_size.append(
                {"input_px": size_px, "seconds": _time_detector(detector, frame)}
            )

        # Timed for real rather than extrapolated from the table above. The
        # naive estimate -- per-pass cost at 640 px, times the number of tiles
        # -- is wrong and pessimistically so: those rows resize a 1280x720
        # frame to a 640 *short edge*, giving a 640x1138 input, while an actual
        # tile is 640x640 and roughly half the work.
        detector.input_size_px = 640
        tiled = TiledDetector(inner=detector, tile_px=640, overlap_px=192)
        passes = tiled.cost_multiplier(width, height)
        tiled_seconds = _time_detector(tiled, frame, repeats=2)

        models.append(
            {
                "model": short,
                "model_name": model_name,
                "available": True,
                "why": why,
                "by_input_size": by_size,
                "tiled_passes": passes,
                "tiled_seconds": tiled_seconds,
                "tiled_seconds_per_pass": tiled_seconds / passes,
            }
        )

    return {
        "frame_size": list(FRAME_SIZE),
        "repeats": REPEATS,
        "models": models,
        "open_vocabulary": _time_open_vocabulary(frame, width, height),
        "device": "cpu",
    }


def _time_open_vocabulary(frame, width, height) -> dict | None:
    """Time the text-prompted detector, if its weights are anywhere to hand."""
    import os

    from perception.detection.huggingface import OpenVocabularyDetector

    for path, short in OPEN_VOCAB_CANDIDATES:
        if not (os.path.isdir(path) or _is_available(path)):
            continue
        detector = OpenVocabularyDetector(
            model_name=path, local_files_only=True
        ).load()
        single = _time_detector(detector, frame)
        tiled = TiledDetector(inner=detector, tile_px=640, overlap_px=192)
        tiled_seconds = _time_detector(tiled, frame, repeats=1)
        return {
            "model": short,
            "model_name": path,
            "n_prompts": len(detector.prompts),
            "single_seconds": single,
            "tiled_passes": tiled.cost_multiplier(width, height),
            "tiled_seconds": tiled_seconds,
        }
    return None


def format_markdown(results: dict) -> str:
    lines = [
        "## Inference cost on this machine",
        "",
        "Measured on CPU -- this development machine has integrated graphics and",
        "no CUDA device, so these are the numbers a modest deployment would see.",
        f"Frame {results['frame_size'][1]}x{results['frame_size'][0]}, median of "
        f"{results['repeats']} passes after a warm-up.",
        "",
        "**Run these on an otherwise idle machine.** An earlier set of figures",
        "was taken while a large download was running and came out close to",
        "twice as slow across the board. Nothing about the conclusions changed,",
        "but the absolute numbers did, and a timing measured under load is not",
        "worth reporting.",
        "",
    ]

    available = [m for m in results["models"] if m.get("available")]
    missing = [m for m in results["models"] if not m.get("available")]

    if not available:
        lines += [
            "No detector weights were present when this ran, so there is nothing",
            "to report. Fetch a model and re-run `python -m experiments.run_all`.",
            "",
        ]
        return "\n".join(lines)

    header = " | ".join(f"{r['input_px']} px" for r in available[0]["by_input_size"])
    lines += [
        f"| Model | {header} |",
        "|---" * (len(available[0]["by_input_size"]) + 1) + "|",
    ]
    for model in available:
        cells = " | ".join(
            f"{r['seconds'] * 1000:.0f} ms" for r in model["by_input_size"]
        )
        lines.append(f"| {model['model']} | {cells} |")

    lines += [
        "",
        "Cost grows with input resolution roughly as the pixel count, which is",
        "the trade the detectability section priced in recall: a detector run at",
        "320 px is quick and half-blind to these objects.",
        "",
        "### Tiled at native resolution",
        "",
        "Timed for real, not extrapolated from the table above.",
        "",
        "| Model | Passes per frame | Per pass | Seconds per frame | Four cameras |",
        "|---|---|---|---|---|",
    ]
    for model in available:
        lines.append(
            f"| {model['model']} | {model['tiled_passes']:.0f} | "
            f"{model['tiled_seconds_per_pass'] * 1000:.0f} ms | "
            f"{model['tiled_seconds']:.1f} s | "
            f"{model['tiled_seconds'] * 4:.0f} s |"
        )

    best = min(available, key=lambda m: m["tiled_seconds"])
    sweep = best["tiled_seconds"] * 4
    lines += [
        "",
        f"A full tiled sweep of one frame costs {best['tiled_seconds']:.1f} s with "
        f"{best['model']} on a CPU with no",
        f"accelerator at all, so covering four cameras takes about {sweep:.0f} s.",
        "",
        "That is a real cost and it rules some things out: this cannot run once a",
        "second, and it cannot follow a person across a room. What it can do is",
        "the job actually being asked of it. A pair of glasses left on a table is",
        f"still there a minute later, so sweeping the room every {max(60, int(sweep * 1.5)):d} s",
        "misses nothing that matters -- and the tracking section's own figures",
        "say the same thing from the other side, since an object has to be",
        "absent for several frames before absence is believable anyway.",
        "",
        "The comparison worth drawing is with the alternative. A single resized",
        f"pass at {INPUT_SIZES_PX[0]} px is about "
        f"{best['tiled_seconds'] / best['by_input_size'][0]['seconds']:.0f}x cheaper than the tiled "
        "sweep, and would,",
        "by the detectability figures, miss most of the objects this system",
        "exists to find. Spending the time is what buys the recall.",
        "",
        "These numbers need no GPU. Integrated graphics would improve on them",
        "rather than being the constraint.",
        "",
    ]

    owl = results.get("open_vocabulary")
    if owl:
        lines += [
            "### The open-vocabulary model",
            "",
            f"{owl['model']}, prompted with {owl['n_prompts']} phrases. Timed apart from the",
            "table above because it has no comparable resolution setting -- it",
            "resizes to a fixed 768 px whatever it is handed.",
            "",
            "| | Seconds |",
            "|---|---|",
            f"| Single pass, 1280x720 | {owl['single_seconds']:.2f} s |",
            f"| Tiled, {owl['tiled_passes']:.0f} passes | {owl['tiled_seconds']:.1f} s |",
            f"| Four cameras, full sweep | {owl['tiled_seconds'] * 4:.0f} s |",
            "",
            f"That is {owl['tiled_seconds'] / best['tiled_seconds']:.1f}x the cost of the cheapest COCO model above --",
            "and it is the only one of the three that can find glasses, keys or a",
            "wallet **at all**, since COCO has no class for any of them. Paying",
            "that premium to detect the objects the project exists to find is not",
            "a close decision.",
            "",
            "Note that it gains less from tiling than the others do, because it",
            "resizes every input to 768 px regardless: a 640 px tile is scaled up",
            "to the same cost as a whole frame. Tiling still buys the recall --",
            "each tile's objects are larger relative to that fixed input -- but",
            "the per-pass saving the COCO models get from smaller tiles does not",
            "apply here.",
            "",
        ]

    if missing:
        lines += [
            "Not measured (weights not present): "
            + ", ".join(f"{m['model']} ({m['why']})" for m in missing)
            + ".",
            "",
        ]
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(format_markdown(run()))
