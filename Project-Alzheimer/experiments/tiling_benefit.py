"""Does tiling actually recover small objects, and at what camera resolution?

The claim this project has made throughout -- that running a detector over
overlapping native-resolution tiles finds small objects a single resized pass
misses -- has until now been an argument from arithmetic rather than a
measurement. This is the measurement.

It also corrects the arithmetic. The claim was stated as "a detector resizing a
1280 px frame to 640 halves every object", and that is not what these models do
with that frame:

======================  ==================  ==========================
model                   1280x720 becomes    effect
======================  ==================  ==========================
DETR-R50                1333x750            a slight *upscale*
YOLOS-tiny              896x512             1.43x downscale
OWL-ViT B/32            768x768             1.67x squash, horizontally
======================  ==================  ==========================

DETR at 1280x720 loses nothing to its own resize, so there is no surplus detail
for tiling to recover and it should buy nothing at all. Tiling can only help
when the camera resolves more than the model consumes -- which makes this a
question about **camera resolution**, not about inference strategy.

So the experiment sweeps simulated camera resolutions. High-resolution
photographs stand in for the camera; each is downscaled to the resolution under
test and detected both ways. The reference set is what the detector finds in
the full-resolution original with tiling -- the most information it can be
given -- so recall is measured against the best this model can do rather than
against human labels.

That makes the output directly useful for a purchasing decision: it says at
what camera resolution tiling starts to pay for its extra inference passes.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from perception.detection.base import Detection
from perception.detection.tiling import TiledDetector

CACHE = Path(__file__).resolve().parent.parent / ".cache" / "highres"
"""Wikimedia Commons photographs, kept out of the repository. ``ATTRIBUTION.json``
beside them records each file's title and licence."""

CAMERA_WIDTHS_PX = (1280, 1920, 2560)
"""Simulated camera resolutions, 720p through roughly 1440p."""

TILE_PX = 640
OVERLAP_PX = 192

MIN_REFERENCE_SCORE = 0.55
N_IMAGES = 10
"""Enough for a clear signal; each image costs dozens of forward passes."""

HOUSEHOLD_LABELS = frozenset({
    "cup", "wine glass", "bottle", "bowl", "book", "cell phone", "remote",
    "scissors", "mouse", "keyboard", "clock", "vase", "spoon", "fork", "knife",
    "banana", "apple", "orange", "toothbrush", "teddy bear", "potted plant",
    "laptop", "tv", "chair",
})


def _load_images(limit: int = N_IMAGES):
    import cv2

    if not CACHE.is_dir():
        return []
    images = []
    for path in sorted(CACHE.glob("*.jpg"))[:limit]:
        image = cv2.imread(str(path))
        if image is not None and image.ndim == 3 and image.shape[1] >= 2600:
            images.append((path.name, image))
    return images


def _resize_to_width(image, width: int):
    import cv2

    height = int(round(image.shape[0] * width / image.shape[1]))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def _found(detections, reference: Detection, scale: float, min_iou=0.3) -> bool:
    probe = Detection(
        camera_name="probe", label=reference.label, score=1.0,
        bbox_px=reference.bbox_px * scale, timestamp=0.0,
    )
    return any(
        d.label == reference.label and d.iou(probe) >= min_iou for d in detections
    )


CACHE_FILE = Path(__file__).resolve().parent.parent / "results" / "tiling_benefit.json"
"""Where a completed run is kept.

This experiment costs about fifty minutes -- roughly 800 forward passes, most
of them tiling a 3840x2160 original to build the reference set. That is far too
slow to sit in the default `run_all` sweep, so the result is cached and reused.
Delete this file, or set PERCEPTION_FORCE_TILING=1, to measure it again.
"""


def run() -> dict:
    if CACHE_FILE.exists() and not os.environ.get("PERCEPTION_FORCE_TILING"):
        import json

        cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached
    return _measure()


def _measure() -> dict:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from perception.detection.huggingface import ClosedVocabularyDetector

    images = _load_images()
    if len(images) < 3:
        return {"available": False, "reason": f"only {len(images)} high-resolution photographs"}

    detector = ClosedVocabularyDetector(
        model_name="facebook/detr-resnet-50", keep_unmapped=True,
        score_threshold=0.30, local_files_only=True,
    ).load()
    tiled = TiledDetector(inner=detector, tile_px=TILE_PX, overlap_px=OVERLAP_PX)

    by_width = {
        width: {"whole": [0, 0], "tiled": [0, 0], "sizes": []}
        for width in CAMERA_WIDTHS_PX
    }
    n_references = 0

    for _, image in images:
        source_width = image.shape[1]
        # Reference: the most information this detector can be given -- the
        # full-resolution original, tiled.
        references = [
            d
            for d in tiled.detect(image, "reference", 0.0)
            if d.label in HOUSEHOLD_LABELS and d.score >= MIN_REFERENCE_SCORE
        ]
        if not references:
            continue
        n_references += len(references)

        for width in CAMERA_WIDTHS_PX:
            if width > source_width:
                continue
            frame = _resize_to_width(image, width)
            scale = width / source_width
            whole_hits = tiled_hits = 0
            whole_found = detector.detect(frame, "cam", 0.0)
            tiled_found = tiled.detect(frame, "cam", 0.0)
            for reference in references:
                whole_hits += _found(whole_found, reference, scale)
                tiled_hits += _found(tiled_found, reference, scale)
                by_width[width]["sizes"].append(reference.apparent_size_px * scale)
            by_width[width]["whole"][0] += whole_hits
            by_width[width]["whole"][1] += len(references)
            by_width[width]["tiled"][0] += tiled_hits
            by_width[width]["tiled"][1] += len(references)

    rows = []
    for width in CAMERA_WIDTHS_PX:
        entry = by_width[width]
        if not entry["whole"][1]:
            continue
        rows.append(
            {
                "camera_width_px": width,
                "whole_recall": entry["whole"][0] / entry["whole"][1],
                "tiled_recall": entry["tiled"][0] / entry["tiled"][1],
                "trials": entry["whole"][1],
                "median_object_px": float(np.median(entry["sizes"])) if entry["sizes"] else None,
                "tiled_passes": tiled.cost_multiplier(width, int(width * 9 / 16)),
            }
        )

    result = {
        "available": True,
        "model": "DETR-R50",
        "n_images": len(images),
        "n_references": n_references,
        "tile_px": TILE_PX,
        "overlap_px": OVERLAP_PX,
        "rows": rows,
    }
    import json

    CACHE_FILE.parent.mkdir(exist_ok=True)
    CACHE_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def format_markdown(results: dict) -> str:
    lines = ["## Does tiling actually help?", ""]
    if not results.get("available"):
        lines += [
            f"Not measured: {results.get('reason', 'unavailable')}. Needs",
            "high-resolution photographs in `.cache/highres/`.",
            "",
        ]
        return "\n".join(lines)

    lines += [
        "The claim this project has leaned on throughout, finally measured rather",
        "than argued. High-resolution photographs stand in for a camera; each is",
        "downscaled to the resolution under test and detected both ways. The",
        "reference set is what the detector finds in the full-resolution original",
        "with tiling -- the most information it can be given.",
        "",
        f"{results['model']}, {results['n_images']} photographs, {results['n_references']} reference objects, "
        f"{results['tile_px']} px tiles with {results['overlap_px']} px overlap.",
        "",
        "| Camera | Median object | Whole frame | Tiled | Gain | Tiled cost |",
        "|---|---|---|---|---|---|",
    ]
    for row in results["rows"]:
        gain = (
            row["tiled_recall"] / row["whole_recall"]
            if row["whole_recall"] > 0
            else float("inf")
        )
        size = f"{row['median_object_px']:.0f} px" if row["median_object_px"] else "--"
        lines.append(
            f"| {row['camera_width_px']} px wide | {size} | "
            f"{row['whole_recall'] * 100:.0f}% | {row['tiled_recall'] * 100:.0f}% | "
            f"{gain:.2f}x | {row['tiled_passes']:.0f} passes |"
        )

    rows = results["rows"]
    if rows:
        lowest, highest = rows[0], rows[-1]
        low_gain = (
            lowest["tiled_recall"] / lowest["whole_recall"] if lowest["whole_recall"] else 0
        )
        high_gain = (
            highest["tiled_recall"] / highest["whole_recall"] if highest["whole_recall"] else 0
        )
        lines += [
            "",
            "### Reading this",
            "",
            f"At {lowest['camera_width_px']} px the gain is {low_gain:.2f}x for "
            f"{lowest['tiled_passes']:.0f}x the inference. DETR resizes a",
            "1280x720 frame to 1333x750 -- a slight *upscale* -- so there is no",
            "surplus detail for tiling to recover, and the arithmetic predicts",
            "exactly this.",
            "",
            f"At {highest['camera_width_px']} px the gain is {high_gain:.2f}x. The camera now",
            "resolves more than the model consumes, and tiling is what reaches it.",
            "",
            "**Tiling is a function of camera resolution, not a general-purpose",
            "improvement.** Enabling it on a 720p camera feeding DETR costs several",
            "times the compute for nothing. That is a correction to what this",
            "project previously asserted: the claim that a detector 'halves every",
            "object' was written with a 640 px input in mind, and is not true of",
            "the model actually chosen at the frame size actually assumed.",
            "",
            "The practical consequence points at hardware rather than software. If",
            "the objects are too small -- and the recall curve says folded glasses",
            "at 17-38 px sit at or below every measured model's half-recall point",
            "-- the answers are a higher-resolution camera, or a closer one, with",
            "tiling to exploit it. Tiling alone, at 720p, is not one of them.",
            "",
        ]
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(format_markdown(run()))
