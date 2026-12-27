"""Recall against apparent size, measured on a real detector.

This replaces the most consequential invented number in the project. Every
figure above the detection layer -- how many frames before an object is
believed, how long before absence is credible, how often identity must be
refused -- is computed from
:class:`~perception.detection.mock.DetectorProfile`'s recall curve, and that
curve was a plausible guess: half the objects found at 18 px, nothing below
6 px. Those numbers came from judgement, not measurement, and everything
downstream inherited them.

Method: shrink the object's share of the frame, not the frame
-------------------------------------------------------------
Objects the detector finds confidently in a photograph are taken as the
reference set. The photograph is then embedded, at its original resolution, in
a progressively larger canvas padded by edge replication, and re-detected. Each
reference object is scored as found or lost.

Padding rather than downscaling is the whole point, and getting it wrong first
made the measurement meaningless. **Downscaling the image does not make the
object smaller to the detector**: the model resizes whatever it is given back
up to a fixed input, so a shrunken frame arrives at the same size with the
object occupying the same share of it. That measures tolerance to blur, and it
produced an absurd 79% recall at an apparent 10 px.

What decides whether a small object is found is its *share of the frame*, since
that is what survives the resize. Padding shrinks exactly that share while
leaving the object's own pixels untouched -- which is also what physically
happens when an object sits further from the camera.

Sizes are reported as the equivalent apparent size in a 1280 px-wide frame, so
they read directly against the camera geometry in
``experiments/detectability.py``.

Compositing was tried first and abandoned. Cutting objects out and pasting them
onto other backgrounds isolates the variable more cleanly in principle, but the
crops turn out to be confidently classified only *in context* -- a harvested
"cup" scored 0.29 alone even enlarged to 200 px -- and a hard-pasted rectangle
was not detected at all, at any size. It measured the artefact, not the object.

What this measures, precisely
-----------------------------
**Relative** recall: of the objects this detector can see at full resolution,
what fraction survive being shrunk to N pixels. Recall is 1.0 by construction
at full scale, since the reference set is defined there. That is the right
quantity here, because ``DetectorProfile.recall_at`` models exactly this
degradation with size. Absolute recall against human labels would need the COCO
annotation set, a 250 MB download this connection will not deliver.

Not measured here: the tiling benefit
-------------------------------------
Tiling helps when the camera resolves more detail than the detector's input
consumes, so measuring it needs source photographs larger than that input.
Every image available here is 640 px or less against a model input of 800 px,
leaving no surplus detail for tiling to recover; a comparison run on this data
would measure nothing.

The tiling benefit is measured separately, in ``experiments/tiling_benefit.py``,
on high-resolution photographs that do have detail to spare. It turned out to
be small at 720p and to grow with camera resolution -- the arithmetic this file
originally appealed to was wrong about the model actually chosen.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from perception.detection.base import Detection

CACHE = Path(__file__).resolve().parent.parent / ".cache" / "coco"
"""Test photographs, kept out of the repository: they are Flickr images under
assorted Creative Commons terms, fine to use locally, not ours to redistribute."""

CANVAS_FACTORS = (1.3, 1.7, 2.2, 2.9, 3.8, 5.0, 6.5, 8.5)
"""How many times larger than the source photograph the padded canvas is.

A factor of 1.0 is excluded: it is the source image itself, where recall is 1.0
by construction because that is where the reference set is defined."""

REFERENCE_FRAME_WIDTH_PX = 1280
"""Apparent sizes are reported as their equivalent in a frame this wide, which
is the camera resolution assumed throughout the project."""

SIZE_BINS_PX = (8, 12, 16, 22, 30, 40, 55, 75, 100, 140)

MIN_REFERENCE_SCORE = 0.55
"""A reference object must be found confidently at full resolution, so that
losing it later is attributable to size rather than to it being marginal."""

MIN_REFERENCE_PX = 30
"""...and it must be reasonably large there, for the same reason.

Without this the reference set fills up with objects that are already at the
edge of detectability -- 12 px vases in a 428 px-wide photograph -- which
disappear at the very first step of padding. They then depress the curve at
*every* size, because what killed them was their original marginality rather
than the shrinking under test."""

# The objects this project is about are small, portable, and sit on surfaces.
# COCO is dominated by people, and a curve measured on people would say nothing
# useful here: a person is never 16 px in this room and is far more distinctive
# than a pair of glasses at any size.
HOUSEHOLD_LABELS = frozenset({
    "cup", "wine glass", "bottle", "bowl", "book", "cell phone", "remote",
    "scissors", "mouse", "keyboard", "clock", "vase", "spoon", "fork", "knife",
    "banana", "apple", "orange", "toothbrush", "teddy bear", "potted plant",
})


def _load_images(limit: int = 40):
    """Local COCO photographs as BGR arrays, with their filenames."""
    import cv2

    if not CACHE.is_dir():
        return []
    images = []
    for path in sorted(CACHE.glob("*.jpg"))[:limit]:
        image = cv2.imread(str(path))
        if image is not None and image.ndim == 3:
            images.append((path.name, image))
    return images


def _references(detector, image) -> list[Detection]:
    """Objects this detector sees confidently at full resolution."""
    return [
        d
        for d in detector.detect(image, "reference", 0.0)
        if d.label in HOUSEHOLD_LABELS
        and d.score >= MIN_REFERENCE_SCORE
        and d.apparent_size_px >= MIN_REFERENCE_PX
    ]


def _pad_to_canvas(image, factor: float):
    """The image at native resolution, centred in a canvas ``factor`` times larger.

    Edge replication rather than a flat colour: it keeps the border plausible
    without duplicating objects. Mirroring would duplicate them, and the copies
    would then be matched as though they were the original.
    """
    import cv2

    height, width = image.shape[:2]
    if factor <= 1.0:
        return image, 0, 0
    new_w, new_h = int(round(width * factor)), int(round(height * factor))
    left, top = (new_w - width) // 2, (new_h - height) // 2
    padded = cv2.copyMakeBorder(
        image, top, new_h - height - top, left, new_w - width - left,
        cv2.BORDER_REPLICATE,
    )
    return padded, left, top


def _still_found(detections, reference: Detection, offset, min_iou=0.3) -> bool:
    """Whether the reference object is still detected within the padded canvas."""
    left, top = offset
    x1, y1, x2, y2 = reference.bbox_px
    probe = Detection(
        camera_name="probe", label=reference.label, score=1.0,
        bbox_px=np.array([x1 + left, y1 + top, x2 + left, y2 + top]), timestamp=0.0,
    )
    return any(
        d.label == reference.label and d.iou(probe) >= min_iou for d in detections
    )


def _fit_logistic(sizes, found):
    """Fit the curve DetectorProfile uses: max / (1 + exp(-k(size - half))).

    Parameter names match the profile's fields, so a measured curve can be
    dropped straight in.
    """
    from scipy.optimize import curve_fit

    def model(size, half, steepness, ceiling):
        return ceiling / (1.0 + np.exp(-steepness * (size - half)))

    sizes = np.asarray(sizes, dtype=float)
    found = np.asarray(found, dtype=float)
    if len(sizes) < 8 or found.std() == 0:
        return None
    try:
        (half, steepness, ceiling), _ = curve_fit(
            model, sizes, found, p0=[20.0, 0.2, 0.95],
            bounds=([2.0, 0.01, 0.3], [200.0, 3.0, 1.0]), maxfev=20000,
        )
    except Exception:
        return None
    return {
        "size_at_half_recall_px": float(half),
        "recall_steepness": float(steepness),
        "max_recall": float(ceiling),
    }


MODELS = (
    ("hustvl/yolos-tiny", "YOLOS-tiny", "closed"),
    ("facebook/detr-resnet-50", "DETR-R50", "closed"),
    ("models/owlvit-base-patch32", "OWL-ViT B/32", "open"),
)
"""Measured on the same curve, which is the point.

`docs/DETECTOR_SELECTION.md` argues that COCO mAP ranks models wrongly for this
application, because it is dominated by objects far larger than anything in
this room. Recall against apparent size is the metric that actually decides
whether a detector can find a pair of glasses on a table, so the shortlist is
compared on it directly."""


def _build(model_name: str, kind: str):
    """Load a detector, prompting the open-vocabulary one for the same classes."""
    from perception.detection.huggingface import (
        ClosedVocabularyDetector,
        OpenVocabularyDetector,
    )

    if kind == "closed":
        return ClosedVocabularyDetector(
            model_name=model_name, keep_unmapped=True,
            score_threshold=0.25, local_files_only=True,
        ).load()
    # Same vocabulary as the COCO models, phrased for a text-prompted model, so
    # the three are answering the same question.
    return OpenVocabularyDetector(
        model_name=model_name, local_files_only=True,
        prompts={f"a {label}": label for label in sorted(HOUSEHOLD_LABELS)},
    ).load()


def _available(model_name: str, kind: str) -> bool:
    if os.path.isdir(model_name):
        return True
    try:
        from transformers import AutoConfig

        AutoConfig.from_pretrained(model_name, local_files_only=True)
        return True
    except Exception:
        return False


def _measure(detector, images) -> dict:
    """The recall curve for one detector."""
    sizes, outcomes, labels = [], [], []
    n_references = 0
    for _, image in images:
        references = _references(detector, image)
        if not references:
            continue
        n_references += len(references)
        for factor in CANVAS_FACTORS:
            canvas, left, top = _pad_to_canvas(image, factor)
            detections = detector.detect(canvas, "cam_sw", 0.0)
            # What reaches the model is governed by the object's share of the
            # frame, so express that as the size it would have in a 1280 px
            # frame: directly comparable to the camera-geometry figures.
            equivalent = REFERENCE_FRAME_WIDTH_PX / canvas.shape[1]
            for reference in references:
                sizes.append(reference.apparent_size_px * equivalent)
                outcomes.append(
                    float(_still_found(detections, reference, (left, top)))
                )
                labels.append(reference.label)

    if not sizes:
        return {"n_references": 0, "n_trials": 0, "curve": [], "fit": None, "labels": []}

    sizes = np.array(sizes)
    outcomes = np.array(outcomes)
    curve = []
    for low, high in zip(SIZE_BINS_PX, SIZE_BINS_PX[1:]):
        mask = (sizes >= low) & (sizes < high)
        curve.append(
            {
                "low_px": low, "high_px": high, "trials": int(mask.sum()),
                "recall": float(outcomes[mask].mean()) if mask.any() else None,
            }
        )

    return {
        "n_references": n_references,
        "n_trials": int(len(sizes)),
        "labels": sorted(set(labels)),
        "curve": curve,
        "fit": _fit_logistic(sizes, outcomes),
    }


def run() -> dict:
    os.environ["HF_HUB_OFFLINE"] = "1"

    images = _load_images()
    if len(images) < 5:
        return {"available": False, "reason": f"only {len(images)} test photographs"}

    measured = []
    for model_name, short, kind in MODELS:
        if not _available(model_name, kind):
            measured.append({"model": short, "available": False})
            continue
        result = _measure(_build(model_name, kind), images)
        measured.append({"model": short, "available": True, "kind": kind, **result})

    if not any(m.get("available") for m in measured):
        return {"available": False, "reason": "no detector weights on disk"}

    return {
        "available": True,
        "n_images": len(images),
        "models": measured,
        "size_bins_px": list(SIZE_BINS_PX),
        "guessed": {
            "size_at_half_recall_px": 18.0,
            "recall_steepness": 0.30,
            "max_recall": 0.97,
        },
    }


def format_markdown(results: dict) -> str:
    lines = ["## Detector recall against apparent size", ""]
    if not results.get("available"):
        lines += [
            f"Not measured: {results.get('reason', 'unavailable')}. Needs COCO",
            "photographs cached in `.cache/coco/` and detector weights on disk.",
            "",
        ]
        return "\n".join(lines)

    models = [m for m in results["models"] if m.get("available") and m["n_trials"]]
    if not models:
        return "\n".join(lines + ["No detector produced a curve.", ""])

    first = models[0]
    lines += [
        "The first measured replacement for the invented curve in `DetectorProfile`",
        "-- since superseded by OWLv2 B/16's curves, measured against human labels",
        "in the LVIS section below -- and the metric `docs/DETECTOR_SELECTION.md`",
        "argues should decide the model: COCO mAP is dominated by objects far",
        "larger than anything in this room.",
        "",
        f"Objects each detector finds confidently in {results['n_images']} photographs are re-detected",
        "as those photographs are embedded in progressively larger padded canvases.",
        "Objects stay in their own scenes at native resolution -- nothing composited,",
        "nothing resampled. Sizes are given as the equivalent in a 1280 px frame, so",
        "they read directly against the camera geometry.",
        "",
        "| Apparent size | " + " | ".join(m["model"] for m in models) + " |",
        "|---" * (len(models) + 1) + "|",
    ]
    for index in range(len(first["curve"])):
        row = first["curve"][index]
        cells = []
        for model in models:
            entry = model["curve"][index]
            cells.append(
                "--" if not entry["trials"] else f"{entry['recall'] * 100:.0f}%"
            )
        lines.append(f"| {row['low_px']}-{row['high_px']} px | " + " | ".join(cells) + " |")

    guessed = results["guessed"]
    lines += [
        "",
        "### Fitted, against the number that was invented",
        "",
        "| Model | Size at half recall | Steepness | Ceiling |",
        "|---|---|---|---|",
        f"| *(guessed, used until now)* | *{guessed['size_at_half_recall_px']:.0f} px* | "
        f"*{guessed['recall_steepness']:.2f}* | *{guessed['max_recall']:.2f}* |",
    ]
    for model in models:
        fit = model["fit"]
        if not fit:
            lines.append(f"| {model['model']} | fit did not converge | | |")
            continue
        lines.append(
            f"| **{model['model']}** | **{fit['size_at_half_recall_px']:.0f} px** | "
            f"{fit['recall_steepness']:.2f} | {fit['max_recall']:.2f} |"
        )

    fitted = [(m["model"], m["fit"]["size_at_half_recall_px"]) for m in models if m["fit"]]
    if fitted:
        best_model, best_half = min(fitted, key=lambda pair: pair[1])
        ratio = best_half / guessed["size_at_half_recall_px"]
        lines += [
            "",
            f"**The guess was optimistic.** Even the best of these, {best_model}, needs objects",
            f"about {best_half:.0f} px across to find half of them -- {ratio:.1f}x the {guessed['size_at_half_recall_px']:.0f} px assumed.",
            "Every figure computed from the old curve was correspondingly flattering.",
            "",
            "Read against the camera geometry, this is the project's central",
            "difficulty stated precisely. Folded glasses are 38 px at 2 m and 17 px",
            "at 4.5 m from a corner camera. Those sit at or below the half-recall",
            "point of every model measured here, which is the quantitative form of",
            "the conclusion the spec anticipated: **camera placement and input",
            "resolution matter more than model choice**, and no model on this list",
            "rescues a 17 px object. (The GPU benchmark below measured models that",
            "do: OWLv2 B/16 reaches 50% recall on glasses at 16 px.)",
            "",
            "Note also how shallow the fitted curves are. The assumed steepness of",
            f"{guessed['recall_steepness']:.2f} described a cliff; the measured ones describe a slope,",
            "because the aggregate mixes classes of very different difficulty. A",
            "keyboard survives shrinking that a spoon does not.",
            "",
        ]

    lines += [
        "### What this is, and what it is not",
        "",
        "**Relative recall.** Of the objects each detector sees at full resolution,",
        "the fraction surviving reduction to a given share of the frame. Recall is",
        "1.0 unpadded by construction. Absolute recall against human labels would",
        "need the COCO annotation set, a 250 MB download this connection will not",
        "deliver -- so these numbers compare models against each other and against",
        "size, not against ground truth. The LVIS benchmark below does measure",
        "against human labels, on a Colab GPU.",
        "",
        "**Each model defines its own reference set**, being measured on what it",
        "can see at full resolution. That is the fair comparison for degradation",
        "with size, but it means a model that finds little to begin with is not",
        "penalised here for that.",
        "",
        "**The tiling benefit is measured elsewhere.** It needs photographs with",
        "more detail than the detector's input consumes, and every image used here",
        "is 640 px or less against an 800 px model input -- no surplus to recover.",
        "See the tiling section below, run on 3840 px originals: the gain is 1.11x",
        "at a 1280 px camera and 1.30x at 2560 px, so it is a question about camera",
        "resolution rather than about inference strategy.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(format_markdown(run()))
