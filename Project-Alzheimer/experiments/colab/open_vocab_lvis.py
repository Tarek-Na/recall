"""Which open-vocabulary detector actually finds glasses? Measured on a GPU.

Runs on Google Colab (or any CUDA machine), not on the development laptop: the
eight candidate models are about 6.5 GB of weights and the test set is several
hundred photographs, both far beyond what that laptop's connection delivers.
It is a single self-contained file with no ``perception`` imports, so it can be
pasted into a notebook cell as-is. The pure logic -- matching, the federated
false-positive rules, threshold calibration, size binning -- has no heavy
imports and is unit-tested locally in ``tests/test_open_vocab_lvis.py``.

What changes compared with ``experiments/recall_curve.py``
---------------------------------------------------------
That experiment measured *relative* recall: a detector's own confident
detections were the reference, because human labels were a 250 MB download
the laptop could not make. Here the reference is **human annotation**, from
LVIS, which labels COCO's photographs with 1,203 categories -- including every
item this project exists for, each as a "frequent" category:

=========================  ==========  ==================================
LVIS category              id          project item
=========================  ==========  ==================================
spectacles                 995         glasses
key                        605         keys
wallet                     1156        wallet
remote_control             881         remote
cellular_telephone         230         phone
glass_(drink_container)    498         *confuser*: does "eyeglasses" fire?
=========================  ==========  ==================================

Hearing aids are absent from LVIS; the room geometry already ruled them out.

The federated rules, followed exactly
-------------------------------------
LVIS does not label every category in every image, so a detection that matches
nothing is not automatically a false positive. Following the official
evaluation code (``lvis-api``, ``eval.py``): a detection of category *c* on an
image is only evaluated if *c* is annotated there or listed in the image's
``neg_category_ids``; and an unmatched detection is ignored when *c* is in
``not_exhaustive_category_ids``. Counting false positives any other way would
penalise models for finding real, unlabelled glasses.

Why the operating point is set by false alarms
----------------------------------------------
Open-vocabulary scores are not calibrated, and not comparable between models:
OWL-ViT's correct detections score around 0.3, a closed-vocabulary model's near
1.0. Recall at a shared score threshold would compare the thresholds, not the
models. Instead each model's threshold is chosen to produce a fixed number of
false positives per image, and recall is reported at that operating point --
which is also the question that matters here: *at a tolerable rate of telling
someone their glasses are somewhere they are not, how many real glasses does
it find, at what size?*

The canvas is 16:9, and that matters
------------------------------------
Objects are shrunk by embedding the photograph in a larger edge-replicated
canvas, as in ``recall_curve.py``, and sizes are reported as their equivalent in
a 1280 px-wide camera frame. The canvas here is always the camera's 16:9. With
the photograph's own aspect ratio instead, models that resize by the short edge
(Grounding DINO) and by the long edge (OWL) would see the same "equivalent" size
at scales differing by about 20% -- a bias between the very models being
compared.

The model is then handed a camera frame, not the canvas: a canvas wider than
1280 px is scaled down to exactly 1280x720 first, as a 1280 px camera would
record the scene (:func:`camera_frame_geometry`).

Timings from a Colab T4 are indicative only. The deployment GPU is an RTX
4060/4070: different architecture, different speed, different FP16 kernels.
"""

from __future__ import annotations

import json
import math
import random
import threading
import time
from pathlib import Path

REFERENCE_FRAME_WIDTH_PX = 1280
CAMERA_ASPECT = 16 / 9

TARGETS = {
    # LVIS id: (project label, prompt). Short noun phrases: the Grounding DINO
    # family is trained on them, and one shared prompt list keeps the model
    # comparison about the models.
    995: ("glasses", "eyeglasses"),
    605: ("keys", "keys"),
    1156: ("wallet", "wallet"),
    881: ("remote", "remote control"),
    230: ("phone", "mobile phone"),
}
TARGET_IDS = tuple(TARGETS)
PROMPTS = [TARGETS[c][1] for c in TARGET_IDS]
CONFUSER_DRINKING_GLASS = 498
GLASSES_ID = 995

PADDING_FACTORS = (1.0, 1.5, 2.2, 3.3, 5.0, 7.5)
SIZE_BINS_PX = (0, 12, 16, 22, 30, 40, 55, 75, 100, 140, 100_000)
FP_PER_IMAGE_TARGETS = (0.01, 0.05, 0.2)
MATCH_IOU = 0.5
LOW_SCORE = 0.02
"""Detections kept for the threshold sweep. Low enough that no model's useful
operating point is below it."""
MIN_INSTANCE_PX = 4.0
"""Annotations smaller than this at full resolution are too small to be fair."""

MODELS = (
    # (Hugging Face id, adapter family), cheapest first so results arrive early.
    ("omlab/omdet-turbo-swin-tiny-hf", "omdet"),
    ("google/owlvit-base-patch32", "owl"),
    ("google/owlv2-base-patch16-ensemble", "owl"),
    ("IDEA-Research/grounding-dino-tiny", "grounding"),
    ("openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg", "grounding"),
    ("iSEE-Laboratory/llmdet_tiny", "grounding"),
    ("IDEA-Research/grounding-dino-base", "grounding"),
    ("google/owlv2-large-patch14-ensemble", "owl"),
)


# ---------------------------------------------------------------------------
# Pure logic: no heavy imports, unit-tested locally.
# ---------------------------------------------------------------------------


def iou_xyxy(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def box_size_px(box) -> float:
    """Apparent size as the geometric mean of the sides, matching the project."""
    return math.sqrt(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def canvas_geometry(width: int, height: int, factor: float):
    """A 16:9 canvas that holds the image, enlarged by ``factor``.

    Returns ``(canvas_width, canvas_height, x_offset, y_offset)`` with the image
    centred. At factor 1.0 the canvas is the smallest 16:9 frame that fits.
    """
    if factor < 1.0:
        raise ValueError(f"factor must be >= 1, got {factor}")
    base_width = max(width, height * CAMERA_ASPECT)
    canvas_width = int(round(base_width * factor))
    canvas_height = int(round(canvas_width / CAMERA_ASPECT))
    canvas_width, canvas_height = max(canvas_width, width), max(canvas_height, height)
    return (
        canvas_width,
        canvas_height,
        (canvas_width - width) // 2,
        (canvas_height - height) // 2,
    )


def camera_frame_geometry(width: int, height: int, factor: float):
    """Where the photograph lands in the frame a 1280 px camera would record.

    The canvas of :func:`canvas_geometry`, scaled down to the 1280 px reference
    width whenever it is wider; narrower canvases are left as they are, since
    enlarging them adds no detail. Returns ``(frame_w, frame_h, image_w,
    image_h, x0, y0)``: the frame, the size the photograph is scaled to inside
    it, and its offset.

    Handing models the full canvas instead -- 6400 px wide for a COCO photo at
    the largest factor -- was measured on Colab to spend a third of every pass
    padding it and a fifth preprocessing it, with the GPU doing under a quarter
    of the work. The timings then described images no camera produces, and
    Grounding DINO, whose input is 1333 px wide, was given slightly more detail
    than a 1280 px camera captures.
    """
    canvas_w, canvas_h, _, _ = canvas_geometry(width, height, factor)
    scale = min(1.0, REFERENCE_FRAME_WIDTH_PX / canvas_w)
    frame_w, frame_h = round(canvas_w * scale), round(canvas_h * scale)
    image_w = min(frame_w, max(1, round(width * scale)))
    image_h = min(frame_h, max(1, round(height * scale)))
    return frame_w, frame_h, image_w, image_h, (frame_w - image_w) // 2, (frame_h - image_h) // 2


def frame_box(box, width: int, height: int, geometry):
    """A box in photograph pixels, moved into the camera frame of ``geometry``."""
    _, _, image_w, image_h, x0, y0 = geometry
    sx, sy = image_w / width, image_h / height
    return [box[0] * sx + x0, box[1] * sy + y0, box[2] * sx + x0, box[3] * sy + y0]


def equivalent_size_px(size_px: float, canvas_width: int) -> float:
    """The size this object would have in a 1280 px camera frame of the same share."""
    return size_px * REFERENCE_FRAME_WIDTH_PX / canvas_width


def greedy_match(gt_boxes, detections, iou_threshold: float = MATCH_IOU):
    """COCO-style matching: detections, highest score first, each claim the
    best-overlapping ground truth not yet claimed.

    ``detections`` is a list of ``(score, xyxy)``. Returns ``(gt_scores,
    dt_matched)``: the score of the detection that matched each ground truth (0
    if none), and whether each detection matched anything. Because matching runs
    in score order, a ground truth counts as found at threshold *t* exactly when
    ``gt_scores[i] >= t`` -- so one pass serves every threshold.
    """
    order = sorted(range(len(detections)), key=lambda j: -detections[j][0])
    gt_scores = [0.0] * len(gt_boxes)
    taken = [False] * len(gt_boxes)
    dt_matched = [False] * len(detections)
    for j in order:
        score, box = detections[j]
        best, best_iou = -1, iou_threshold
        for i, gt in enumerate(gt_boxes):
            if taken[i]:
                continue
            overlap = iou_xyxy(box, gt)
            if overlap >= best_iou:
                best, best_iou = i, overlap
        if best >= 0:
            taken[best] = True
            gt_scores[best] = score
            dt_matched[j] = True
    return gt_scores, dt_matched


def federated_false_positives(image: dict, category_id: int, detections, dt_matched):
    """Scores LVIS counts as false positives for this category, or ``None``.

    ``None`` means the image says nothing about this category -- neither
    annotated nor verified absent -- so it must not enter the false-positive
    rate at all, not even as an image with zero false positives.
    """
    unmatched = [score for (score, _), matched in zip(detections, dt_matched) if not matched]
    if category_id in image["neg"]:
        return unmatched
    if category_id in image["present"] and category_id not in image["not_exhaustive"]:
        return unmatched
    return None


def threshold_for_fp_rate(fp_scores, n_images: int, target: float):
    """Lowest threshold keeping false positives per image at or below ``target``."""
    if n_images <= 0:
        return None
    allowed = int(math.floor(target * n_images))
    ranked = sorted(fp_scores, reverse=True)
    if len(ranked) <= allowed:
        return LOW_SCORE
    return ranked[allowed] + 1e-9


def recall_by_size(instances, threshold: float, bins=SIZE_BINS_PX):
    """``instances``: ``(equivalent_px, matched_score)``. Rows per size bin."""
    rows = []
    for low, high in zip(bins[:-1], bins[1:]):
        inside = [score for size, score in instances if low <= size < high]
        found = sum(1 for score in inside if score >= threshold)
        rows.append({
            "low_px": low,
            "high_px": high,
            "n": len(inside),
            "found": found,
            "recall": (found / len(inside)) if inside else None,
        })
    return rows


def prompt_token_spans(input_ids, dot_id: int, special_ids, n_prompts: int):
    """Token positions belonging to each prompt in a ``"a. b. c."`` query.

    The Grounding DINO family scores every text token for every box. A prompt's
    score is the best over its own tokens, so those tokens have to be located:
    they are the runs between full stops, skipping special tokens.
    """
    spans, start = [], None
    for position, token in enumerate(input_ids):
        if token in special_ids:
            continue
        if token == dot_id:
            if start is not None:
                spans.append((start, position))
                start = None
            continue
        if start is None:
            start = position
    if start is not None:
        spans.append((start, len(input_ids)))
    if len(spans) != n_prompts:
        raise ValueError(f"found {len(spans)} prompt spans, expected {n_prompts}")
    return spans


def confusion_scores(confuser_boxes, detections, dt_matched, iou_threshold: float = MATCH_IOU):
    """For each drinking glass, the best *unmatched* "eyeglasses" detection on it.

    ``detections`` are the eyeglass detections on an image where glasses are
    evaluable for false positives; ``dt_matched`` says which of them matched a
    real pair of glasses and so cannot be a confusion. Returns one score per
    drinking glass, 0.0 where nothing fired on it.

    Measured per drinking glass rather than per image: in LVIS, an image that
    shows a tumbler *and* has glasses verified absent turned out to be rare --
    one in the default selection -- while counting every tumbler on any image
    where glasses are evaluable yields 46. Still a small sample; the result
    should be read as indicative.
    """
    unmatched = [(score, box) for (score, box), matched in zip(detections, dt_matched) if not matched]
    scores = []
    for glass in confuser_boxes:
        overlapping = [score for score, box in unmatched if iou_xyxy(box, glass) >= iou_threshold]
        scores.append(max(overlapping, default=0.0))
    return scores


def summarise(record: dict) -> dict:
    """Operating points and size-binned recall for one model's raw record."""
    summary = {"model": record["model"], "seconds_per_pass": record.get("seconds_per_pass")}
    categories = {}
    for key, raw in record["categories"].items():
        category_id = int(key)
        instances = [(size, score) for _, size, score in raw["instances"]]
        points = []
        for target in FP_PER_IMAGE_TARGETS:
            threshold = threshold_for_fp_rate(raw["fp_scores"], raw["fp_images"], target)
            if threshold is None:
                continue
            found = sum(1 for _, score in instances if score >= threshold)
            points.append({
                "fp_per_image": target,
                "threshold": threshold,
                "recall": (found / len(instances)) if instances else None,
                "by_size": recall_by_size(instances, threshold),
            })
        categories[TARGETS[category_id][0]] = {
            "n_instances": len(instances),
            "fp_images": raw["fp_images"],
            "operating_points": points,
        }
    summary["categories"] = categories

    confuser = record.get("confuser")
    if confuser and confuser["instance_scores"]:
        glasses = record["categories"][str(GLASSES_ID)]
        threshold = threshold_for_fp_rate(glasses["fp_scores"], glasses["fp_images"], 0.05)
        if threshold is not None:
            scores = confuser["instance_scores"]
            summary["confuser"] = {
                "drinking_glasses": len(scores),
                "called_eyeglasses": sum(1 for s in scores if s >= threshold) / len(scores),
                "at_threshold": threshold,
            }
    return summary


# ---------------------------------------------------------------------------
# Data: LVIS selection. Needs only the standard library.
# ---------------------------------------------------------------------------


DEFAULT_POSITIVE_IMAGES = {995: 150, 605: 60, 1156: 60, 881: 60, 230: 60}
"""Images per item run through the full size sweep. Keys and wallets have fewer
than this in LVIS validation (43 and 24 images), so all of them are used."""
NEGATIVE_IMAGES_PER_ITEM = 120
"""Verified-absent images drawn for *each* item. Drawing them for glasses alone
left keys with 43 images to calibrate a false-alarm rate on, where a 0.01 per
image budget allows none at all and one stray detection sets the threshold."""
CONFUSER_IMAGES = 120


def _evaluable_for_fp(img: dict, anns, category_id: int) -> bool:
    present = any(a["category_id"] == category_id for a in anns)
    return category_id in set(img.get("neg_category_ids", [])) or (
        present and category_id not in set(img.get("not_exhaustive_category_ids", []))
    )


def build_selection(
    lvis_json: str,
    n_positive=None,
    n_negative_per_item: int = NEGATIVE_IMAGES_PER_ITEM,
    n_confuser: int = CONFUSER_IMAGES,
    seed: int = 0,
) -> list[dict]:
    """Images for the benchmark, each with everything the federated rules need.

    Three kinds, each run only as far as its job needs:

    - **positive**: an item is annotated. Run through the whole size sweep;
      these are the only images recall is counted from.
    - **negative**: an item is verified absent, drawn separately for every item
      so each has enough images to calibrate its own false-alarm rate on.
    - **confuser**: drinking glasses annotated where glasses are evaluable, to
      measure how often "eyeglasses" fires on a tumbler.

    Negatives and confusers run at full size only.
    """
    n_positive = n_positive or dict(DEFAULT_POSITIVE_IMAGES)
    data = json.loads(Path(lvis_json).read_text(encoding="utf-8"))
    rng = random.Random(seed)

    by_image = {}
    for ann in data["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    images = {img["id"]: img for img in data["images"]}

    positive = set()
    for category_id, count in n_positive.items():
        candidates = sorted(
            image_id for image_id, anns in by_image.items()
            if any(a["category_id"] == category_id
                   and box_size_px(xywh_to_xyxy(a["bbox"])) >= MIN_INSTANCE_PX for a in anns)
        )
        rng.shuffle(candidates)
        positive.update(candidates[:count])

    negative = set()
    for category_id in TARGET_IDS:
        candidates = sorted(
            image_id for image_id, img in images.items()
            if image_id not in positive and category_id in set(img.get("neg_category_ids", []))
        )
        rng.shuffle(candidates)
        negative.update(candidates[:n_negative_per_item])

    confuser_candidates = sorted(
        image_id for image_id, anns in by_image.items()
        if image_id not in positive and image_id not in negative
        and any(a["category_id"] == CONFUSER_DRINKING_GLASS for a in anns)
        and _evaluable_for_fp(images[image_id], anns, GLASSES_ID)
    )
    rng.shuffle(confuser_candidates)
    confuser_only = set(confuser_candidates[:n_confuser])

    selection = []
    for image_id in sorted(positive) + sorted(negative) + sorted(confuser_only):
        img = images[image_id]
        anns = by_image.get(image_id, [])
        gts = {}
        for a in anns:
            if a["category_id"] in TARGETS:
                box = xywh_to_xyxy(a["bbox"])
                if box_size_px(box) >= MIN_INSTANCE_PX:
                    gts.setdefault(a["category_id"], []).append(box)
        tumblers = [xywh_to_xyxy(a["bbox"]) for a in anns
                    if a["category_id"] == CONFUSER_DRINKING_GLASS]
        selection.append({
            "id": image_id,
            "url": img["coco_url"],
            "width": img["width"],
            "height": img["height"],
            "present": sorted({a["category_id"] for a in anns}),
            "neg": sorted(img.get("neg_category_ids", [])),
            "not_exhaustive": sorted(img.get("not_exhaustive_category_ids", [])),
            "gts": {str(k): v for k, v in gts.items()},
            "positive": image_id in positive,
            "confuser_boxes": tumblers,
        })
    return selection


def _as_sets(image: dict) -> dict:
    return {**image, "present": set(image["present"]), "neg": set(image["neg"]),
            "not_exhaustive": set(image["not_exhaustive"])}


# ---------------------------------------------------------------------------
# GPU side: model adapters and the run loop. Heavy imports stay in here.
# ---------------------------------------------------------------------------


class _Adapter:
    """Uniform ``detect(image, prompts) -> [(prompt_index, score, xyxy)]``."""

    def __init__(self, name, device="cuda", dtype="float32"):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.name = name
        self.device = device
        self.torch = torch
        self.dtype = getattr(torch, dtype)
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(name, dtype=self.dtype)
            .to(device)
            .eval()
        )

    def _inputs(self, **kwargs):
        # Resize and normalise on the same device as the model. Measured on a
        # T4 with a 1280x720 frame, OWLv2's preprocessing took 436 ms on the CPU
        # -- longer than the 386 ms forward pass it fed -- and 10 ms on the GPU.
        # Pixels differ by at most 0.018 normalised units, i.e. rounding, for
        # all eight models.
        inputs = self.processor(return_tensors="pt", device=self.device, **kwargs).to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        return inputs


class OwlAdapter(_Adapter):
    def detect(self, image, prompts):
        inputs = self._inputs(text=[prompts], images=image)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        width, height = image.size
        # OWLv2 pads to a square before resizing, so its boxes are normalised to
        # that square; OWL-ViT stretches instead, and is normalised to the image.
        side = max(width, height)
        target = [(side, side)] if "owlv2" in self.name else [(height, width)]
        result = self.processor.post_process_grounded_object_detection(
            outputs=outputs, threshold=LOW_SCORE, target_sizes=target, text_labels=[prompts]
        )[0]
        return [
            (int(label), float(score), [float(v) for v in box])
            for score, label, box in zip(result["scores"], result["labels"], result["boxes"])
        ]


class GroundingAdapter(_Adapter):
    """Grounding DINO and its descendants, scored per prompt from token logits.

    Their own post-processing returns matched *phrases*, which can merge or
    fragment prompts; scoring each prompt over its own token span is exact.
    """

    def detect(self, image, prompts):
        torch = self.torch
        text = ". ".join(p.lower() for p in prompts) + "."
        inputs = self._inputs(images=image, text=text)
        with torch.no_grad():
            outputs = self.model(**inputs)
        tokenizer = self.processor.tokenizer
        spans = prompt_token_spans(
            inputs["input_ids"][0].tolist(),
            tokenizer.convert_tokens_to_ids("."),
            set(tokenizer.all_special_ids),
            len(prompts),
        )
        probs = outputs.logits[0].float().sigmoid()
        per_prompt = torch.stack([probs[:, s:e].max(dim=1).values for s, e in spans], dim=1)
        scores, labels = per_prompt.max(dim=1)
        keep = scores >= LOW_SCORE
        width, height = image.size
        cx, cy, w, h = outputs.pred_boxes[0][keep].float().unbind(-1)
        boxes = torch.stack(
            [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height],
            dim=-1,
        )
        return [
            (int(label), float(score), box.tolist())
            for label, score, box in zip(labels[keep], scores[keep], boxes)
        ]


class OmDetAdapter(_Adapter):
    def detect(self, image, prompts):
        inputs = self._inputs(images=image, text=prompts)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        width, height = image.size
        result = self.processor.post_process_grounded_object_detection(
            outputs, text_labels=prompts, target_sizes=[(height, width)],
            threshold=LOW_SCORE, nms_threshold=0.5,
        )[0]
        return [
            (prompts.index(label), float(score), [float(v) for v in box])
            for score, label, box in zip(result["scores"], result["text_labels"], result["boxes"])
        ]


ADAPTERS = {"owl": OwlAdapter, "grounding": GroundingAdapter, "omdet": OmDetAdapter}


def camera_frame(image, factor):
    """``image`` (PIL) as a 1280 px camera would record it at ``factor``.

    Returns ``(frame, geometry)`` with ``geometry`` from
    :func:`camera_frame_geometry`. The photograph is shrunk first and the
    border replicated after, which OpenCV does in milliseconds; building the
    full-size canvas with ``np.pad`` and shrinking that took most of each pass.
    """
    import cv2
    import numpy as np
    from PIL import Image

    array = np.array(image.convert("RGB"))
    height, width = array.shape[:2]
    geometry = camera_frame_geometry(width, height, factor)
    frame_w, frame_h, image_w, image_h, x0, y0 = geometry
    if (image_w, image_h) != (width, height):
        # INTER_AREA averages every source pixel an output pixel covers, as a
        # sensor integrates light; plain bilinear would alias small objects away.
        array = cv2.resize(array, (image_w, image_h), interpolation=cv2.INTER_AREA)
    framed = cv2.copyMakeBorder(
        array, y0, frame_h - image_h - y0, x0, frame_w - image_w - x0, cv2.BORDER_REPLICATE
    )
    return Image.fromarray(framed), geometry


def _cached_path(entry, cache_dir):
    """The photograph on disk, downloaded first if needed.

    Written under a temporary name and renamed when complete, so an interrupted
    download never leaves a truncated file that looks cached.
    """
    import urllib.request

    path = Path(cache_dir) / f"{entry['id']}.jpg"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(entry["url"], partial)
        partial.replace(path)
    return path


def load_image(entry, cache_dir="/content/lvis_images"):
    from PIL import Image

    path = _cached_path(entry, cache_dir)
    try:
        return Image.open(path).convert("RGB")
    except OSError:
        # Truncated by a download that was interrupted before downloads were
        # atomic. Fetch it once more rather than lose the image.
        path.unlink()
        return Image.open(_cached_path(entry, cache_dir)).convert("RGB")


def prefetch_images(selection, cache_dir="/content/lvis_images", workers=16, log=print):
    """Download every photograph once, in parallel, before any model runs.

    Fetched one at a time inside the evaluation loop, downloads took 15% of the
    first model's time. Returns the failures, which are also logged.
    """
    from concurrent.futures import ThreadPoolExecutor

    def fetch(entry):
        try:
            _cached_path(entry, cache_dir)
            return None
        except Exception as error:
            return f"{entry['id']}: {type(error).__name__}: {error}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        failures = [failure for failure in pool.map(fetch, selection) if failure]
    if failures:
        log(f"prefetch: {len(failures)} of {len(selection)} images failed, e.g. {failures[0]}")
    return failures


class Stopped(Exception):
    """A run was asked to stop with :func:`request_stop`."""


_STOP = threading.Event()


def request_stop():
    """Stop a background run before its next image. Models already saved stay saved.

    Python threads cannot be killed from outside. Without this, the only way
    to halt a run started with :func:`start_in_background` is to kill the
    whole kernel, which throws away the loaded selection with it.
    """
    _STOP.set()


def evaluate_model(name, family, selection, device="cuda", dtype="float32", log=print):
    """One model over the selection. Returns the raw record ``summarise`` consumes."""
    adapter = ADAPTERS[family](name, device=device, dtype=dtype)
    categories = {str(c): {"instances": [], "fp_scores": [], "fp_images": 0} for c in TARGET_IDS}
    confuser = {"instance_scores": []}
    timings = []

    for n, entry in enumerate(selection):
        if _STOP.is_set():
            raise Stopped(f"stopped during {name} at image {n}")
        image = _as_sets(entry)
        source = load_image(entry)
        factors = PADDING_FACTORS if entry["positive"] else (1.0,)
        for factor in factors:
            frame, geometry = camera_frame(source, factor)
            frame_w = geometry[0]
            started = time.perf_counter()
            detections = adapter.detect(frame, PROMPTS)
            if adapter.device == "cuda":
                adapter.torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)

            def in_frame(boxes):
                return [frame_box(b, entry["width"], entry["height"], geometry) for b in boxes]

            for index, category_id in enumerate(TARGET_IDS):
                mine = [(score, box) for label, score, box in detections if label == index]
                gts = in_frame(entry["gts"].get(str(category_id), []))
                gt_scores, matched = greedy_match(gts, mine)
                bucket = categories[str(category_id)]
                if entry["positive"]:
                    # Recall comes only from the size-sweep images, so the
                    # full-size-only negatives do not skew the size mix.
                    for gt, score in zip(gts, gt_scores):
                        bucket["instances"].append(
                            (factor, equivalent_size_px(box_size_px(gt), frame_w), score)
                        )
                if factor == 1.0:
                    fps = federated_false_positives(image, category_id, mine, matched)
                    if fps is not None:
                        bucket["fp_scores"].extend(fps)
                        bucket["fp_images"] += 1
                        if category_id == GLASSES_ID and entry["confuser_boxes"]:
                            confuser["instance_scores"].extend(
                                confusion_scores(in_frame(entry["confuser_boxes"]), mine, matched)
                            )
        if (n + 1) % 50 == 0:
            log(f"  {name}: {n + 1}/{len(selection)} images")

    ordered = sorted(timings)
    return {
        "model": name,
        "dtype": dtype,
        "device": device,
        "seconds_per_pass": ordered[len(ordered) // 2] if ordered else None,
        "categories": categories,
        "confuser": confuser,
    }


def run(selection, models=MODELS, out="/content/open_vocab_results.json", log=print):
    """Evaluate each model in turn, saving after every one.

    A free Colab session can end without warning; saving per model means a
    dropped connection costs at most the model in progress.
    """
    results = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    if selection:
        started = time.time()
        failures = prefetch_images(selection, log=log)
        log(f"images ready in {time.time() - started:.0f}s ({len(failures)} failed)")
    for name, family in models:
        if name in results:
            log(f"skip {name}: already measured")
            continue
        log(f"measuring {name}")
        started = time.time()
        try:
            record = evaluate_model(name, family, selection, log=log)
            results[name] = {"raw": record, "summary": summarise(record)}
        except Stopped:
            raise
        except Exception as error:  # a model that fails is reported, not fatal
            results[name] = {"error": f"{type(error).__name__}: {error}"}
        results[name]["wall_seconds"] = time.time() - started
        Path(out).write_text(json.dumps(results))
        log(headline(name, results[name]))
    return results


def start_in_background(selection, models=MODELS, out="/content/open_vocab_results.json",
                        log_path="/content/open_vocab_progress.log"):
    """Run :func:`run` on a thread and return immediately.

    The full benchmark takes on the order of hours. Run as one notebook cell, it
    would hold a single tool call open for all of that time; on a thread, the
    kernel keeps working while short cells read progress back with
    :func:`progress`. Results are still saved after every model by :func:`run`,
    and :func:`request_stop` halts it.
    """
    _STOP.clear()

    def log(message):
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(time.strftime("%H:%M:%S ") + message + "\n")

    def target():
        try:
            run(selection, models=models, out=out, log=log)
            log("ALL DONE")
        except Stopped as stop:
            log(f"STOPPED {stop}")
        except Exception as error:  # surfaced in the log rather than lost with the thread
            log(f"CRASHED {type(error).__name__}: {error}")

    thread = threading.Thread(target=target, name="open-vocab-benchmark", daemon=True)
    thread.start()
    return thread


def progress(log_path="/content/open_vocab_progress.log", tail: int = 12) -> str:
    """The last few lines of the background run's log."""
    path = Path(log_path)
    if not path.exists():
        return "(no progress log yet)"
    return "\n".join(path.read_text(encoding="utf-8").splitlines()[-tail:])


def fit_recall_curve(instances, threshold: float):
    """``DetectorProfile``'s logistic, fitted to individual instances.

    Same form, starting point and bounds as ``experiments/recall_curve.py``, so
    the parameters can be dropped straight into ``DetectorProfile``. Fitted to
    every instance rather than to the size bins, so no binning choice leaks in.
    ``None`` when there is too little data, or no variation, to fit.
    """
    try:
        import numpy as np
        from scipy.optimize import curve_fit
    except ImportError:
        return None

    sizes = np.array([size for size, _ in instances], dtype=float)
    found = np.array([score >= threshold for _, score in instances], dtype=float)
    if len(sizes) < 8 or found.std() == 0:
        return None

    def model(size, half, steepness, ceiling):
        return ceiling / (1.0 + np.exp(-steepness * (size - half)))

    lower, upper = [2.0, 0.01, 0.3], [200.0, 3.0, 1.0]
    try:
        params, _ = curve_fit(model, sizes, found, p0=[20.0, 0.2, 0.95],
                              bounds=(lower, upper), maxfev=20000)
    except Exception:
        return None
    half, steepness, ceiling = (float(p) for p in params)
    return {
        "size_at_half_recall_px": round(half, 2),
        "recall_steepness": round(steepness, 4),
        "max_recall": round(ceiling, 4),
        # A parameter pinned to its bound is not a measurement of it: typically
        # a model that never reaches half recall inside the sizes tested. A
        # ceiling of 1.0 is the exception -- a real, if rare, outcome.
        "at_bound": any(
            min(p - lo, hi - p) <= 1e-3 * (hi - lo) for p, lo, hi in zip(params[:2], lower, upper)
        ) or ceiling - lower[2] <= 1e-3,
    }


def export_for_repo(results: dict, meta: dict) -> dict:
    """What comes back into the repository: summaries and fitted curves.

    The raw record keeps every detection scoring above ``LOW_SCORE`` -- megabytes
    per model -- and has to cross a notebook's output to reach the repository.
    Everything the report needs is derived here instead, at full precision, on
    the machine that holds the raw data.
    """
    models = {}
    for name, result in results.items():
        if "error" in result:
            models[name] = {"error": result["error"], "wall_seconds": round(result.get("wall_seconds", 0))}
            continue
        raw, summary = result["raw"], result["summary"]
        categories = {}
        for key, category in raw["categories"].items():
            label = TARGETS[int(key)][0]
            instances = [(size, score) for _, size, score in category["instances"]]
            points = [
                {
                    "fp_per_image": point["fp_per_image"],
                    "threshold": round(point["threshold"], 5),
                    "recall": None if point["recall"] is None else round(point["recall"], 4),
                    "bins": [[row["low_px"], row["high_px"], row["n"], row["found"]]
                             for row in point["by_size"]],
                    "fit": fit_recall_curve(instances, point["threshold"]),
                }
                for point in summary["categories"][label]["operating_points"]
            ]
            categories[label] = {
                "n_instances": len(instances),
                "fp_images": category["fp_images"],
                "points": points,
            }
        confuser = summary.get("confuser")
        if confuser:
            confuser = {
                "drinking_glasses": confuser["drinking_glasses"],
                "called_eyeglasses": round(confuser["called_eyeglasses"], 4),
                "at_threshold": round(confuser["at_threshold"], 5),
            }
        models[name] = {
            "seconds_per_pass": round(summary["seconds_per_pass"], 4),
            "wall_seconds": round(result["wall_seconds"]),
            "confuser": confuser,
            "categories": categories,
        }
    return {"meta": meta, "models": models}


def headline(name, result) -> str:
    """One line per model: glasses recall at 0.05 false alarms per image, by size."""
    if "error" in result:
        return f"{name}: FAILED {result['error'][:120]}"
    glasses = result["summary"]["categories"]["glasses"]
    point = next((p for p in glasses["operating_points"] if p["fp_per_image"] == 0.05), None)
    if point is None:
        return f"{name}: no operating point"
    cells = []
    for row in point["by_size"]:
        high = "+" if row["high_px"] >= 1000 else str(row["high_px"])
        value = "--" if row["recall"] is None else "%.2f" % row["recall"]
        cells.append("%s-%s:%s" % (row["low_px"], high, value))
    cells = " ".join(cells)
    recall = "--" if point["recall"] is None else "%.2f" % point["recall"]
    ms = result["summary"]["seconds_per_pass"] * 1000
    return "%s: glasses recall %s @0.05 FP/img (n=%d, %.0f ms/pass) | %s" % (
        name, recall, glasses["n_instances"], ms, cells)
