"""Scoring a detector on labelled photographs of the real room.

The questions are the benchmark's, asked of the room itself:

- **How many of the items does it find, at what size?** Every labelled box is
  matched against the detector's boxes, highest score first, at IoU 0.5.
- **How often does it raise a false alarm?** Counted only on photographs whose
  labels are complete.
- **Is the benchmark's prediction holding?** Each labelled object's size is run
  through OWLv2 B/16's measured recall curve for its item, which says how many
  of them the LVIS measurement expects to be found. If far fewer are, the room
  is harder than eye-level photographs of worn glasses, and the tracker's
  absence timings built on those curves are optimistic.

A room's photo set is small -- tens of objects, not the benchmark's hundreds --
so every recall carries a confidence interval, and the comparison with the
prediction is an exact probability rather than a ratio.

Sizes are measured in the frame the detector is given: each photograph is
scaled to the deployment camera's width (1280 px by default) first, so a size
here means the same as a size in the benchmark and in the detectability tables.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..detection.base import Detection
from ..detection.mock import DetectorProfile
from .labels import ITEMS, PhotoLabels

MATCH_IOU = 0.5
SIZE_BINS_PX = ((0.0, 16.0), (16.0, 30.0), (30.0, 55.0), (55.0, math.inf))
"""Coarser than the benchmark's bins: a room's photo set cannot fill ten."""


def frame_scale(photo_width: int, frame_width: int) -> float:
    """How much a photograph is shrunk to match the deployment camera's width.

    Never enlarged: upsampling adds pixels but no detail, and would report
    objects as bigger than the camera will see them.
    """
    return min(1.0, frame_width / photo_width)


def ground_truth(labels: PhotoLabels, scale: float, camera: str = "") -> list[Detection]:
    """The labelled boxes as detections in frame pixels, scored 1.0."""
    return [
        Detection(camera_name=camera, label=box.label, score=1.0,
                  bbox_px=np.asarray(box.xyxy, dtype=float) * scale, timestamp=0.0)
        for box in labels.boxes
    ]


def greedy_match(truths: list[Detection], found: list[Detection], iou: float = MATCH_IOU):
    """COCO-style matching within one label.

    Returns ``(best_score_per_truth, matched_per_detection)``. Detections claim
    the best-overlapping unclaimed truth in descending score order, so a truth
    counts as found at threshold ``t`` exactly when its score is at least ``t``.
    """
    order = sorted(range(len(found)), key=lambda j: -found[j].score)
    scores = [0.0] * len(truths)
    taken = [False] * len(truths)
    matched = [False] * len(found)
    for j in order:
        best, best_iou = -1, iou
        for i, truth in enumerate(truths):
            if not taken[i]:
                overlap = found[j].iou(truth)
                if overlap >= best_iou:
                    best, best_iou = i, overlap
        if best >= 0:
            taken[best] = True
            scores[best] = found[j].score
            matched[j] = True
    return scores, matched


@dataclass(frozen=True)
class ObjectOutcome:
    photo: str
    camera: str
    label: str
    size_px: float
    score: float
    """Score of the detection that matched this object; 0.0 if none did."""


@dataclass(frozen=True)
class PhotoOutcome:
    photo: str
    camera: str
    complete: bool
    objects: list[ObjectOutcome]
    false_alarm_scores: dict[str, list[float]]
    """Per item, the scores of detections matching nothing. Complete photos only."""


def score_photo(labels: PhotoLabels, detections: list[Detection], scale: float,
                camera: str = "") -> PhotoOutcome:
    """Match one photograph's detections (in frame pixels) against its labels."""
    truths = ground_truth(labels, scale, camera)
    objects, false_alarms = [], {}
    for item in ITEMS:
        item_truths = [t for t in truths if t.label == item]
        item_found = [d for d in detections if d.label == item]
        scores, matched = greedy_match(item_truths, item_found)
        objects += [ObjectOutcome(labels.image, camera, item, t.apparent_size_px, s)
                    for t, s in zip(item_truths, scores)]
        if labels.complete:
            false_alarms[item] = [d.score for d, m in zip(item_found, matched) if not m]
    return PhotoOutcome(labels.image, camera, labels.complete, objects, false_alarms)


def wilson_interval(found: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval on a proportion, sensible even at 0 of 3 or 3 of 3."""
    if total == 0:
        return (0.0, 1.0)
    p = found / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return (max(0.0, centre - half), min(1.0, centre + half))


def at_most_probability(probabilities, observed: int) -> float:
    """P(at most ``observed`` successes) for independent trials with these probabilities.

    The exact Poisson-binomial distribution: each labelled object has its own
    predicted chance of being found, because each has its own size.
    """
    distribution = np.array([1.0])
    for p in probabilities:
        distribution = np.concatenate([distribution * (1 - p), [0.0]]) + np.concatenate([[0.0], distribution * p])
    return float(distribution[: observed + 1].sum())


def summarise(outcomes: list[PhotoOutcome], thresholds: dict[str, float],
              profile: DetectorProfile | None = None, max_missed: int = 10) -> dict:
    """Per-item recall, false alarms and the benchmark's prediction, as plain data."""
    profile = profile or DetectorProfile.measured_per_item()
    complete = [o for o in outcomes if o.complete]
    items = {}
    for item in ITEMS:
        objects = [obj for o in outcomes for obj in o.objects if obj.label == item]
        threshold = thresholds.get(item)
        entry: dict = {"threshold": threshold, "n_objects": len(objects), "complete_photos": len(complete)}
        if threshold is None:
            entry["note"] = "no calibrated threshold for this item"
            items[item] = entry
            continue
        found = [obj.score >= threshold for obj in objects]
        n_found = int(sum(found))
        predicted = [profile.recall_at(obj.size_px, item) for obj in objects]
        low, high = wilson_interval(n_found, len(objects))
        false_alarms = sum(1 for o in complete for s in o.false_alarm_scores.get(item, []) if s >= threshold)
        entry.update({
            "n_found": n_found,
            "recall": (n_found / len(objects)) if objects else None,
            "recall_interval": [low, high] if objects else None,
            "predicted_found": float(sum(predicted)),
            "p_this_few_or_fewer": at_most_probability(predicted, n_found) if objects else None,
            "false_alarms": false_alarms,
            "false_alarms_per_photo": (false_alarms / len(complete)) if complete else None,
            "by_size": [
                {
                    "low_px": low_px, "high_px": None if math.isinf(high_px) else high_px,
                    "n": sum(1 for obj in objects if low_px <= obj.size_px < high_px),
                    "found": sum(1 for obj, f in zip(objects, found) if f and low_px <= obj.size_px < high_px),
                }
                for low_px, high_px in SIZE_BINS_PX
            ],
            "missed": [
                {"photo": obj.photo, "camera": obj.camera, "size_px": round(obj.size_px, 1),
                 "best_score": round(obj.score, 3)}
                for obj, f in sorted(zip(objects, found), key=lambda pair: -pair[0].size_px)
                if not f
            ][:max_missed],
        })
        items[item] = entry
    return {
        "photos": len(outcomes),
        "complete_photos": len(complete),
        "cameras": sorted({o.camera for o in outcomes if o.camera}),
        "items": items,
    }
