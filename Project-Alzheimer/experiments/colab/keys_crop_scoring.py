"""Calibrate both detectors once, then evaluate the reserved images."""
from collections import Counter
import json
import math

import torch
from torchvision.ops import box_iou, nms


def counts_at_threshold(records, threshold):
    counts = Counter()
    for target, scores, boxes, exhaustive in records:
        assigned = set()
        overlap = box_iou(boxes, target)
        for i in scores.argsort(descending=True).tolist():
            if scores[i] < threshold:
                break
            choices = [j for j in range(len(target)) if j not in assigned]
            if choices:
                best = max(choices, key=lambda j: overlap[i, j])
                if overlap[i, best] >= .5:
                    assigned.add(best)
                    continue
            if exhaustive:
                counts["false_positives"] += 1
        counts["keys_found"] += len(assigned)
        counts["keys_annotated"] += len(target)
        counts["images_with_exhaustive_labels"] += int(exhaustive)
    return dict(counts)


def find_cutoff(records):
    # In greedy score order, matched detections above a threshold are unchanged
    # by removing later, lower-scored detections.
    allowed = math.floor(.05 * sum(exhaustive for _, _, _, exhaustive in records))
    false_scores = []
    for target, scores, boxes, exhaustive in records:
        if not exhaustive:
            continue
        overlap = box_iou(boxes, target)
        for i in scores.argsort(descending=True).tolist():
            if scores[i] <= 0:
                break
            if len(target):
                quality, best = overlap[i].max(dim=0)
                if quality >= .5:
                    overlap[:, best] = -1
                    continue
            false_scores.append(float(scores[i]))
    if len(false_scores) <= allowed:
        return 1e-8
    ranked = sorted(false_scores, reverse=True)
    return float(torch.nextafter(torch.tensor(ranked[allowed]), torch.tensor(float("inf"))))


from time import perf_counter
from PIL import Image
def compare_detector(predict, name):
    def collect(split):
        records, seconds = [], []
        for uid, _, gt, exhaustive in split:
            with Image.open(work / f"{uid}.jpg") as photo:
                image = photo.convert("RGB")
            start = perf_counter()
            boxes, scores = predict(image)
            seconds.append(perf_counter() - start)
            keep = nms(boxes, scores, .5)
            records.append((torch.tensor(gt, dtype=torch.float32).reshape(-1,4),
                            scores[keep], boxes[keep], exhaustive))
        return records, seconds

    calibration, _ = collect(sets[1])
    threshold = find_cutoff(calibration)
    heldout, seconds = collect(sets[2])
    result = dict(model=name, cutoff=threshold, calibration=counts_at_threshold(calibration,threshold),
                  holdout=counts_at_threshold(heldout,threshold), seconds_per_image=sum(seconds)/len(seconds))
    print(json.dumps(result), flush=True)
    (work/f"{name}.json").write_text(json.dumps(result, indent=2))
    return result
