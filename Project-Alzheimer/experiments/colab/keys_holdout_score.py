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


@torch.inference_mode()
def predictions(group, owl):
    results = {"owlv2": [], "agreement": []}
    net.eval()
    for start in range(0, len(group), 4):
        batch = group[start:start+4]
        predictions = net([sample(row, False)[0] for row in batch])
        for offset, (prediction, item) in enumerate(zip(predictions, batch)):
            row = owl[start + offset]
            assert row["uid"] == item[0]
            baseline = row["base"] * row["wins"]
            select = nms(row["boxes"], baseline, .5)
            results["owlv2"].append((row["gt"], baseline[select], row["boxes"][select], row["exhaustive"]))
            boxes = prediction["boxes"].cpu()
            overlap = box_iou(boxes, row["boxes"])
            scores = (prediction["scores"].cpu() * (overlap * row["base"][None,:]).amax(dim=1)).sqrt()
            results["agreement"].append((row["gt"], scores, boxes, row["exhaustive"]))
    return results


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


calibration = predictions(sets[1], features_by_split[1])
thresholds = {name: find_cutoff(records) for name, records in calibration.items()}
print("calibration", json.dumps({name: dict(threshold=thresholds[name],
      **counts_at_threshold(records, thresholds[name])) for name, records in calibration.items()}), flush=True)
reserved = predictions(sets[2], features_by_split[2])
print("holdout", json.dumps({name: counts_at_threshold(records, thresholds[name])
      for name, records in reserved.items()}), flush=True)
