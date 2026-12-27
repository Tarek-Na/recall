"""Upper bound experiment with perturbed public crops, never a real identity test."""
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from experiments.public_subset import rows
from perception.detection.evidence import fingerprints, matches


def main():
    crops = []
    for row, frame in rows("keys"):
        for box in row["boxes"]:
            x, y, x1, y1 = np.rint(box).astype(int)
            crop = frame[max(y, 0):y1, max(x, 0):x1]
            if crop.size:
                crops.append((row["id"], crop))
    references = [fingerprints(crop) for _, crop in crops]
    start = perf_counter()
    correct = wrong = comparisons = 0
    for (uid, crop), ref in zip(crops, references):
        h, w = crop.shape[:2]
        rotated = cv2.warpAffine(crop, cv2.getRotationMatrix2D((w/2, h/2), 7., .95), (w, h))
        observed = fingerprints(rotated)
        correct += int(matches(ref, observed))
        for (other, _), candidate in zip(crops, references):
            if uid != other:
                comparisons += 1
                wrong += int(matches(candidate, observed))
    report = dict(public_crops=len(crops), usable_references=sum(r is not None for r in references),
                  self_matches=correct, different_photo_pairs=comparisons, different_photo_matches=wrong,
                  seconds=perf_counter()-start, rotation_deg=7, scale=.95)
    print(report)
    Path("results/reference_pilot.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
