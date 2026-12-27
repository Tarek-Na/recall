"""Compare fast CPU key classifiers with no shared calibration/test images."""
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from experiments.colab.open_vocab_lvis import greedy_match, threshold_for_fp_rate
from experiments.specialists import fit_linear_svm, split, training_examples
from perception.detection.keys import KeyDetector, descriptor
from perception.detection.base import Detection, non_max_suppress

MIN_SCORE = .5


def train_hard_negatives(samples, *, rounds=2):
    features, labels = training_examples(samples)
    hog = descriptor()
    counts = []
    for _ in range(rounds):
        model = KeyDetector(fit_linear_svm(features, labels), MIN_SCORE)
        added = 0
        for entry, frame in samples:
            # A verified negative is safer than counting every unmatched window
            # in a key-positive photo as background.
            if entry["boxes"]:
                continue
            found = model.detect(frame, "fit", 0.)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for detection in sorted(found, key=lambda d: d.score, reverse=True)[:30]:
                x0,y0,x1,y1 = np.rint(detection.bbox_px).astype(int)
                patch = gray[max(0,y0):y1, max(0,x0):x1]
                if patch.size:
                    features.append(hog.compute(cv2.resize(patch,(32,32))).ravel())
                    labels.append(0)
                    added += 1
        counts.append(added)
    return KeyDetector(fit_linear_svm(features, labels), MIN_SCORE), counts


def aspect_scan(detector, frame):
    found = []
    for scale in (1., .67, 1.5):
        width = round(frame.shape[1] * scale)
        altered = cv2.resize(frame, (width, frame.shape[0])) if scale != 1 else frame
        for detection in detector.detect(altered, "public", 0.):
            xyxy = detection.bbox_px.copy()
            xyxy[::2] *= frame.shape[1] / width
            found.append(Detection("public", "keys", detection.score, xyxy, 0.))
    return non_max_suppress(found, iou_threshold=.35)


def measure(samples, predict):
    start = perf_counter()
    hits, false_alarms = [], []
    for entry, frame in samples:
        boxes = [(d.score,d.bbox_px) for d in predict(frame)]
        matched_scores, matched = greedy_match(entry["boxes"],boxes)
        hits.extend(matched_scores)
        false_alarms.extend(score for (score,_), ok in zip(boxes,matched) if not ok)
    return np.array(hits), np.array(false_alarms), (perf_counter()-start)/len(samples)


def main():
    cv2.setNumThreads(2)
    fitting, calibration, test = split("keys")
    assert len({row["id"] for group in (fitting,calibration,test) for row,_ in group}) == sum(
        map(len,(fitting,calibration,test)))
    square = KeyDetector(fit_linear_svm(*training_examples(fitting)), MIN_SCORE)
    hard, counts = train_hard_negatives(fitting)
    methods = {
        "random_negatives": lambda frame: square.detect(frame,"public",0.),
        "hard_negatives": lambda frame: hard.detect(frame,"public",0.),
        "hard_negatives_aspect_scan": lambda frame: aspect_scan(hard,frame),
    }
    report = dict(fitting=len(fitting), calibration=len(calibration), test=len(test),
                  mined_examples_per_round=counts, methods={})
    for name,predict in methods.items():
        _, fp, _ = measure(calibration,predict)
        cutoff = max(MIN_SCORE, threshold_for_fp_rate(fp,len(calibration),.05))
        hits, test_fp, seconds = measure(test,predict)
        outcome = dict(cutoff=cutoff, calibration_false_alarms=int((fp>=cutoff).sum()),
                       test_key_instances=len(hits), test_keys_detected=int((hits>=cutoff).sum()),
                       test_false_alarms=int((test_fp>=cutoff).sum()), seconds_per_image=seconds)
        report["methods"][name]=outcome
        print(name,outcome,flush=True)
    Path("results/key_hard_negatives.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
