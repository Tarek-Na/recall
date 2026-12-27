"""Train on one image split, set thresholds on another, evaluate once on the third."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from experiments.colab.open_vocab_lvis import greedy_match
from experiments.public_subset import rows
from perception.detection.huggingface import ClosedVocabularyDetector
from perception.detection.keys import KeyDetector, descriptor


def split(label):
    groups = [[], [], []]
    counts = [0, 0]
    for entry, frame in rows(label):
        k = int(bool(entry["boxes"]))
        idx = counts[k] % 4
        counts[k] += 1
        group = (1, 2, 1, 2)[idx] if label == "person" else (0, 1, 0, 2)[idx]
        groups[group].append((entry, frame))
    return groups


def training_examples(samples):
    hog = descriptor()
    rng = np.random.default_rng(42)
    x, y = [], []

    def add(crop, target):
        patch = cv2.resize(crop, (32, 32))
        for img in ([np.rot90(patch, i) for i in range(4)] if target else [patch]):
            x.append(hog.compute(np.ascontiguousarray(img)).ravel())
            y.append(target)

    for entry, frame in samples:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if not entry["boxes"]:
            for _ in range(100):
                size = int(rng.integers(16, min(w, h, 160)))
                a, b = rng.integers(0, [w-size+1, h-size+1])
                add(gray[b:b+size, a:a+size], 0)
        for x0, y0, x1, y1 in entry["boxes"]:
            size = int(np.ceil(max(x1-x0, y1-y0)))
            if size >= 12:
                add(cv2.getRectSubPix(gray, (size, size), ((x0+x1)/2, (y0+y1)/2)), 1)
    return x, y


def fit_linear_svm(x, y):
    from sklearn.svm import LinearSVC
    model = LinearSVC(class_weight="balanced", random_state=42, max_iter=5000).fit(x, y)
    return np.r_[model.coef_[0], model.intercept_].astype(np.float32)


def train(samples):
    return fit_linear_svm(*training_examples(samples))


def measure(model, samples):
    hits, errors = [], []
    if not samples:
        raise ValueError("Empty split. Fetch the public subset first.")
    start = perf_counter()
    for entry, frame in samples:
        predictions = [(d.score, d.bbox_px) for d in model.detect(frame, "public", 0.)]
        scores, matched = greedy_match(entry["boxes"], predictions)
        hits.extend(scores)
        errors.extend(score for (score, _), ok in zip(predictions, matched) if not ok)
    return np.array(hits), np.array(errors), (perf_counter() - start) / len(samples)


def main(label):
    fitting, calibration, evaluation = split(label)
    if label == "keys":
        weights = train(fitting)
        model = KeyDetector(weights, .5)
    else:
        model = ClosedVocabularyDetector(label_map={"person": "person"}, input_size_px=384,
                                         score_threshold=.02, local_files_only=True).load()
    _, errors, _ = measure(model, calibration)
    allowed = int(len(calibration) * .05)
    threshold = sorted(errors, reverse=True)[allowed] + 1e-9 if len(errors) > allowed else (
        .5 if label == "keys" else .02)
    if label == "keys":
        np.savez("models/keys_pilot.npz", weights=weights, threshold=threshold)
        model = KeyDetector.load("models/keys_pilot.npz")
    else:
        model.score_threshold = threshold
    hits, fp, elapsed = measure(model, evaluation)
    report = dict(label=label, train_images=len(fitting), calibration_images=len(calibration),
                  target_false_alarms_per_image=.05, threshold=float(threshold),
                  calibration_false_alarms=int((errors >= threshold).sum()),
                  test_ids=[row["id"] for row, _ in evaluation],
                  test_images=len(evaluation), instances=len(hits), detected=int((hits >= threshold).sum()),
                  false_alarms=len(fp), seconds_per_image=elapsed)
    print(report)
    Path(f"results/{label}_pilot.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=("person", "keys"))
    main(parser.parse_args().label)
