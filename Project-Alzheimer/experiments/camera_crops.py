"""Public-image pilot for one fixed crop added to an OWLv2 frame pass.

The crop is fixed in normalized image coordinates before reading any labels.
The benchmark calibrates each policy on a separate half of the images.
"""
import json
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.colab.open_vocab_lvis import greedy_match, threshold_for_fp_rate
from experiments.public_subset import rows
from perception.detection.huggingface import OpenVocabularyDetector
from perception.detection.tiling import offset_detection, is_edge_fragment
from perception.detection.base import non_max_suppress


def main(device="cpu", model_name="models/owlv2-base-patch16-ensemble"):
    model = OpenVocabularyDetector(model_name=model_name, device=device,
                                   precision="float16" if device.startswith("cuda") else "float32",
                                   false_alarms_per_image=None, score_threshold=.02,
                                   local_files_only=True, verify_on_load=False).load()
    splits = [[], []]
    counts = [0, 0]
    for row, frame in rows("keys"):
        if frame is None:
            continue
        index = int(bool(row["boxes"]))
        if counts[index] >= 20:
            continue
        split = counts[index] % 2
        counts[index] += 1
        h, w = frame.shape[:2]
        window = (w//5, h//5, 4*w//5, 4*h//5)
        x0, y0, x1, y1 = window
        start = perf_counter()
        baseline = model.detect(frame, "public", 0.)
        full_time = perf_counter() - start
        crop = model.detect(frame[y0:y1, x0:x1], "public", 0.)
        mapped = [offset_detection(det, x0, y0) for det in crop]
        combined = non_max_suppress(baseline + [det for det in mapped
                                     if not is_edge_fragment(det, window, w, h)])
        frame_measurements = {}
        for label, candidates, elapsed in (("frame", baseline, full_time),
                                            ("frame_plus_crop", combined, perf_counter()-start)):
            candidates = [(d.score, d.bbox_px) for d in candidates if d.label == "keys"]
            matches, used = greedy_match(row["boxes"], candidates)
            frame_measurements[label] = (matches, [d[0] for d, ok in zip(candidates, used) if not ok], elapsed)
        splits[split].append((row["id"], frame_measurements))
        if sum(counts) % 10 == 0:
            print(f"Scored {sum(counts)} of 40 images", flush=True)

    def pool(split, name):
        entries = [r[name] for _, r in split]
        return ([score for hits, _, _ in entries for score in hits],
                [score for _, fp, _ in entries for score in fp],
                float(np.median([seconds for _, _, seconds in entries])))

    report = dict(calibration_ids=[i for i, _ in splits[0]], evaluation_ids=[i for i, _ in splits[1]])
    for name in ("frame", "frame_plus_crop"):
        _, errors, _ = pool(splits[0], name)
        threshold = threshold_for_fp_rate(errors, len(splits[0]), .05)
        hits, fp, seconds = pool(splits[1], name)
        report[name] = dict(threshold=threshold, calibration_false_alarms=sum(x >= threshold for x in errors),
                            key_instances=len(hits), keys_detected=sum(x >= threshold for x in hits),
                            false_alarms=sum(x >= threshold for x in fp), median_seconds=seconds)
    print(json.dumps(report, indent=2))
    Path("results/camera_crops.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", default="models/owlv2-base-patch16-ensemble")
    args = parser.parse_args()
    main(args.device, args.model)
