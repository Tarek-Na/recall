"""How does the chosen detector do on photographs of the real room?

The LVIS benchmark (``experiments/colab/open_vocab_lvis.py``) ranked eight
detectors on other people's photographs. This measures the winner, OWLv2 B/16,
where it will actually work.

Taking the photographs
----------------------
Stand where each camera will be mounted, or put the camera there, and take
landscape photographs of the room as it is normally used:

- the items in their usual places -- glasses folded on the tables, keys where
  they are really dropped, the remote on the sofa, the phone charging;
- the same places at different times of day, with the lights on and off;
- a good number of photographs with **none** of the items in view. Without
  those, false alarms cannot be counted.

Put them in ``data/room_photos/<camera position>/``, one folder per position,
e.g. ``data/room_photos/cam_sw/IMG_0412.jpg``. They are photographs of
someone's home: keep them out of anything published.

Then::

    python -m experiments.room_photos label     # draw boxes, photo by photo
    python -m experiments.room_photos detect    # run OWLv2 B/16; slow on a CPU, cached
    python -m experiments.room_photos report    # the tables, also written to results/
    python -m experiments.room_photos review    # photos with hits and misses drawn on

What the report compares against
--------------------------------
Every photograph is scaled to the deployment camera's width -- 1280 px -- before
detection, so sizes read directly against the benchmark and the detectability
tables. A phone's camera usually has a narrower field of view than the room
camera, which makes objects look bigger than the room camera will see them from
the same spot; recall is reported *by size*, so it stays comparable, but take
the photographs with the real camera when it is available.

The detector runs with the benchmark's prompts, word for word, and is scored at
the benchmark's thresholds for one false alarm per twenty images per item. Its
thresholds are only valid for those prompts; a room's photo set is far too small
to calibrate its own.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from perception.detection.base import Detection
from perception.detection.huggingface import BENCHMARK_PROMPTS
from perception.evaluation.labels import (
    LabelError,
    StaleLabelsError,
    camera_for,
    find_photos,
    load_labels,
    load_photo,
)
from perception.evaluation.scoring import frame_scale, ground_truth, score_photo, summarise

PROJECT = Path(__file__).resolve().parent.parent
PHOTOS_DIR = PROJECT / "data" / "room_photos"
CACHE_DIR = PROJECT / ".cache" / "room_photos"
RESULTS_FILE = PROJECT / "results" / "room_photos.json"
BENCHMARK_FILE = PROJECT / "results" / "open_vocab_lvis.json"

BENCHMARK_MODEL = "google/owlv2-base-patch16-ensemble"
LOCAL_MODEL = PROJECT / "models" / "owlv2-base-patch16-ensemble"
"""Weights fetched with curl, because the Hub client stalls on the development
laptop's connection. The Hub id is used when this folder is absent."""
FRAME_WIDTH_PX = 1280
OPERATING_POINT = 0.05
"""False alarms per image, per item, at which the benchmark's thresholds were set."""
LOW_SCORE = 0.02
"""Every detection above this is cached, so thresholds can change without re-running the model."""

PROMPTS = BENCHMARK_PROMPTS
"""The benchmark's prompts, word for word. Its thresholds mean nothing for any other wording."""


def default_model() -> str:
    return str(LOCAL_MODEL) if (LOCAL_MODEL / "model.safetensors").exists() else BENCHMARK_MODEL


def benchmark_thresholds(path=BENCHMARK_FILE, model: str = BENCHMARK_MODEL,
                         fp_per_image: float = OPERATING_POINT) -> dict[str, float]:
    """Per-item thresholds the LVIS benchmark calibrated for ``model``."""
    path = Path(path)
    if not path.exists():
        return {}
    measured = json.loads(path.read_text(encoding="utf-8")).get("models", {}).get(model, {})
    thresholds = {}
    for item, category in measured.get("categories", {}).items():
        point = next((p for p in category["points"] if p["fp_per_image"] == fp_per_image), None)
        if point is not None:
            thresholds[item] = point["threshold"]
    return thresholds


def to_frame(image: np.ndarray, frame_width: int = FRAME_WIDTH_PX):
    """A photograph as the deployment camera would frame it. Returns ``(frame, scale)``."""
    import cv2

    scale = frame_scale(image.shape[1], frame_width)
    if scale < 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image, scale


def cache_path(sha256: str, model: str, frame_width: int, cache_dir=CACHE_DIR) -> Path:
    """Detections are cached per photograph *content*, model, frame width and prompts.

    Keying on the photograph's checksum rather than its name means retaking a
    photo under the same file name can never reuse the old picture's
    detections.
    """
    setup = json.dumps([Path(model).name, frame_width, sorted(PROMPTS.items()), LOW_SCORE])
    return Path(cache_dir) / f"{sha256[:20]}_{hashlib.sha256(setup.encode()).hexdigest()[:12]}.json"


def _to_json(detections: list[Detection]) -> list[dict]:
    return [{"label": d.label, "score": round(d.score, 5), "xyxy": [round(float(v), 2) for v in d.bbox_px]}
            for d in detections]


def _from_json(rows: list[dict], camera: str) -> list[Detection]:
    return [Detection(camera_name=camera, label=row["label"], score=row["score"],
                      bbox_px=np.asarray(row["xyxy"], dtype=float), timestamp=0.0) for row in rows]


def build_detector(model: str | None = None, device: str = "cpu"):
    from perception.detection.huggingface import OpenVocabularyDetector

    model = model or default_model()
    # Calibration off: every detection above LOW_SCORE is cached, and the
    # benchmark's thresholds are applied when scoring. Duplicate suppression off
    # too, because the benchmark counted what the model raw-reported; the server
    # suppresses duplicates, so its false alarms can only be fewer than measured
    # here. The reference check stays on, so a broken install fails here rather
    # than filling the cache.
    return OpenVocabularyDetector(
        model_name=model, prompts=dict(PROMPTS), false_alarms_per_image=None,
        score_threshold=LOW_SCORE, device=device, local_files_only=Path(model).exists(), nms_iou=None,
    ).load()


def labelled_photos(photos_dir):
    """``(path, labels, problem)`` for every photograph; labels ``None`` if unusable."""
    rows = []
    for path in find_photos(photos_dir):
        try:
            labels = load_labels(path)
            rows.append((path, labels, None if labels else "not labelled"))
        except StaleLabelsError as error:
            rows.append((path, None, str(error)))
        except LabelError as error:
            rows.append((path, None, str(error)))
    return rows


def detect(photos_dir=PHOTOS_DIR, model: str | None = None, device: str = "cpu",
           frame_width: int = FRAME_WIDTH_PX, detector=None, cache_dir=CACHE_DIR, log=print) -> int:
    """Run the detector over every labelled photograph not already cached. Returns how many ran."""
    model = model or default_model()
    todo = []
    for path, labels, problem in labelled_photos(photos_dir):
        if labels is None:
            log(f"skip {path.name}: {problem}")
        elif not cache_path(labels.sha256, model, frame_width, cache_dir).exists():
            todo.append((path, labels))
    if not todo:
        log("every labelled photograph already has cached detections")
        return 0
    detector = detector or build_detector(model, device)
    for number, (path, labels) in enumerate(todo, start=1):
        frame, _ = to_frame(load_photo(path), frame_width)
        found = detector.detect(frame, camera_for(path, photos_dir), 0.0)
        target = cache_path(labels.sha256, model, frame_width, cache_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"photo": path.name, "detections": _to_json(found)}), encoding="utf-8")
        log(f"[{number}/{len(todo)}] {path.name}: {len(found)} detections above {LOW_SCORE}")
    return len(todo)


def collect(photos_dir=PHOTOS_DIR, model: str | None = None, frame_width: int = FRAME_WIDTH_PX,
            cache_dir=CACHE_DIR):
    """Scored outcomes for every photograph with labels and cached detections, plus what was left out."""
    model = model or default_model()
    outcomes, left_out = [], []
    for path, labels, problem in labelled_photos(photos_dir):
        if labels is None:
            left_out.append({"photo": path.name, "reason": problem})
            continue
        cached = cache_path(labels.sha256, model, frame_width, cache_dir)
        if not cached.exists():
            left_out.append({"photo": path.name, "reason": "no detections yet; run detect"})
            continue
        camera = camera_for(path, photos_dir)
        detections = _from_json(json.loads(cached.read_text(encoding="utf-8"))["detections"], camera)
        outcomes.append(score_photo(labels, detections, frame_scale(labels.width, frame_width), camera))
    return outcomes, left_out


def run(photos_dir=PHOTOS_DIR, model: str | None = None, frame_width: int = FRAME_WIDTH_PX,
        cache_dir=CACHE_DIR, benchmark_file=BENCHMARK_FILE) -> dict:
    """Score whatever has been labelled and detected. Never runs the model itself."""
    photos = find_photos(photos_dir)
    if not photos:
        shown = Path(photos_dir)
        if shown.is_relative_to(PROJECT):
            shown = shown.relative_to(PROJECT)
        return {"available": False, "reason": f"no photographs in {shown.as_posix()}/"}
    thresholds = benchmark_thresholds(benchmark_file)
    if not thresholds:
        return {"available": False, "reason": "no benchmark thresholds in results/open_vocab_lvis.json"}
    outcomes, left_out = collect(photos_dir, model, frame_width, cache_dir)
    if not outcomes:
        reasons = sorted({row["reason"] for row in left_out})
        return {"available": False, "reason": f"{len(photos)} photographs, none scorable yet ({'; '.join(reasons)})"}
    return {
        "available": True,
        "model": Path(model or default_model()).name,
        "frame_width_px": frame_width,
        "operating_point_fp_per_image": OPERATING_POINT,
        "left_out": left_out,
        **summarise(outcomes, thresholds),
    }


def render_review(photos_dir=PHOTOS_DIR, out_dir=None, model: str | None = None,
                  frame_width: int = FRAME_WIDTH_PX, cache_dir=CACHE_DIR) -> int:
    """Each scored photograph with its labels and detections drawn on, for a person to look at.

    Green: found. Red: labelled but missed. Blue: a detection above threshold
    that matched nothing -- a false alarm if the photo's labels are complete.
    """
    import cv2

    from perception.evaluation.scoring import greedy_match

    model = model or default_model()
    out_dir = Path(out_dir or Path(cache_dir) / "review")
    out_dir.mkdir(parents=True, exist_ok=True)
    thresholds = benchmark_thresholds()
    written = 0
    for path, labels, _ in labelled_photos(photos_dir):
        cached = cache_path(labels.sha256, model, frame_width, cache_dir) if labels else None
        if cached is None or not cached.exists():
            continue
        frame, scale = to_frame(load_photo(path), frame_width)
        detections = _from_json(json.loads(cached.read_text(encoding="utf-8"))["detections"], "")
        for item, threshold in thresholds.items():
            truths = [t for t in ground_truth(labels, scale) if t.label == item]
            found = [d for d in detections if d.label == item and d.score >= threshold]
            scores, matched = greedy_match(truths, found)
            for truth, score in zip(truths, scores):
                colour = (0, 200, 0) if score >= threshold else (0, 0, 255)
                x1, y1, x2, y2 = (int(round(v)) for v in truth.bbox_px)
                cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
                cv2.putText(frame, f"{item} {truth.apparent_size_px:.0f}px", (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
            for detection, hit in zip(found, matched):
                if not hit:
                    x1, y1, x2, y2 = (int(round(v)) for v in detection.bbox_px)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 120, 0), 1)
                    cv2.putText(frame, f"{item}? {detection.score:.2f}", (x1, min(frame.shape[0] - 4, y2 + 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 120, 0), 1)
        target = out_dir / f"{camera_for(path, photos_dir) or 'photos'}_{path.stem}.jpg"
        ok, encoded = cv2.imencode(".jpg", frame)
        if ok:
            encoded.tofile(str(target))
            written += 1
    return written


def _percent(value) -> str:
    return "--" if value is None else f"{value * 100:.0f}%"


def format_markdown(results: dict) -> str:
    lines = ["## The detector on photographs of this room", ""]
    if not results.get("available"):
        lines += [
            f"Not measured yet: {results.get('reason', 'unavailable')}. The workflow is in",
            "`experiments/room_photos.py`: photograph the room from each camera position,",
            "then `label`, `detect` and `report`.",
            "",
        ]
        return "\n".join(lines)

    cameras = ", ".join(results["cameras"]) or "one position"
    lines += [
        f"{results['photos']} photographs from {cameras} ({results['complete_photos']} fully labelled), "
        f"{results['model']}, frames scaled to {results['frame_width_px']} px. Thresholds are the LVIS "
        f"benchmark's for {results['operating_point_fp_per_image']} false alarms per image per item; "
        "\"predicted\" is how many of these very objects, at their measured sizes, the benchmark's "
        "recall curves expect to be found.",
        "",
        "| Item | Objects | Found | Recall (95% interval) | Predicted | Chance of finding this few | False alarms per photo |",
        "|---|---|---|---|---|---|---|",
    ]
    worse = []
    for item, entry in results["items"].items():
        if entry.get("threshold") is None or (not entry["n_objects"] and entry.get("false_alarms_per_photo") is None):
            continue
        interval = entry.get("recall_interval")
        recall = "--" if entry.get("recall") is None else (
            f"{_percent(entry['recall'])} ({_percent(interval[0])}–{_percent(interval[1])})")
        chance = "--" if entry.get("p_this_few_or_fewer") is None else f"{entry['p_this_few_or_fewer']:.2f}"
        per_photo = entry.get("false_alarms_per_photo")
        lines.append(
            f"| {item} | {entry['n_objects']} | {entry.get('n_found', '--')} | {recall} | "
            f"{entry.get('predicted_found', 0):.1f} | {chance} | "
            f"{'--' if per_photo is None else f'{per_photo:.2f}'} |"
        )
        if entry.get("p_this_few_or_fewer") is not None and entry["p_this_few_or_fewer"] < 0.05:
            worse.append((item, entry))

    lines += ["", "By apparent size (found / labelled):", "",
              "| Item | <16 px | 16–30 px | 30–55 px | ≥55 px |", "|---|---|---|---|---|"]
    for item, entry in results["items"].items():
        if entry.get("by_size") and entry["n_objects"]:
            cells = [f"{row['found']}/{row['n']}" if row["n"] else "--" for row in entry["by_size"]]
            lines.append(f"| {item} | " + " | ".join(cells) + " |")

    if worse:
        lines += [""]
        for item, entry in worse:
            lines.append(
                f"**{item}: fewer found than the benchmark predicts** — {entry['n_found']} of "
                f"{entry['n_objects']} against {entry['predicted_found']:.1f} expected, a shortfall "
                f"that chance alone explains {entry['p_this_few_or_fewer'] * 100:.1f}% of the time. "
                "The tracker's absence timings for this item, built on the benchmark curve, are optimistic."
            )
    missed = [(item, row) for item, entry in results["items"].items() for row in entry.get("missed", [])]
    if missed:
        lines += ["", "Largest misses, worth looking at first (`review` draws them):", ""]
        lines += [f"- {item}, {row['size_px']:.0f} px, in {row['camera'] + '/' if row['camera'] else ''}"
                  f"{row['photo']} (best score {row['best_score']:.2f})" for item, row in missed[:12]]
    if results.get("left_out"):
        lines += ["", f"{len(results['left_out'])} photographs left out: "
                  + "; ".join(sorted({row['reason'] for row in results['left_out']})) + "."]
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.room_photos", description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("label", "detect", "report", "review"))
    parser.add_argument("--photos", default=str(PHOTOS_DIR), help="folder of photographs, one subfolder per camera")
    parser.add_argument("--model", default=None, help="local weights folder or Hub id (default: OWLv2 B/16)")
    parser.add_argument("--device", default="cpu", help="cpu, or cuda on the deployment GPU")
    parser.add_argument("--frame-width", type=int, default=FRAME_WIDTH_PX)
    options = parser.parse_args(argv)
    photos_dir = Path(options.photos)

    if options.command == "label":
        from perception.evaluation.labeller import run_labeller

        photos = find_photos(photos_dir)
        if not photos:
            print(f"No photographs in {photos_dir}. Put them in <camera position>/ subfolders there.")
            return 1
        saved = run_labeller(photos, photos_dir)
        print(f"saved labels for {saved} photographs")
    elif options.command == "detect":
        detect(photos_dir, options.model, options.device, options.frame_width)
    elif options.command == "report":
        results = run(photos_dir, options.model, options.frame_width)
        if results.get("available"):
            RESULTS_FILE.write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(format_markdown(results))
    else:
        written = render_review(photos_dir, model=options.model, frame_width=options.frame_width)
        print(f"wrote {written} review images to {CACHE_DIR / 'review'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
