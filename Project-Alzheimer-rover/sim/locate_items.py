"""What does OWLv2 find in the simulated photos, and where does perception put it?

After item_world.py and run_cameras.sh:

    python locate_items.py [--json ../results/camera_items.json]

OWLv2 looks at each photo once (about 10 s on a laptop CPU; results are cached
in build/items/detections.json, so an interrupted run continues). Its boxes then
go through the production triangulation, tracker and store. Synthetic models:
this tests the chain, not how well OWLv2 recognises real belongings.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SIM = Path(__file__).resolve().parent
PERCEPTION = SIM.parents[1] / "Project-Alzheimer"
sys.path.insert(0, str(PERCEPTION))

from perception.clock import ManualClock  # noqa: E402
from perception.config import RoomConfig  # noqa: E402
from perception.detection.base import Detection  # noqa: E402
from perception.run import build_runtime  # noqa: E402
from perception.storage import ItemStore  # noqa: E402

SWEEPS = 8
NEAR_M = 0.20
"""The assistant's search radius: a position further off than this sends the rover wrong."""


def detect_all(build, plan, model):
    """image name -> detections, running the model only on photos not done yet."""
    path = build / "detections.json"
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    names = [f"{i:02d}_{c}" for i in range(len(plan["placements"])) for c in plan["cameras"]]
    # A re-rendered photo must not be scored with the old one's detections.
    stamp = {n: (build / "images" / f"{n}.png").stat().st_mtime for n in names}
    todo = [n for n in names if n not in done or done[n]["mtime"] != stamp[n]]
    if todo:
        from perception.detection.huggingface import OpenVocabularyDetector

        detector = OpenVocabularyDetector(model_name=str(model), local_files_only=True).load()
        for count, name in enumerate(todo, 1):
            image = cv2.imread(str(build / "images" / f"{name}.png"))
            found = detector.detect(image, name.split("_", 1)[1], 0.0)
            done[name] = {"mtime": stamp[name], "detections": [
                {"label": d.label, "score": round(float(d.score), 4), "box": [round(float(v), 2) for v in d.bbox_px]}
                for d in found]}
            path.write_text(json.dumps(done), encoding="utf-8")
            print(f"{count}/{len(todo)} {name}: " + (", ".join(f"{d.label} {d.score:.2f}" for d in found) or "nothing"),
                  flush=True)
    return {n: done[n]["detections"] for n in names}


class Replay:
    """The detector protocol, answering from the cached model output."""

    def __init__(self, labels, by_camera):
        self.labels, self.by_camera = labels, by_camera

    def detect(self, frame, camera_name, timestamp):
        return [Detection(camera_name, d["label"], d["score"], d["box"], timestamp) for d in self.by_camera[camera_name]]


def locate(config, frames, by_camera):
    """label -> [(position, surface assumed)] from the store, identified or not."""
    clock = ManualClock(1_800_000_000.0)
    labels = tuple(sorted({item.label for item in config.items}))
    with ItemStore(clock=clock) as store:
        runtime = build_runtime(config, detector=Replay(labels, by_camera), sources={}, store=store, clock=clock)
        for _ in range(SWEEPS):
            runtime.pipeline.step(frames, clock.now())
            clock.advance(1.0)
        found = defaultdict(list)
        for item in config.items:
            status = store.where_is(item.item_id)
            if status.position_world is not None:
                found[item.label].append((np.asarray(status.position_world), bool(status.surface_assumed)))
        for label in labels:
            for s in store.unidentified_sightings(label):
                found[label].append((np.asarray(s.position_world), bool(s.surface_assumed)))
        return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", type=Path, default=SIM / "build" / "items")
    parser.add_argument("--model", type=Path, default=PERCEPTION / "models" / "owlv2-base-patch16-ensemble")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    plan = json.loads((args.build / "plan.json").read_text(encoding="utf-8"))
    config = RoomConfig.load(args.build / "room.json")
    detections = detect_all(args.build, plan, args.model)

    views, rows, false_boxes = defaultdict(Counter), [], Counter()
    for index, scene in enumerate(plan["placements"]):
        by_camera = {c: detections[f"{index:02d}_{c}"] for c in plan["cameras"]}
        for name, camera in config.cameras.items():
            pixels = {}
            for label, truth in scene["true"].items():
                pixel, visible = camera.project_one(truth["point"])
                if visible:
                    pixels[label] = pixel
                    views[label]["in view"] += 1
            for d in by_camera[name]:
                x0, y0, x1, y1 = d["box"]
                hit = d["label"] in pixels and x0 - 10 <= pixels[d["label"]][0] <= x1 + 10 \
                    and y0 - 10 <= pixels[d["label"]][1] <= y1 + 10
                if hit:
                    views[d["label"]]["recognised"] += 1
                else:
                    false_boxes[d["label"]] += 1
        frames = {c: cv2.imread(str(args.build / "images" / f"{index:02d}_{c}.png")) for c in plan["cameras"]}
        found = locate(config, frames, by_camera)
        for label, truth in scene["true"].items():
            errors = [(float(np.linalg.norm(p[:2] - truth["point"][:2])), assumed) for p, assumed in found[label]]
            rows.append({"scene": index, "item": label, "surface": truth["surface"],
                         "answers": [{"floor_plan_error_cm": round(e * 100, 1), "surface_assumed": a} for e, a in errors]})

    summary = {}
    for label in plan["placements"][0]["true"]:
        mine = [r for r in rows if r["item"] == label]
        # Only triangulated positions can send the rover anywhere (assistant/area.py).
        firm = [[a["floor_plan_error_cm"] for a in r["answers"] if not a["surface_assumed"]] for r in mine]
        good = [min(f) for f in firm if f and min(f) <= NEAR_M * 100]
        summary[label] = {
            "views": views[label]["in view"], "recognised": views[label]["recognised"],
            "false_boxes": false_boxes[label], "scenes": len(mine), "located": len(good),
            "wrong_positions": sum(e > NEAR_M * 100 for f in firm for e in f),
            "median_error_cm": round(float(np.median(good)), 1) if good else None}
        print(f"{label:8} {summary[label]}")
    if args.json:
        args.json.write_text(json.dumps({"image_width": plan["width"], "seed": plan["seed"], "summary": summary,
                                         "items": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
