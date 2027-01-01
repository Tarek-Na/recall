"""How often does the system find an item, and is it ever confidently wrong?

After benchmark_world.py and run_cameras.sh (CAMERA_SCENE=benchmark):

    python benchmark.py [--json ../results/benchmark.json]

Every layout is asked for all five items in a tidy and a cluttered room, under
three image qualities applied to the same photos. One item is always missing.
The answer comes from the production pipeline and assistant. This scores where
the rover would be sent, not the drive. Detections are cached, so an
interrupted run continues.
"""
import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM))

from demo import ROOT, SIZES, WORDS, resting_on, understand  # noqa: E402  (also puts the projects on the path)
from fast_owl import FastOwl  # noqa: E402
from perception.config import ItemConfig, RoomConfig  # noqa: E402

BUILD = SIM / "build" / "benchmark"
NEAR_M = 0.20
"""The assistant's search radius. Further off than this counts as a wrong place."""


def clear(image, rng):
    return image


def dim(image, rng):
    """An evening room: a fifth of the light, then the camera's gain and its grain."""
    light = (image.astype(np.float32) / 255) ** 2.2 * 0.2
    electrons = rng.poisson(light * 400) / 400 + rng.normal(0, 0.012, image.shape)
    return (np.clip(electrons * 2.5, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def blurry(image, rng):
    """Slightly out of focus, then compressed hard, as a cheap video stream is."""
    soft = cv2.GaussianBlur(image, (0, 0), 2.0)
    return cv2.imdecode(cv2.imencode(".jpg", soft, [cv2.IMWRITE_JPEG_QUALITY, 25])[1], cv2.IMREAD_COLOR)


QUALITY = {"clear": clear, "dim": dim, "blurry": blurry}


def detect(plan, limit, qualities):
    path = BUILD / "detections.json"
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    # Clear photos of every scene first, so a partial run is still balanced.
    todo = [(quality, index, camera) for quality in qualities for index in range(len(plan["placements"]))
            for camera in plan["cameras"]]
    todo = [(q, i, c) for q, i, c in todo
            if done.get(f"{q}/{i:02d}_{c}", {}).get("mtime") != (BUILD / "images" / f"{i:02d}_{c}.png").stat().st_mtime]
    if not todo:
        return done
    owl = FastOwl(ROOT / "Project-Alzheimer" / "models" / "owlv2-base-patch16-ensemble", WORDS, SIM / "build" / "owl")
    started = time.time()
    for count, (quality, index, camera) in enumerate(todo[:limit], 1):
        source = BUILD / "images" / f"{index:02d}_{camera}.png"
        rng = np.random.default_rng([index, plan["cameras"].index(camera)])
        image = QUALITY[quality](cv2.imread(str(source)), rng)
        if index < 2 and camera == plan["cameras"][0]:
            cv2.imwrite(str(BUILD / f"example_{quality}_{index}.jpg"), cv2.resize(image, None, fx=0.4, fy=0.4))
        done[f"{quality}/{source.stem}"] = {"mtime": source.stat().st_mtime, "found": owl.look(image)}
        if count % 10 == 0 or count == len(todo[:limit]):
            partial = path.with_suffix(".tmp")
            partial.write_text(json.dumps(done), encoding="utf-8")
            partial.replace(path)
            each = (time.time() - started) / count
            print(f"{count}/{len(todo)} photos, {each:.1f} s each, {(len(todo) - count) * each / 60:.0f} min left", flush=True)
    return done


def interval(hits, total):
    """95% Wilson interval, in percent."""
    if not total:
        return None
    p, z = hits / total, 1.96
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [round(100 * (centre - half)), round(100 * (centre + half))]


def answer_surface(room_file, area):
    if area.surface_name:
        return area.surface_name
    try:
        return resting_on(room_file, *area.centre_xy, area.height_m)
    except ValueError:
        # An estimate outside the room can have no support underneath it.
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path)
    parser.add_argument("--limit", type=int, help="look at this many photos, then score what is complete")
    parser.add_argument("--no-size-check", action="store_true", help="score as if the items had not been measured")
    parser.add_argument("--quality", nargs="+", choices=QUALITY, default=list(QUALITY))
    parser.add_argument("--scene", default="benchmark", help="folder under build/, as CAMERA_SCENE and benchmark_world.py --out")
    args = parser.parse_args()
    global BUILD
    BUILD = SIM / "build" / args.scene
    plan = json.loads((BUILD / "plan.json").read_text(encoding="utf-8"))
    found = detect(plan, args.limit, args.quality)

    config = RoomConfig.load(BUILD / "room.json")
    config = replace(config, detector=None, items=[
        ItemConfig(item_id=n, label=n, display_name=f"your {n}", unique_in_home=True,
                   size_m=None if args.no_size_check else SIZES[n]) for n in WORDS])
    blank = {c: np.zeros((1520, 2688, 3), np.uint8) for c in plan["cameras"]}
    rows = []
    for quality in args.quality:
        for index, scene in enumerate(plan["placements"]):
            keys = {c: f"{quality}/{index:02d}_{c}" for c in plan["cameras"]}
            if any(k not in found for k in keys.values()):
                continue
            by_camera = {c: found[k]["found"] for c, k in keys.items()}
            for item in WORDS:
                response = understand(f"Where is my {item}?", config, by_camera, blank)
                truth = scene["true"].get(item)
                error = None
                if response.area is None:
                    result = "declined" if truth else "correctly said no"
                elif truth is None:
                    result = "sent for a missing item"
                else:
                    error = math.dist(response.area.centre_xy, truth[:2])
                    result = "right place" if error <= NEAR_M else "wrong place"
                rows.append({"room": scene["room"], "quality": quality, "layout": scene["layout"], "item": item,
                             "result": result, "error_cm": None if error is None else round(error * 100, 1),
                             "sent_to": None if response.area is None else [round(float(v), 2) for v in response.area.centre_xy],
                             "surface": None if response.area is None else answer_surface(BUILD / "room.json", response.area),
                             "cameras": sum(any(d["label"] == item for d in ds) for ds in by_camera.values())})

    groups = defaultdict(list)
    for row in rows:
        groups[row["room"], row["quality"]].append(row)
    summary = []
    for (room, quality), mine in groups.items():
        count = Counter(r["result"] for r in mine)
        present = count["right place"] + count["wrong place"] + count["declined"]
        absent = count["correctly said no"] + count["sent for a missing item"]
        summary.append({
            "room": room, "quality": quality, "present": present, "right_place": count["right place"],
            "right_place_95": interval(count["right place"], present), "declined": count["declined"],
            "wrong_place": count["wrong place"], "missing": absent, "sent_for_missing": count["sent for a missing item"],
            "median_error_cm": round(float(np.median([r["error_cm"] for r in mine if r["result"] == "right place"] or [np.nan])), 1),
            "per_item": {n: f"{sum(r['result'] == 'right place' for r in mine if r['item'] == n)}/"
                            f"{sum(r['item'] == n and r['result'] not in ('correctly said no', 'sent for a missing item') for r in mine)}"
                         for n in WORDS}})
        s = summary[-1]
        print(f"{room:9} {quality:6} right {s['right_place']}/{present} {s['right_place_95']}%  declined {s['declined']}  "
              f"WRONG {s['wrong_place']}  sent for missing {s['sent_for_missing']}/{absent}  "
              f"median {s['median_error_cm']} cm  {s['per_item']}")
    for row in rows:
        if row["result"] in ("wrong place", "sent for a missing item"):
            print("  bad:", row)
    if args.json:
        args.json.write_text(json.dumps({"seed": plan["seed"], "summary": summary, "questions": rows}, indent=1) + "\n",
                             encoding="utf-8")


if __name__ == "__main__":
    main()
