"""Small deterministic LVIS v1 validation subset for CPU pilot experiments.

Use only public COCO image IDs in the archive. No home files or network uploads.
Splits are by image. These are development splits, not a new LVIS test result.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from random import Random
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import numpy as np

CACHE = Path(".cache/recall_lvis")
ARCHIVE = Path(".cache/lvis_v1_val.json.zip")
CATEGORIES = {"keys": 605, "person": 793}


def index():
    with ZipFile(ARCHIVE) as z, z.open("lvis_v1_val.json") as f:
        data = json.load(f)
    boxes = defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"] in CATEGORIES.values():
            x, y, w, h = a["bbox"]
            boxes[a["image_id"], a["category_id"]].append([x, y, x+w, y+h])
    subset = {}
    for label, category in CATEGORIES.items():
        rng = Random(42)
        pos, neg = [], []
        for image in sorted(data["images"], key=lambda im: im["id"]):
            image_id = image["id"]
            if category in image["not_exhaustive_category_ids"]:
                continue
            split = image["coco_url"].split("/")[-2]
            if split not in ("train2017", "val2017"):
                continue
            gt = boxes.get((image_id, category), [])
            row = dict(id=image_id, split=split, boxes=gt)
            if gt:
                pos.append(row)
            elif category in image["neg_category_ids"]:
                neg.append(row)
        rng.shuffle(pos)
        rng.shuffle(neg)
        print(label, len(pos), "positive,", len(neg), "verified absent")
        subset[label] = pos[:60] + neg[:60]
    return subset


def download(row):
    path = CACHE / f"{row['id']}.jpg"
    if path.exists():
        return
    url = f"https://s3.amazonaws.com/images.cocodataset.org/{row['split']}/{row['id']:012d}.jpg"
    for _ in range(3):
        try:
            with urlopen(url, timeout=20) as response:
                blob = response.read()
            if cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR) is not None:
                path.write_bytes(blob)
                return
        except OSError:
            continue
    print("unavailable", row["id"])


def rows(label):
    records = json.loads((CACHE / "index.json").read_text())[label]
    for row in records:
        path = CACHE / f"{row['id']}.jpg"
        if path.exists():
            yield row, cv2.imread(str(path))


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = CACHE / "index.json"
    if not manifest.exists():
        manifest.write_text(json.dumps(index()))
    images = {r["id"]: r for group in json.loads(manifest.read_text()).values() for r in group}
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(download, images.values()))
