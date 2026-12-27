"""Read LVIS JSON arrays incrementally to stay within a free runtime's memory."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import random
from PIL import Image
import re


def rows(z, field):
    with z.open(z.namelist()[0]) as f:
        buffer = b''
        marker = re.compile(b'"' + field.encode() + rb'"\s*:\s*\[')
        while True:
            chunk = f.read(2**20)
            if not chunk:
                raise ValueError(field)
            buffer = buffer[-64:] + chunk
            match = marker.search(buffer)
            if match:
                buffer = buffer[match.end():]
                break
        import io
        reader = io.TextIOWrapper(f, encoding="utf-8")
        text = buffer.decode("utf-8")
        decoder = json.JSONDecoder()
        offset = 0
        while True:
            if len(text) - offset < 100000:
                text = text[offset:] + reader.read(2**20)
                offset = 0
            while text[offset] in " ,\r\n\t":
                offset += 1
            if text[offset] == "]":
                return
            try:
                row, offset = decoder.raw_decode(text, offset)
            except json.JSONDecodeError:
                extra = reader.read(2**20)
                if not extra:
                    raise
                text += extra
                continue
            yield row


def collect(split):
    boxes = defaultdict(list)
    positive, negative = [], []
    with zipfile.ZipFile(work / f'lvis_v1_{split}.json.zip') as z:
        for a in rows(z, "annotations"):
            if a["category_id"] == 605:
                x,y,w,h = a["bbox"]
                boxes[a["image_id"]].append([x,y,x+w,y+h])
        for image in rows(z, "images"):
            key = image["id"]
            url = "https://s3.amazonaws.com/images.cocodataset.org/" + "/".join(image["coco_url"].split("/")[-2:])
            entry = (key, url, boxes.get(key, []), 605 not in image["not_exhaustive_category_ids"])
            if key in boxes:
                positive.append(entry)
            elif 605 in image["neg_category_ids"]:
                negative.append(entry)
    rng = random.Random(42)
    rng.shuffle(positive)
    rng.shuffle(negative)
    print(split, len(positive), len(negative),sum(len(row[2]) for row in positive))
    return positive, negative


def fetch(row):
    path = work / f"{row[0]}.jpg"
    for _ in range(3):
        try:
            if not path.exists():
                urlretrieve(row[1], path)
            with Image.open(path) as im:
                im.load()
            return row
        except OSError:
            path.unlink(missing_ok=True)
    return None


train_pos, train_neg = collect("train")
val_pos, val_neg = collect("val")
groups = [train_pos[:320]+train_neg[:80], val_pos[::2]+val_neg[::2], val_pos[1::2]+val_neg[1::2]]
with ThreadPoolExecutor(10) as pool:
    sets = [[r for r in pool.map(fetch, group) if r] for group in groups]
print("loaded", list(map(len,sets)))
assert len({r[0] for group in sets for r in group}) == sum(map(len, sets))
