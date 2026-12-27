"""Zero-shot comparison on Recall's public LVIS splits. Run after keys_crop_scoring."""
import gc
import json
import os
from time import perf_counter

import torch
from PIL import Image, ImageDraw
from torchvision.ops import box_convert, box_iou, nms
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
PROMPTS = ["eyeglasses", "keys", "wallet", "remote control", "mobile phone"]


def open_detector(checkpoint):
    processor = AutoProcessor.from_pretrained(checkpoint)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint).eval().cuda()
    owl = "owlv2" in checkpoint
    if owl:
        model.half()

    @torch.inference_mode()
    def predict(image):
        query = [PROMPTS] if owl else "keys."
        inputs = processor(images=image, text=query, return_tensors="pt").to("cuda")
        if owl:
            inputs["pixel_values"] = inputs.pixel_values.half()
        with torch.autocast("cuda", dtype=torch.float16):
            output = model(**inputs)
        scores, labels = output.logits[0].float().sigmoid().max(dim=1)
        selected = scores >= .02
        if owl:
            selected &= labels == 1
        boxes = box_convert(output.pred_boxes[0, selected].float(), "cxcywh", "xyxy")
        boxes *= max(image.size) if owl else boxes.new_tensor(image.size*2)
        return boxes.cpu(), scores[selected].cpu()
    return predict


def screen(checkpoint, predict=None):
    name = checkpoint.split("/")[-1]
    if predict is None:
        predict = open_detector(checkpoint)
    file = work/f"screen_{name}.json"
    results = json.loads(file.read_text()) if file.exists() else {}
    if results:
        cutoff = results["cutoff"]
    for phase, subset in (("calibration", sets[1]), ("reserved", sets[2]),
                          ("negatives", train_neg[80:200]), ("masked", sets[2])):
        if phase in results and (phase in ("calibration", "negatives") or "small_hits" in results[phase]):
            continue
        records, seconds = [], []
        sizes = []
        for uid, _, gt, exhaustive in subset:
            if phase == "masked" and not gt:
                continue
            path = work/f"{uid}.jpg"
            if not path.is_file():
                if phase != "negatives":
                    raise FileNotFoundError(path)
                continue
            with Image.open(path) as photo:
                image = photo.convert("RGB")
            if phase == "masked":
                draw = ImageDraw.Draw(image)
                for x,y,right,bottom in gt:
                    draw.rectangle((x,y,right,y+.25*(bottom-y)), fill=(110,110,110))
            start = perf_counter()
            boxes, scores = predict(image)
            seconds.append(perf_counter()-start)
            keep = nms(boxes, scores, .5)
            truth = torch.tensor(gt,dtype=torch.float32).reshape(-1,4)
            sizes.append(max(image.size))
            records.append((truth,scores[keep],boxes[keep],exhaustive))
        if phase == "calibration":
            cutoff = find_cutoff(records)
            results["cutoff"] = cutoff
        results[phase] = counts_at_threshold(records,cutoff)
        if phase in ("reserved", "masked"):
            small_total = small_hits = 0
            for (truth, scores, boxes, _), scale in zip(records, sizes):
                small = (truth[:, 2:] - truth[:, :2]).prod(1).sqrt() * 640 / scale < 32
                small_total += int(small.sum())
                if not len(truth):
                    continue
                overlap = box_iou(boxes, truth)
                for i in scores.argsort(descending=True).tolist():
                    if scores[i] < cutoff:
                        break
                    quality, j = overlap[i].max(0)
                    if quality >= .5:
                        small_hits += int(small[j])
                        overlap[:, j] = -1
            results[phase].update(small_total=small_total, small_hits=small_hits)
        if phase == "reserved":
            results["seconds"] = sum(seconds)/len(seconds)
    file.write_text(json.dumps(results,indent=2))
    print(name,json.dumps(results),flush=True)
    del predict
    gc.collect()
    torch.cuda.empty_cache()
    return results


if "detector" in globals():
    del detector
if "rf_specialist" in globals():
    del rf_specialist
gc.collect()
torch.cuda.empty_cache()
