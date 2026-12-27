"""Grounding DINO zero-shot comparison on the Recall key holdout."""
from pathlib import Path
import gc
import json
from time import perf_counter

from PIL import Image
import torch
from torchvision.ops import box_convert, nms
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection


def compare_detector(predict, name):
    def collect(split):
        records, seconds = [], []
        for uid, _, gt, exhaustive in split:
            with Image.open(work / f"{uid}.jpg") as photo:
                image = photo.convert("RGB")
            start = perf_counter()
            boxes, scores = predict(image)
            seconds.append(perf_counter() - start)
            keep = nms(boxes, scores, .5)
            records.append((torch.tensor(gt, dtype=torch.float32).reshape(-1,4),
                            scores[keep], boxes[keep], exhaustive))
        return records, seconds

    calibration, _ = collect(sets[1])
    threshold = find_cutoff(calibration)
    heldout, seconds = collect(sets[2])
    result = dict(model=name, cutoff=threshold, calibration=counts_at_threshold(calibration,threshold),
                  holdout=counts_at_threshold(heldout,threshold), seconds_per_image=sum(seconds)/len(seconds))
    print(json.dumps(result), flush=True)
    (work/f"{name}.json").write_text(json.dumps(result, indent=2))
    return result


def grounding_dino(checkpoint):
    pre = AutoProcessor.from_pretrained(checkpoint)
    net = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint).eval().cuda()

    @torch.inference_mode()
    def predict(image):
        inputs = pre(images=image, text="keys.", return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = net(**inputs)
        scores = outputs.logits.float().sigmoid()[0].amax(1)
        boxes = box_convert(outputs.pred_boxes[0].float(), "cxcywh", "xyxy")
        boxes *= boxes.new_tensor(image.size * 2)
        selected = scores >= .02
        return boxes[selected].cpu(), scores[selected].cpu()

    result = compare_detector(predict, checkpoint.rsplit("/",1)[-1])
    del predict, net, pre
    gc.collect()
    torch.cuda.empty_cache()
    return result


for checkpoint in ("IDEA-Research/grounding-dino-tiny", "IDEA-Research/grounding-dino-base"):
    grounding_dino(checkpoint)
