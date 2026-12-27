"""Cache frozen OWLv2 box proposals and visual features. No image uploads."""
import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import numpy as np
import torch
from torchvision.ops import box_convert, box_iou, nms
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

checkpoint = "google/owlv2-base-patch16-ensemble"
processor = AutoProcessor.from_pretrained(checkpoint)
model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint).eval().to("cuda",dtype=torch.float16)
prompts = ["eyeglasses", "keys", "wallet", "remote control", "mobile phone"]


@torch.inference_mode()
def features(group):
    result = []
    for i in range(0, len(group), 4):
        batch = group[i:i+4]
        images = [Image.open(work / f"{row[0]}.jpg").convert("RGB") for row in batch]
        inputs = processor(images=images, text=[prompts]*len(images), return_tensors="pt", device="cuda").to("cuda")
        inputs["pixel_values"] = inputs.pixel_values.half()
        out = model(**inputs)
        for j, ((uid, url, gt, exhaustive), image) in enumerate(zip(batch,images)):
            boxes = box_convert(out.pred_boxes[j].float(), "cxcywh", "xyxy") * max(image.size)
            scores = out.logits[j].float().sigmoid()
            base = scores[:, 1]
            # Shared candidate set for both methods, before cross-class competition.
            idx = torch.topk(base, 256).indices
            result.append(dict(uid=uid, gt=torch.tensor(gt,dtype=torch.float32).reshape(-1,4),
                               exhaustive=exhaustive, boxes=boxes[idx].cpu(), base=base[idx].cpu(),
                               wins=(scores[idx].argmax(1)==1).cpu(), x=out.class_embeds[j,idx].cpu()))
    return result


started = time.time()
features_by_split = [features(group) for group in sets]
print([len(group) for group in features_by_split], time.time()-started)
