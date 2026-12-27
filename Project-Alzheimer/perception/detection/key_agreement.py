"""Experimental key-only detector for the LVIS pilot. No implicit downloads."""
from pathlib import Path
import math

import numpy as np

from .base import Detection


def agreement_scores(boxes, scores, owl_boxes, owl_scores):
    """Geometric mean of a proposed key score and its best overlapping OWL evidence."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    other = np.asarray(owl_boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    confidence = np.asarray(owl_scores, dtype=float).reshape(-1)
    if len(scores) != len(boxes) or len(confidence) != len(other):
        raise ValueError("One score required per box")
    for coords, values in ((boxes, scores), (other, confidence)):
        if (not np.isfinite(coords).all() or not np.isfinite(values).all()
                or np.any((values < 0) | (values > 1)) or (coords[:, 2:] < coords[:, :2]).any()):
            raise ValueError("Invalid object proposal")
    if not len(other):
        return np.zeros(len(boxes))
    lo = np.maximum(boxes[:, None, :2], other[:, :2])
    hi = np.minimum(boxes[:, None, 2:], other[:, 2:])
    common = np.maximum(hi-lo, 0).prod(axis=2)
    area = (boxes[:, 2:]-boxes[:, :2]).prod(axis=1)
    other_area = (other[:, 2:]-other[:, :2]).prod(axis=1)
    union = area[:, None] + other_area - common
    iou = np.divide(common, union, out=np.zeros_like(common), where=union > 0)
    return np.sqrt(scores * (iou * confidence).max(axis=1))


class KeyAgreementDetector:
    """Use the two local checkpoints exported by the GPU notebook."""
    labels = ("keys",)
    prompts = ["eyeglasses", "keys", "wallet", "remote control", "mobile phone"]

    def __init__(self, owl_folder, specialist_path, *, device="cuda", threshold=.447764277458191):
        self.owl_folder = Path(owl_folder)
        self.specialist_path = Path(specialist_path)
        self.device = device
        if not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("Invalid key threshold")
        self.threshold = threshold
        self.net = None

    def load(self):
        import torch
        from safetensors.torch import load_file
        from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

        if not self.specialist_path.is_file() or not self.owl_folder.is_dir():
            raise FileNotFoundError("Supply a complete specialist export and a local OWLv2 folder")
        self.processor = AutoProcessor.from_pretrained(self.owl_folder, local_files_only=True)
        self.owl = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.owl_folder, local_files_only=True).eval().to(self.device)
        if self.device.startswith("cuda"):
            self.owl.half()
        net = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, min_size=640,
                                         max_size=1056, box_score_thresh=.001, box_nms_thresh=.5)
        net.roi_heads.box_predictor = FastRCNNPredictor(net.roi_heads.box_predictor.cls_score.in_features, 2)
        net.load_state_dict(load_file(str(self.specialist_path)), strict=True)
        self.net = net.eval().to(self.device)
        return self

    def detect(self, frame, camera_name, timestamp):
        if self.net is None:
            raise RuntimeError("Load both local models first")
        import torch
        from PIL import Image
        from torchvision.ops import box_convert
        from torchvision.transforms.functional import pil_to_tensor

        image = Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1]))
        inputs = self.processor(images=[image], text=[self.prompts], return_tensors="pt",
                                device=self.device).to(self.device)
        inputs["pixel_values"] = inputs.pixel_values.to(self.owl.dtype)
        with torch.inference_mode():
            output = self.owl(**inputs)
            scores = output.logits[0, :, 1].float().sigmoid()
            idx = scores.topk(256).indices
            boxes = box_convert(output.pred_boxes[0, idx].float(), "cxcywh", "xyxy") * max(image.size)
            prediction = self.net([pil_to_tensor(image).to(self.device).float()/255.])[0]
            candidate_boxes = prediction["boxes"].cpu().numpy()
            combined = agreement_scores(candidate_boxes, prediction["scores"].cpu().numpy(),
                                        boxes.cpu().numpy(), scores[idx].cpu().numpy())
        return [Detection(camera_name, "keys", float(score), box, timestamp,
                          metadata={"model": "owlv2_frcnn_pilot"})
                for box, score in zip(candidate_boxes, combined) if score >= self.threshold]
