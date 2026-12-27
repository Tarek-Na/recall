"""Train RF-DETR Large and compare single and mirrored-image inference."""
import gc

import torch
from PIL import Image
from rfdetr import RFDETRLarge
from torchvision.ops import box_iou, nms


def train_large():
    output = work / "rf_large"
    checkpoint = output / "checkpoint_best_total.pth"
    if checkpoint.is_file():
        return checkpoint
    dataset = work / "dataset_full"
    fitting = [row for row in sets[0] if row[3]]
    validation = [row for row in sets[1] if row[3]]
    assert {r[0] for r in fitting + validation}.isdisjoint(r[0] for r in sets[2])
    write_split(dataset / "train", fitting)
    write_split(dataset / "valid", validation)
    model = RFDETRLarge(resolution=640)
    model.train(dataset_dir=str(dataset), output_dir=str(output), epochs=6,
                batch_size=2, grad_accum_steps=4, num_workers=2, run_test=False,
                seed=72, multi_scale=False, tensorboard=False, wandb=False,
                progress_bar=False)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def large_predictor(checkpoint):
    model = RFDETRLarge(pretrain_weights=str(checkpoint), resolution=640, num_classes=1)
    assert list(model.class_names) == ["keys"]

    def predict(image):
        detections = model.predict(image, threshold=.02)
        keep = detections.class_id == 0
        return (torch.tensor(detections.xyxy[keep], dtype=torch.float32),
                torch.tensor(detections.confidence[keep], dtype=torch.float32))
    return predict


def mirrored_predictor(predict):
    """Require a matching box after undoing the horizontal flip."""
    def paired(image):
        boxes, scores = predict(image)
        other, confidence = predict(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        if not len(boxes) or not len(other):
            return boxes[:0], scores[:0]
        other[:, [0, 2]] = image.width - other[:, [2, 0]]
        keep = nms(other, confidence, .5)
        overlap = box_iou(boxes, other[keep])
        support = (overlap * confidence[keep]).masked_fill(overlap < .5, 0).amax(dim=1)
        matched = support > 0
        return boxes[matched], (scores[matched] * support[matched]).sqrt()
    return paired


def evaluate_large():
    predict = large_predictor(train_large())
    single = screen("rf_large", predict)
    paired = screen("rf_large_mirror", mirrored_predictor(predict))
    return single, paired


large_result, mirror_result = evaluate_large()
