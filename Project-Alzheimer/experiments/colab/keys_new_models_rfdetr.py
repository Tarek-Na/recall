"""Fine-tune RF-DETR Small for keys without exposing reserved labels to training."""
import gc
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch
from rfdetr import RFDETRSmall


def write_split(directory, samples):
    directory.mkdir(parents=True, exist_ok=True)
    catalog = dict(images=[], annotations=[], categories=[dict(id=1, name="keys", supercategory="object")])
    for uid, _, boxes, _ in samples:
        source = work / f"{uid}.jpg"
        target = directory / source.name
        if not target.exists():
            target.symlink_to(source)
        with Image.open(source) as image:
            width,height = image.size
        catalog["images"].append(dict(id=uid, file_name=source.name, width=width, height=height))
        for x0,y0,x1,y1 in boxes:
            x0,y0,x1,y1=max(x0,0),max(y0,0),min(x1,width),min(y1,height)
            w,h=x1-x0,y1-y0
            if w > 0 and h > 0:
                catalog["annotations"].append(dict(id=len(catalog["annotations"])+1,
                    image_id=uid, category_id=1, bbox=[x0,y0,w,h], area=w*h, iscrowd=0))
    (directory/"_annotations.coco.json").write_text(json.dumps(catalog))


def train_rfdetr():
    dataset = work/"rfdetr_keys_dataset"
    fitting = [row for row in sets[0] if row[3]]
    validation = [row for row in sets[1] if row[3]]
    assert {r[0] for r in fitting+validation}.isdisjoint(r[0] for r in sets[2])
    write_split(dataset/"train",fitting)
    write_split(dataset/"valid",validation)
    # The trainer's optional test pass is disabled. Evaluation is performed
    # separately using the public holdout at a frozen calibration cutoff.
    output = work/"rfdetr_keys_v1"
    print("RF-DETR train/validation images",len(fitting),len(validation),flush=True)
    specialist = RFDETRSmall(resolution=640)
    start = perf_counter()
    specialist.train(dataset_dir=str(dataset), output_dir=str(output), epochs=6,
                     batch_size=4, grad_accum_steps=2, num_workers=2, run_test=False,
                     seed=72, multi_scale=False, tensorboard=False, wandb=False,
                     progress_bar=False)
    print("RF-DETR training seconds",perf_counter()-start,flush=True)
    checkpoint = output/"checkpoint_best_total.pth"
    if checkpoint.exists():
        specialist = RFDETRSmall(pretrain_weights=str(checkpoint), resolution=640, num_classes=1)
    if list(specialist.class_names) != ["keys"]:
        raise ValueError("Expected a single trained key category")
    return specialist


# Release OWLv2 from the earlier experiment before fitting.
if "model" in globals():
    del model
if "net" in globals():
    del net
gc.collect()
torch.cuda.empty_cache()
rf_specialist = train_rfdetr()


def rf_predict(image):
    detections = rf_specialist.predict(image, threshold=.02)
    # The Roboflow-format loader remaps the single category to index zero.
    keep = detections.class_id == 0
    return torch.tensor(detections.xyxy[keep], dtype=torch.float32), torch.tensor(detections.confidence[keep], dtype=torch.float32)


rf_result = compare_detector(rf_predict,"rfdetr-small-640")
