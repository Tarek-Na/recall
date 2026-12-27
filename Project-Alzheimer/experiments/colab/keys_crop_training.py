"""Paired RF-DETR experiment. Run after keys_setup, keys_data and keys_holdout_split."""
import gc
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from PIL import Image
from rfdetr import RFDETRSmall


def crop_example(image, boxes, rng):
    """Crop around one small key and clip every visible box into the new frame."""
    width, height = image.size
    eligible = [box for box in boxes if max(box[2]-box[0], box[3]-box[1]) < .22*min(width,height)]
    if not eligible:
        return image, boxes
    x0,y0,x1,y1 = rng.choice(eligible)
    side = round(min(width,height)*rng.uniform(.42,.62))
    x = min(max(0, round((x0+x1)/2 - side*rng.uniform(.35,.65))), width-side)
    y = min(max(0, round((y0+y1)/2 - side*rng.uniform(.35,.65))), height-side)
    clipped = []
    for a,b,c,d in boxes:
        left,top = max(0,a-x),max(0,b-y)
        right,bottom = min(side,c-x),min(side,d-y)
        if right > left and bottom > top:
            clipped.append([left,top,right,bottom])
    return image.crop((x,y,x+side,y+side)), clipped


def write_split(directory, samples, crop=False):
    directory.mkdir(parents=True,exist_ok=True)
    catalog = dict(images=[],annotations=[],categories=[dict(id=1,name="keys",supercategory="object")])
    changed = 0
    for uid, _, boxes, _ in samples:
        source = work/f"{uid}.jpg"
        target = directory/source.name
        with Image.open(source) as image:
            if crop and boxes and random.Random(uid+72).random() < .6:
                patch,boxes = crop_example(image,boxes,random.Random(uid))
            else:
                patch = image
            width,height = patch.size
            if target.exists() or target.is_symlink():
                target.unlink()
            if patch is image:
                target.symlink_to(source)
            else:
                patch.save(target,quality=96)
                changed += 1
        catalog["images"].append(dict(id=uid,file_name=target.name,width=width,height=height))
        for x0,y0,x1,y1 in boxes:
            x0,y0,x1,y1=max(x0,0),max(y0,0),min(x1,width),min(y1,height)
            w,h=x1-x0,y1-y0
            if w>0 and h>0:
                catalog["annotations"].append(dict(id=len(catalog["annotations"])+1,
                    image_id=uid,category_id=1,bbox=[x0,y0,w,h],area=w*h,iscrowd=0))
    (directory/"_annotations.coco.json").write_text(json.dumps(catalog))
    return changed


def fit(variant):
    fitting = [row for row in sets[0] if row[3]]
    validation = [row for row in sets[1] if row[3]]
    assert {r[0] for r in fitting+validation}.isdisjoint(r[0] for r in sets[2])
    dataset = work/f"dataset_{variant}"
    output = work/f"rf_{variant}"
    changed = write_split(dataset/"train", fitting, crop=variant=="crops")
    write_split(dataset/"valid",validation)
    print(variant, len(fitting),len(validation),changed,"crops",flush=True)
    checkpoint = output/"checkpoint_best_total.pth"
    if not checkpoint.exists():
        detector = RFDETRSmall(resolution=640)
        detector.train(dataset_dir=str(dataset),output_dir=str(output),epochs=6,
                       batch_size=4,grad_accum_steps=2,num_workers=2,run_test=False,
                       seed=72,multi_scale=False,tensorboard=False,wandb=False,progress_bar=False)
        del detector
    gc.collect()
    torch.cuda.empty_cache()
    assert checkpoint.is_file()
    return checkpoint


def predict_model(checkpoint):
    model = RFDETRSmall(pretrain_weights=str(checkpoint),resolution=640,num_classes=1)
    assert list(model.class_names)==["keys"]
    def predict(image):
        detections = model.predict(image,threshold=.02)
        selected = detections.class_id == 0
        return (torch.tensor(detections.xyxy[selected],dtype=torch.float32),
                torch.tensor(detections.confidence[selected],dtype=torch.float32))
    return predict


def run_variant(variant):
    checkpoint = fit(variant)
    results = compare_detector(predict_model(checkpoint),f"rf_{variant}")
    gc.collect()
    torch.cuda.empty_cache()
    return results
