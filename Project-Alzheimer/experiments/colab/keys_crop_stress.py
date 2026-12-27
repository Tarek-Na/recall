"""Evaluate both RF-DETR checkpoints on paired occlusion and new negatives."""
from PIL import ImageDraw
from collections import defaultdict


def stress_test(variant):
    predictor = (agreement_predictor() if variant == 'agreement' else
                 predict_model(work/f"rf_{variant}"/"checkpoint_best_total.pth"))
    threshold = json.loads((work/f"rf_{variant}.json").read_text())["cutoff"]
    negative_pool = train_neg[80:200]
    assert {r[0] for r in negative_pool}.isdisjoint(r[0] for group in sets for r in group)
    with ThreadPoolExecutor(10) as pool:
        negatives = [r for r in pool.map(fetch,negative_pool) if r]
    counts = defaultdict(int)
    for uid, _, ground_truth, _ in sets[2]:
        if not ground_truth:
            continue
        with Image.open(work/f"{uid}.jpg") as photo:
            original = photo.convert("RGB")
        masked = original.copy()
        draw = ImageDraw.Draw(masked)
        for x,y,right,bottom in ground_truth:
            draw.rectangle((x,y,right,y+.25*(bottom-y)), fill=(110,110,110))
        truth = torch.tensor(ground_truth,dtype=torch.float32)
        # Equivalent square size at the 640px model input.
        small = ((truth[:,2]-truth[:,0])*(truth[:,3]-truth[:,1])).sqrt()*640/max(original.size) < 32
        counts["small_total"] += int(small.sum())
        for name, image in (("original", original), ("occluded", masked)):
            boxes,scores = predictor(image)
            keep = nms(boxes,scores,.5)
            overlap = box_iou(boxes[keep],truth)
            matched = set()
            for i,score in enumerate(scores[keep]):
                if score < threshold:
                    break
                best = int(overlap[i].argmax())
                if overlap[i,best] >= .5:
                    matched.add(best)
                    overlap[:,best] = -1
            counts[name] += len(matched)
            counts[name+"_small"] += sum(bool(small[j]) for j in matched)
    for uid, _, _, _ in negatives:
        with Image.open(work/f"{uid}.jpg") as photo:
            boxes,scores = predictor(photo.convert("RGB"))
        keep = nms(boxes,scores,.5)
        counts["negative_false_alarms"] += int((scores[keep]>=threshold).sum())
    counts["negative_images"] = len(negatives)
    print(variant,dict(counts),flush=True)
    (work/f"stress_{variant}.json").write_text(json.dumps(counts,indent=2))
    return dict(counts)


"""Compare agreement between two RF-DETR checkpoints at its own calibrated cutoff."""
from torchvision.ops import box_iou, nms


def agreement_predictor():
    full = predict_model(work/"rf_full/checkpoint_best_total.pth")
    cropped = predict_model(work/"rf_crops/checkpoint_best_total.pth")

    def predict(image):
        boxes, scores = full(image)
        other, confidence = cropped(image)
        if not len(boxes) or not len(other):
            return boxes[:0], scores[:0]
        overlap = box_iou(boxes,other)
        # Use the main detector's box. Require a second box with IoU >= .5.
        corroboration = (overlap * confidence[None,:]).masked_fill(overlap < .5,0).amax(dim=1)
        joint = (scores*corroboration).sqrt()
        selected = joint>0
        return boxes[selected],joint[selected]
    return predict


agreement_result = compare_detector(agreement_predictor(),"rf_agreement")
stress = {name: stress_test(name) for name in ("full","crops","agreement")}
