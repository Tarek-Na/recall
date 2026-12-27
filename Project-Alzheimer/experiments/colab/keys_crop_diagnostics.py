"""Diagnose false alarms on exhaustively annotated evaluation images."""
def diagnose(variant):
    predict = predict_model(work/f"rf_{variant}/checkpoint_best_total.pth")
    cutoff = json.loads((work/f"rf_{variant}.json").read_text())["cutoff"]
    counts = Counter()
    for uid, _, ground_truth, exhaustive in sets[2]:
        if not exhaustive:
            continue
        with Image.open(work/f"{uid}.jpg") as photo:
            boxes, scores = predict(photo.convert("RGB"))
        keep = nms(boxes, scores, .5)
        truth = torch.tensor(ground_truth,dtype=torch.float32).reshape(-1,4)
        overlap = box_iou(boxes[keep],truth)
        assigned = set()
        for i,score in enumerate(scores[keep]):
            if score < cutoff:
                break
            choices = [j for j in range(len(truth)) if j not in assigned]
            best = max(choices,key=lambda j: overlap[i,j],default=None)
            if best is not None and overlap[i,best] >= .5:
                assigned.add(best)
                continue
            if not len(truth):
                counts["negative_image"] += 1
            elif overlap[i].max() >= .5:
                counts["duplicate"] += 1
            elif overlap[i].max() >= .1:
                counts["partial_overlap"] += 1
            else:
                counts["other_object"] += 1
    print(variant,dict(counts))
    return dict(counts)


diagnostic = {name:diagnose(name) for name in ("full","crops")}
