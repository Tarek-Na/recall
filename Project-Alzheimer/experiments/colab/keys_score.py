"""Fit one linear classifier, calibrate for 0.05 false alarms/image, then score."""
import math
from sklearn.linear_model import LogisticRegression

training, calibration, heldout = features_by_split
xx, yy = [], []
for row in training:
    gt = row["gt"]
    overlap = box_iou(row["boxes"], gt).amax(1) if len(gt) else torch.zeros(len(row["boxes"]))
    keep = (overlap >= .5) | ((overlap < .15) & row["exhaustive"])
    xx.append(row["x"][keep].float())
    yy.append((overlap[keep] >= .5).long())

X, Y = torch.cat(xx).numpy(), torch.cat(yy).numpy()
print("examples", X.shape, int(Y.sum()))
head = LogisticRegression(C=1., class_weight="balanced", max_iter=1000, random_state=42).fit(X,Y)


def raw_scores(row, method):
    if method == "default":
        return row["base"] * row["wins"]
    if method == "keys_only":
        return row["base"]
    return torch.from_numpy(head.predict_proba(row["x"].float().numpy())[:,1]).float()


def match(split, method):
    tp, fp, counted, possible = [], [], 0, 0
    for row in split:
        score = raw_scores(row, method)
        boxes, gt = row["boxes"], row["gt"]
        selected = nms(boxes, score, .5)
        overlap = box_iou(boxes, gt)
        if len(gt):
            possible += int((overlap.amax(0) >= .5).sum())
        counted += int(row["exhaustive"])
        matched = torch.zeros(len(gt))
        for idx in selected:
            if score[idx] <= 0:
                break
            if len(gt):
                quality, best = overlap[idx].max(dim=0)
                if quality >= .5:
                    matched[best] = score[idx]
                    overlap[:,best] = -1
                    continue
            if row["exhaustive"]:
                fp.append(float(score[idx]))
        tp.extend(matched.tolist())
    return np.array(tp), np.array(fp), counted, possible


def benchmark(method):
    _, errors, n, _ = match(calibration, method)
    limit = math.floor(n*.05)
    threshold = math.nextafter(sorted(errors, reverse=True)[limit], math.inf) if len(errors)>limit else 1e-9
    hits, errors_test, count, possible = match(heldout, method)
    return dict(threshold=threshold, calibration_count=n, calibration_fp=int((errors>=threshold).sum()),
                test_count=count, test_fp=int((errors_test>=threshold).sum()), gt=len(hits),
                found=int((hits>=threshold).sum()), proposal_ceiling=possible)


report = {m:benchmark(m) for m in ("default","keys_only","learned")}
print(json.dumps(report))
