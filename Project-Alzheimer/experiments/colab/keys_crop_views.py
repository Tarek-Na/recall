"""Check RF-DETR support across four derived views of a public image."""
from collections import Counter
import cv2
import numpy as np
from PIL import Image
from torchvision.ops import box_convert, box_iou, nms

SCALES = (1., .43, .57, .72)
ANGLES = (0, -12, 16, -22)
SIDE = 896


def project_box(box, affine):
    x0, y0, x1, y1 = box
    corners = np.array([(x0,y0),(x0,y1),(x1,y0),(x1,y1)])
    pixels = corners @ affine[:, :2].T + affine[:, 2]
    return np.r_[pixels.min(axis=0), pixels.max(axis=0)].astype(np.float32)


def views(path, gt):
    with Image.open(path) as image:
        image = np.asarray(image.convert("RGB"))
    h,w = image.shape[:2]
    factor = SIDE/max(w,h)
    scaled = cv2.resize(image, (round(w*factor), round(h*factor)), interpolation=cv2.INTER_AREA)
    base = np.full((SIDE,SIDE,3), 112, np.uint8)
    x,y = (SIDE-scaled.shape[1])//2, (SIDE-scaled.shape[0])//2
    base[y:y+scaled.shape[0],x:x+scaled.shape[1]] = scaled
    original = [project_box(b,np.array([[scaled.shape[1]/w,0,x],[0,scaled.shape[0]/h,y]])) for b in gt]
    frames, transforms, truths = [], [], []
    for i,(scale,angle) in enumerate(zip(SCALES, ANGLES)):
        transform = cv2.getRotationMatrix2D((SIDE/2,SIDE/2), angle, scale)
        transform[:,2] += [(i%2)*48, (i//2)*(-40)]
        frames.append(cv2.warpAffine(base, transform, (SIDE,SIDE), borderValue=(112,112,112)))
        transforms.append(transform)
        truths.append(np.array([project_box(b,transform) for b in original],np.float32).reshape(-1,4))
    return frames, transforms, truths



def view_support(split, detector):
    records = {"one": [], "two": [], "three": []}
    for uid, _, annotations, exhaustive in split:
        frames, transforms, truths = views(work/f"{uid}.jpg", annotations)
        candidates = []
        for frame in frames:
            boxes, scores = detector(Image.fromarray(frame))
            keep = nms(boxes, scores, .5)
            candidates.append((boxes[keep],scores[keep]))
        anchor, scores = candidates[0]
        centres = (anchor[:,:2]+anchor[:,2:])/2
        supports = [scores]
        for transform, (boxes, other_scores) in zip(transforms[1:],candidates[1:]):
            if not len(boxes):
                supports.append(torch.zeros_like(scores))
                continue
            expected = centres @ torch.tensor(transform[:,:2].T,dtype=torch.float32)
            expected += torch.tensor(transform[:,2],dtype=torch.float32)
            centres_other = (boxes[:,:2]+boxes[:,2:])/2
            distances = torch.cdist(expected,centres_other)
            tolerance = torch.clamp((anchor[:,2:]-anchor[:,:2]).amax(1)*.25, min=8.,max=24.)
            eligible = distances <= tolerance[:,None]
            supports.append((eligible*other_scores[None,:]).amax(1))
        ranked = torch.stack(supports).sort(dim=0,descending=True).values
        for name, score in (("one",scores),("two",torch.minimum(scores,ranked[1])),
                            ("three",torch.minimum(scores,ranked[2]))):
            good = score > 0
            records[name].append((torch.tensor(truths[0]),score[good],anchor[good],exhaustive))
    return records


detector = predict_model(work/"rf_full/checkpoint_best_total.pth")
calibration = view_support(sets[1],detector)
cutoffs = {name:find_cutoff(rows) for name,rows in calibration.items()}
holdout = view_support(sets[2],detector)
view_results = {}
for name, rows in holdout.items():
    cutoff = cutoffs[name]
    view_results[name] = dict(cutoff=cutoff,calibration=counts_at_threshold(calibration[name],cutoff),
                               holdout=counts_at_threshold(rows,cutoff))
    print(name,cutoff,view_results[name]["holdout"],flush=True)
(work/"rf_views.json").write_text(json.dumps(view_results,indent=2))

extra_negatives = [r for r in train_neg[80:200] if (work/f"{r[0]}.jpg").exists()]
extra_view_results = view_support(extra_negatives,detector)
for name, rows in extra_view_results.items():
    print(name,counts_at_threshold(rows,cutoffs[name]))
print("Calibration", {name:counts_at_threshold(rows,cutoffs[name]) for name,rows in calibration.items()})
