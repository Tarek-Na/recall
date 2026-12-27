"""Four derived views of each public LVIS photo. Requires the keys holdout notebook.

Known affine transforms stand in for a geometric band in this controlled test.
All seed detections come from OWLv2; labels are used only for scoring.
"""
from collections import Counter
import cv2
import numpy as np
from PIL import Image
from torchvision.ops import box_convert, box_iou, nms

ANCHOR_SCORE = .4870177209377289
SEARCH_PAD_PX = 14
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


@torch.inference_mode()
def key_boxes(images):
    pil = [Image.fromarray(im) for im in images]
    tensor=processor(images=pil,text=[prompts]*len(pil),return_tensors="pt",device="cuda").to("cuda")
    tensor["pixel_values"]=tensor.pixel_values.half()
    pred=model(**tensor)
    result=[]
    for i,im in enumerate(pil):
        values, labels = pred.logits[i].float().sigmoid().max(1)
        take = (labels==1)&(values>=.02)
        boxes=box_convert(pred.pred_boxes[i,take].float(),"cxcywh","xyxy")*max(im.size)
        scores=values[take]
        keep=nms(boxes,scores,.5)
        result.append((boxes[keep].cpu().numpy(),scores[keep].cpu().numpy()))
    return result


def best_candidate(boxes, scores, projected):
    if not len(boxes):
        return None
    midpoint = (projected[:2]+projected[2:])/2
    centres = (boxes[:,:2]+boxes[:,2:])/2
    allowed = np.maximum((projected[2:]-projected[:2])/2+SEARCH_PAD_PX,18)
    good = np.flatnonzero((abs(centres-midpoint)<=allowed).all(axis=1))
    if len(good):
        best=good[scores[good].argmax()]
        return boxes[best], float(scores[best])
    return None


def truth_id(box, boxes):
    if not len(boxes):
        return -1
    value = box_iou(torch.tensor(box[None]),torch.tensor(boxes))[0]
    best=int(value.argmax())
    return best if value[best]>=.5 else -1


def collect_pairs(rows):
    records = []
    for uid,_,gt,exhaustive in rows:
        frames, transforms, truth = views(work/f"{uid}.jpg", gt)
        candidates = key_boxes(frames)
        anchors = candidates[0][0][candidates[0][1] >= ANCHOR_SCORE][:4]
        baseline, extra = [], []
        jobs, data = [], []
        for anchor in anchors:
            source = truth_id(anchor,truth[0])
            for camera in range(1,4):
                projected = project_box(anchor,transforms[camera])
                centre=(projected[:2]+projected[2:])/2
                # Allow prediction error in every target view before choosing its crop.
                projected += np.array([9,-7,9,-7],np.float32)
                boxes,scores=candidates[camera]
                picked=best_candidate(boxes[scores>=ANCHOR_SCORE],scores[scores>=ANCHOR_SCORE],projected)
                if picked:
                    target=truth_id(picked[0],truth[camera])
                    baseline.append(source if source==target else -1)
                    continue
                x,y=np.clip(np.rint(centre+[9,-7]).astype(int)-128,0,SIDE-256)
                jobs.append(frames[camera][y:y+256,x:x+256])
                data.append((x,y,camera,source,projected))
        for offset in range(0,len(jobs),4):
            for (boxes,scores),(x,y,camera,source,projected) in zip(
                key_boxes(jobs[offset:offset+4]),data[offset:offset+4]):
                centre=(boxes[:,:2]+boxes[:,2:])/2
                keep=((centre>=0)&(centre<=256)).all(1)
                choice=best_candidate(boxes[keep]+np.array([x,y,x,y],np.float32),scores[keep],projected)
                if choice:
                    target=truth_id(choice[0],truth[camera])
                    extra.append((choice[1],source if source==target else -1))
        records.append(dict(id=uid,gt=len(gt),exhaustive=exhaustive,anchors=len(anchors),
                            baseline=baseline,extra=extra,crops=len(jobs)))
    return records


def summarize(records, threshold):
    summary=Counter()
    for row in records:
        base=row["baseline"]
        added=[match for score,match in row["extra"] if score>=threshold]
        summary.update(dict(photos=1, annotated_keys=row["gt"], exhaustive=int(row["exhaustive"]),
                            seeded_scenes=int(row["anchors"]>0), crops=row["crops"],
                            baseline_keys=len(set(base)-{-1}),
                            guided_keys=len(set(base+added)-{-1}),
                            baseline_false_pairs=base.count(-1) if row["exhaustive"] else 0,
                            guided_false_pairs=(base+added).count(-1) if row["exhaustive"] else 0))
    return dict(summary)


calibration = collect_pairs(sets[1])
baseline = summarize(calibration, 2.)
allowed = max(0, int(.05*baseline["exhaustive"])-baseline["baseline_false_pairs"])
errors = sorted((s for row in calibration if row["exhaustive"] for s,k in row["extra"] if k==-1),reverse=True)
cutoff = float(np.nextafter(errors[allowed], np.inf)) if len(errors)>allowed else .02
print("calibration",cutoff,summarize(calibration,cutoff),flush=True)
evaluation = collect_pairs(sets[2])
print("evaluation",cutoff,summarize(evaluation,cutoff),flush=True)
