"""Exploratory geometric mean of key detector scores on overlapping boxes."""
@torch.inference_mode()
def paired_scores(group, owl):
    hits,errors,count=[],[],0
    net.eval()
    for start in range(0,len(group),4):
        batch=group[start:start+4]
        predictions = net([sample(r,False)[0] for r in batch])
        for j,((uid,_,gt,exhaustive),pred) in enumerate(zip(batch,predictions)):
            row=owl[start+j]
            assert row["uid"]==uid
            boxes = pred["boxes"].cpu()
            scores = pred["scores"].cpu()
            overlap=box_iou(boxes,row["boxes"])
            agreement=(overlap * row["base"][None,:]).amax(dim=1)
            scores=(scores*agreement).sqrt()
            target=box_iou(boxes,row["gt"])
            count+=int(exhaustive)
            found=[0.]*len(gt)
            for i in scores.argsort(descending=True):
                if len(gt):
                    quality,k=target[i].max(dim=0)
                    if quality>=.5:
                        found[k]=float(scores[i])
                        target[:,k]=-1
                        continue
                if exhaustive:
                    errors.append(float(scores[i]))
            hits.extend(found)
    return np.array(hits),np.array(errors),count

a,b,n=paired_scores(sets[1],features_by_split[1])
limit=math.nextafter(sorted(b,reverse=True)[int(n*.05)],math.inf)
print("calibration",limit,int((a>=limit).sum()),len(a),int((b>=limit).sum()),n)
a,b,n=paired_scores(sets[2],features_by_split[2])
print("evaluation",limit,int((a>=limit).sum()),len(a),int((b>=limit).sum()),n)
