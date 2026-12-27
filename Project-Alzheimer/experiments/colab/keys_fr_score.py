"""Score the two saved epochs on calibration, use test only after selection."""
@torch.inference_mode()
def fr_scores(group):
    net.eval()
    hits,errors,count = [],[],0
    for start in range(0, len(group),4):
        batch=group[start:start+4]
        images_batch=[sample(r,False)[0] for r in batch]
        pred=net(images_batch)
        for (_,_,boxes,exhaustive),pr in zip(batch,pred):
            count+=int(exhaustive)
            gt = torch.tensor(boxes,dtype=torch.float32).reshape(-1,4)
            overlap=box_iou(pr["boxes"].cpu(),gt)
            found=[0.] * len(gt)
            for i,score in enumerate(pr["scores"].tolist()):
                if len(gt):
                    quality,j=overlap[i].max(dim=0)
                    if quality>=.5:
                        found[j]=score
                        overlap[:,j]=-1
                        continue
                if exhaustive:
                    errors.append(score)
            hits.extend(found)
    return np.array(hits),np.array(errors),count

def restore(epoch):
    state=torch.load(work/f"frcnn_{epoch}.pt",map_location="cpu",weights_only=True)
    result=net.load_state_dict(state,strict=False)
    assert not result.unexpected_keys and all(k.startswith('backbone.') for k in result.missing_keys)

candidates=[]
for epoch in (4,8):
    restore(epoch)
    hits,errors,count=fr_scores(sets[1])
    cutoff=math.nextafter(sorted(errors,reverse=True)[math.floor(.05*count)],math.inf) if len(errors)>int(.05*count) else .001
    print("calibration",epoch,len(hits),int((hits>=cutoff).sum()),len(errors[errors>=cutoff]),count,cutoff)
    candidates.append((int((hits>=cutoff).sum()),epoch,cutoff))
_,chosen,cutoff=max(candidates)
restore(chosen)
hits,errors,count=fr_scores(sets[2])
print("test",chosen,cutoff,len(hits),int((hits>=cutoff).sum()),len(errors[errors>=cutoff]),count)

