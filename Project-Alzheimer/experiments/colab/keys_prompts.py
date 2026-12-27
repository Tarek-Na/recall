"""Exploratory follow-up. Select a prompt on calibration only."""
original_prompts = prompts
key_terms = ["a metal door key", "a bunch of keys", "a key ring", "a car key", "a house key", "a key"]
prompts = key_terms
@torch.inference_mode()
def prompt_features(group):
    result = []
    for i in range(0,len(group),4):
        batch = group[i:i+4]
        images = [Image.open(work / f"{r[0]}.jpg").convert("RGB") for r in batch]
        inputs = processor(images=images, text=[key_terms]*len(images), return_tensors="pt", device="cuda").to("cuda")
        inputs["pixel_values"] = inputs.pixel_values.half()
        out = model(**inputs)
        for j, ((uid,url,gt,exhaustive), image) in enumerate(zip(batch,images)):
            boxes = box_convert(out.pred_boxes[j].float(), "cxcywh", "xyxy") * max(image.size)
            scores = out.logits[j].float().sigmoid()
            result.append((uid, torch.tensor(gt,dtype=torch.float32).reshape(-1,4), exhaustive, boxes.cpu(), scores.cpu()))
    return result


def candidate_rows(group, index):
    result = []
    for uid,gt,exhaustive,boxes,scores in group:
        score = scores.amax(1) if index == len(key_terms) else scores[:,index]
        idx = torch.topk(score,256).indices
        result.append(dict(uid=uid,gt=gt,exhaustive=exhaustive,boxes=boxes[idx],base=score[idx]))
    return result


def tune_prompt(cal):
    best = None
    for i, term in enumerate(key_terms+["maximum"]):
        tp,fp,n,_ = match(candidate_rows(cal,i),"keys_only")
        threshold = math.nextafter(sorted(fp,reverse=True)[math.floor(n*.05)], math.inf)
        found = int((tp>=threshold).sum())
        print(term,found,len(tp))
        if best is None or found > best[0]:
            best = (found,term,i,threshold)
    return best


prompt_cal = prompt_features(sets[1])
best = tune_prompt(prompt_cal)
prompt_test = prompt_features(sets[2])
tp, fp, n, _ = match(candidate_rows(prompt_test,best[2]), "keys_only")
print("chosen",best,"found", int((tp>=best[3]).sum()),len(tp),"false",int((fp>=best[3]).sum()),n)
print("train",X.shape,int(Y.sum()))
prompts = original_prompts
