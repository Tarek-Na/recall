"""Public LVIS key detector. Run after keys_setup and keys_data on a GPU."""
import math, time
import numpy as np
import torch, torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
from torchvision.transforms.functional import pil_to_tensor
from PIL import Image

torch.manual_seed(72)
np.random.seed(72)
images = {}
for group in sets:
    for uid, _, gt, _ in group:
        with Image.open(work / f"{uid}.jpg") as im:
            images[uid] = pil_to_tensor(im.convert("RGB"))

def sample(row, augment):
    uid, _, gt, _ = row
    image = images[uid].cuda().float()/255.
    boxes = torch.tensor(gt,device='cuda',dtype=torch.float32).reshape(-1,4)
    if augment and np.random.rand() < .5:
        image = image.flip(-1)
        boxes[:,[0,2]] = image.shape[2] - boxes[:,[2,0]]
    if augment:
        image = (image*np.random.uniform(.75,1.2)).clamp(0,1)
    return image,dict(boxes=boxes, labels=torch.ones(len(boxes),device='cuda',dtype=torch.long))

weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
net = fasterrcnn_resnet50_fpn_v2(weights=weights,trainable_backbone_layers=1,
    min_size=640,max_size=1056,box_score_thresh=.001,box_nms_thresh=.5)
net.roi_heads.box_predictor = FastRCNNPredictor(net.roi_heads.box_predictor.cls_score.in_features, 2)
net.cuda()
for p in net.backbone.parameters():
    p.requires_grad_(False)
opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad],lr=.0025,momentum=.9,weight_decay=.0001)
scaler = torch.amp.GradScaler('cuda')
start = time.time()
for epoch in range(8):
    net.train()
    net.backbone.eval()
    if epoch==6:
        opt.param_groups[0]['lr'] *= .1
    order=np.random.permutation(len(sets[0]))
    losses=[]
    for i in range(0,len(order),4):
        batch,targets = zip(*(sample(sets[0][j],True) for j in order[i:i+4]))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):
            loss=sum(net(list(batch),list(targets)).values())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),10.)
        scaler.step(opt)
        scaler.update()
        losses.append(float(loss.detach()))
    print(epoch+1,round(np.mean(losses),4),round(time.time()-start))
    if epoch in (3,7):
        torch.save({k:v.cpu() for k,v in net.state_dict().items() if not k.startswith("backbone.")},work/f"frcnn_{epoch+1}.pt")
