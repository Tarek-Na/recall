"""Export a self-contained specialist after selection. No camera data."""
from safetensors.torch import save_file
from pathlib import Path
import hashlib

# Rebuild the exact frozen COCO backbone if it was released to save memory.
if "net" not in globals():
    net = fasterrcnn_resnet50_fpn_v2(weights=weights,trainable_backbone_layers=1,
        min_size=640,max_size=1056,box_score_thresh=.001,box_nms_thresh=.5)
    net.roi_heads.box_predictor = FastRCNNPredictor(net.roi_heads.box_predictor.cls_score.in_features, 2)
restore(chosen)
export_path = Path(work) / "recall_keys_full.safetensors"
save_file({k:v.cpu().contiguous() for k,v in net.state_dict().items()},str(export_path))
print(export_path, export_path.stat().st_size,hashlib.sha256(export_path.read_bytes()).hexdigest())

