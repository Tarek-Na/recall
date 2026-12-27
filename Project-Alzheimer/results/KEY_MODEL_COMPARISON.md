# Grounding DINO and RF-DETR for keys

The [RF-DETR training follow-up](RFDETR_CROP_TRAINING.md) compares crop
training, model agreement, partial obstruction and four derived views.

[Reproducible Colab notebook](../experiments/colab/Recall_key_model_comparison.ipynb)

This experiment uses the same public images as the [OWLv2 holdout](KEYS_HOLDOUT.md).
There are 114 calibration images with 54 annotated keys and 88 reserved
images with 105 annotated keys. False positives are counted on the 112
exhaustively labeled calibration images and 83 exhaustively labeled
reserved images. Thresholds target at most 0.05 false detections per
eligible calibration image and are frozen before evaluation. A detection
must overlap its matched annotation at IoU 0.5. Recall includes positives
with partial annotations.

The zero-shot runs use the public IDEA-Research Grounding DINO checkpoints
and the prompt “keys.” They run locally in Colab.
[Grounding DINO implementation](https://github.com/IDEA-Research/GroundingDINO).

RF-DETR Small uses a six-epoch fine-tuning pilot at 640-pixel input
resolution. Its training and validation sets use exhaustively labeled
images from the existing fit and calibration splits (158 fit, 112 validation).
The reserved image IDs
are absent from both. [RF-DETR training documentation](https://rfdetr.roboflow.com/learn/train/).

These are public photographs from the same development pool as the earlier
experiments. Real small-object and occlusion performance should be measured
with synchronized, calibrated views of the prototype room.

| Detector | Score cutoff | Calibration keys / 54 | Reserved keys / 105 | Reserved false alarms / 83 eligible images |
|---|---:|---:|---:|---:|
| OWLv2 B/16 reference | 0.487018 | 6 | 11 | 4 |
| Grounding DINO Tiny | 0.581838 | 0 | 1 | 1 |
| Grounding DINO Base | 0.758868 | 0 | 0 | 2 |
| RF-DETR Small, fine-tuned | 0.504691 | 14 | 14 | 7 |

All four rows had five false alarms in calibration. DINO averaged 0.357
seconds per held-out image for Tiny and 0.339 for Base in this single-image
Colab run. RF-DETR averaged 0.047 seconds on the T4 with ordinary
PyTorch inference. These timings include preprocessing and transfer to CPU.
This
experiment compares key detection with one fixed prompt. The project's
[broader evaluation](RESULTS.md) covers glasses, wallets, remotes and phones
with a different prompt setup.

RF-DETR found three more keys than OWLv2 and raised three more false alarms.
Its held-out rate of 0.084 exceeded the project's 0.05 false-alarm target.
Keep OWLv2 as the current default. RF-DETR merits further development as
a fast candidate detector for the four-camera system, with same-room data,
hard negatives and geometry-based cross-camera verification. Evaluate the
combined result by unique suggested positions per sweep and 3D location
accuracy. The single-image numbers do not establish end-to-end rover
performance or recall under real occlusion.
