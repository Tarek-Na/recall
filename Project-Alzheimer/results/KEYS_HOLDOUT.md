# Key detection on reserved LVIS images

The earlier detector comparison reused its evaluation set during exploratory
work. This run refits the specialist from the COCO Faster R-CNN checkpoint.
The split reserves 88 images before fitting, uses 187 to fit the specialist
and uses 114 to calibrate. No image ID appears in more than one split.
Training uses eight fixed epochs on Colab.

The reserved images were part of the original public data pool and are held
out from the **new fit**. They may have appeared in the earlier specialist's
training data or in the pretrained detectors' original training corpora.
This checks generalization within a public dataset. Independent photographs
and the target camera setup still need evaluation.

On calibration, each detector gets a separate threshold targeting at most
0.05 false detections per exhaustively labeled image. The holdout uses those
thresholds without adjustment. A match requires IoU of at least 0.5 and each
prediction can claim at most one annotated key. Partial annotations
contribute to recall. Only verified negatives and exhaustively annotated
positives contribute to false-alarm counts.

| Detector | Calibration cutoff | Calibration keys found / 54 | Holdout keys found / 105 | Holdout false alarms / 83 eligible images |
|---|---:|---:|---:|---:|
| OWLv2 | 0.487018 | 6 | 11 | 4 |
| OWLv2 plus Faster R-CNN agreement | 0.447874 | 10 | 17 | 9 |

Both detectors produced five false alarms across 112 eligible calibration
images. On the holdout, agreement reached 16.2% recall and 0.108 false
alarms per eligible image. OWLv2 reached 10.5% recall and 0.048 false alarms
per eligible image. Keep OWLv2 as the default at the project's 0.05 target.

[Reproduce the experiment in Colab](../experiments/colab/Recall_keys_holdout.ipynb).
