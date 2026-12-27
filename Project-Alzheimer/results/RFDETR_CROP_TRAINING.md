# RF-DETR training with small-object crops

The [Colab notebook](../experiments/colab/Recall_RFDETR_crops.ipynb)
reproduces the comparison using the same public LVIS image split as the
[earlier specialist comparison](KEY_MODEL_COMPARISON.md).

## Experiment

Both RF-DETR Small runs start from the public pretrained weights. Each
uses 158 exhaustively labeled training photos and 112 exhaustively labeled
validation photos. The six-epoch schedule uses a 640-pixel input,
four images per batch and two gradient accumulation steps. The crop run
replaces 69 training photos with smaller regions of the same photos.
The crop is 42–62% of the shorter image side, with an eligible key near
the center and all visible key boxes clipped to the crop. The validation
and evaluation images remain full-frame.

For both runs, the 114-image calibration set includes partially labeled
positives for recall. Calibrate at up to five false alarms on the 112
exhaustively labeled images. Evaluate the frozen cutoff on 88 reserved
images containing 105 annotated keys. False alarms are counted on the 83
exhaustively labeled images. Matching requires IoU of at least 0.5 and
one prediction per annotation. The same method applies to a third policy
that requires a match between the two models and uses the geometric mean
of their scores weighted by box overlap.

This is a development comparison. The original holdout has been used for
several earlier model comparisons. The additional negative photos come from
a separate, previously unused portion of the LVIS training pool. The
occlusion experiment masks the top quarter of each labeled box with a gray
rectangle. This measures sensitivity to a controlled obstruction in a
single image. It cannot reproduce changes in visibility between cameras.

## Results on the Tesla T4

| Policy | Cutoff | Calibration keys / 54 | Reserved keys / 105 | False alarms / 83 | Extra false alarms / 120 negative photos |
|---|---:|---:|---:|---:|---:|
| Full-image training | 0.336730 | 16 | 21 | 20 | 0 |
| Crop training | 0.422239 | 12 | 6 | 5 | 1 |
| Agreement between trained models | 0.326299 | 13 | 12 | 9 | 1 |

All three policies produced five calibration false alarms. The crop run
missed more keys and the agreement policy required two model calls.
The full-image run had 10 partial overlaps (IoU from 0.1 to below 0.5),
nine detections with less than 0.1 IoU on positive photos, and one
false alarm on a negative photo. The crop run had two partial overlaps
and three low-overlap false detections on positive photos. Neither
run produced a duplicate hit at IoU 0.5 on the eligible photos.

| Policy | Small keys / 70 | After masking / 105 | Small keys after masking / 70 |
|---|---:|---:|---:|
| Full-image training | 14 | 10 | 8 |
| Crop training | 1 | 5 | 2 |
| Agreement | 7 | 5 | 3 |

Small means a box with square-root area below 32 pixels after scaling
the longer image dimension to 640. This is a size proxy for comparing
the same keys between runs. Each score cutoff comes from the clear
calibration photos and stays fixed during masking. The new full-image
run differed substantially from the previous pilot with the same nominal
schedule. This experiment is a single run per policy and training
variation may contribute to the differences.

## Four derived views

The full-image model also ran on an 896-pixel square canvas with three
smaller, rotated versions of the same scene. The first view supplied the
candidate boxes. The other three views contributed scores when a detection
center was within 8–24 pixels of the projected candidate center. Each
policy used a cutoff fitted independently on the same calibration photos.
For two or three views, the score is the lower of the first-view confidence
and the corresponding ranked confidence across views. Each calibration
policy yielded five false alarms.

| Required views | Cutoff | Calibration keys / 54 | Reserved keys / 105 | False alarms / 83 | Extra false alarms / 120 |
|---|---:|---:|---:|---:|---:|
| One | 0.386362 | 9 | 14 | 5 | 3 |
| Two | 0.360509 | 9 | 13 | 3 | 2 |
| Three | 0.300307 | 7 | 15 | 4 | 2 |

Three-view support retained the most keys at the target on the reserved
photos. The two-view policy produced the fewest false alarms there.
These views share one photograph and known transforms. Their agreement
can repeat the same classification mistake. The single-view control in
this table uses the same square canvas, which changes the image scale
and background relative to the original full-image comparison.

The three-view policy is a candidate for testing on synchronized room
footage, with actual camera calibration and distinct viewpoints. The
current evidence covers image-level detection and leaves 3D localization
and ownership unresolved.
