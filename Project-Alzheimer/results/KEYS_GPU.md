# Key detection on a Colab Tesla T4

See the [follow-up on reserved images](KEYS_HOLDOUT.md) for the decision after
refitting the specialist and scoring a separate image split.

Run on 22 December 2026 through Colab MCP with PyTorch 2.14.1+cu130.
The [notebook](../experiments/colab/Recall_keys.ipynb) uses public LVIS v1
annotations and COCO photographs. No household data was used.

**Decision.** Keep the existing OWLv2 configuration. Neither the trained
classifier nor the alternate prompt provided enough evidence for replacing it.

## Design

We used 275 training images, 114 calibration images and 112 evaluation
images with no repeated IDs across splits. Calibration and evaluation
used alternating entries from shuffled positive and negative groups in
LVIS validation. The earlier CPU pilot also used LVIS validation images.
These numbers describe a development experiment.

The frozen Google OWLv2 Base Patch16 Ensemble model ran in FP16. We kept
the strongest 256 key candidates per image before class selection. This
cap and the split-specific calibration differ from production. Feature
extraction for 501 images took 46.9 seconds after image and weight downloads.
The logistic regression used 59,839 box examples, including 898 positives,
with 512 features per example. The detector backbone remained frozen.

Matching and suppression use IoU 0.5. Each method has a separate threshold
targeting at most 0.05 false alarms per calibration image. Incompletely
annotated positives contribute to recall but are excluded from false
alarm counts. That leaves 112 eligible calibration images and 111
eligible evaluation images. Each of the first three rows had five false
alarms on calibration.

| Scoring method | Threshold (rounded) | Keys found / 50 | False alarms / 111 images |
|---|---:|---:|---:|
| Original five prompts, winning class | 0.487018 | 3 | 1 |
| Key score independent of winning class | 0.487018 | 3 | 1 |
| Trained linear classifier | 0.999334 | 1 | 2 |
| Exploratory prompt “a house key” | 0.284477 | 6 | 9 |

The candidate set overlapped 39 of 50 labeled keys before thresholding
and suppression. This is a coverage diagnostic. Multiple keys can share
one proposal, so it is not a measured detection rate.

## Follow-up

After inspecting the first results, we compared six alternate prompts
and their maximum on the calibration split. “A house key” found 17 of
54 calibration keys. On the reused evaluation split it found six keys
but raised 0.081 false alarms per eligible image, above the 0.05 target.
This exploratory comparison needs fresh data before any deployment decision.
The pilot suggests investigating more discriminative scoring of candidate
boxes, along with higher-resolution crops for the missed proposals.
