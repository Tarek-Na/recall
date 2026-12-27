# Key detection with larger models

The [Colab notebook](../experiments/colab/Recall_zero_shot_models.ipynb)
compares four zero-shot checkpoints and includes a separate RF-DETR Large
training experiment. The [RF-DETR Small comparison](RFDETR_CROP_TRAINING.md)
includes a multi-view simulation.

## Recommendation

Keep OWLv2 Base for general detection. Large reduced false alarms from
four to two, missed one additional key and took roughly four times as
long per image. Base recovered more keys under the simulated obstruction.
Both performed poorly on small keys.

## Single-image results on a Tesla T4

| Model | Cutoff | Calibration hits / 54 | Hits / 105 | False alarms / 83 | False alarms / 120 extra negatives | Masked hits / 105 | Seconds / image |
|---|---:|---:|---:|---:|---:|---:|---:|
| OWLv2 Base, patch 16 | 0.486362 | 6 | 11 | 4 | 0 | 5 | 0.134 |
| OWLv2 Large, patch 14 | 0.469672 | 12 | 10 | 2 | 0 | 2 | 0.525 |
| MM Grounding DINO Large | 0.668015 | 0 | 0 | 6 | 17 | 0 | 1.380 |
| LLMDet Large | 0.524395 | 4 | 7 | 7 | 1 | 3 | 1.380 |

OWLv2 Base found 3 of the 70 small keys on clear photos and 1 after
masking. Large found 2 in each condition. The size criterion is a
square root of box area below 32 pixels after scaling the longer image
side to 640 pixels. The times include preprocessing and transferring
the predictions to the CPU. Four sequential calls would take about
0.53 seconds for Base or 2.1 seconds for Large at these measured
rates, before tracking or triangulation.

## Evaluation

Each model used its own cutoff calibrated on 114 public LVIS photos
with 54 annotated keys. The maximum was five false alarms on 112
exhaustively labeled calibration photos. The cutoff remained fixed for
the 88 reserved photos with 105 keys. False alarms count unmatched boxes
on the 83 exhaustively labeled photos. Matching uses one box per key
at IoU 0.5 or greater after non-maximum suppression at 0.5. The 120
additional negatives come from a separate set of verified key-free
photos. The masking test covers the top quarter of each annotated
box with a gray rectangle on the positive photos.

OWLv2 uses a five-way prompt competition between eyeglasses, keys,
wallet, remote control and mobile phone. The two DINO-family checkpoints
use the prompt `keys.` and the maximum token score. The results apply to
these prompt and scoring choices. The OWLv2 runs use half precision
and the DINO-family runs use mixed precision. All inference is local
to the Colab runtime.

The same reserved photos have been used for earlier development runs.
These results measure image-level detection on public photographs.
They provide no measurement of localization accuracy in a real room.
