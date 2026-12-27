# Choosing the detector

Spec §2 sets a licence constraint, §9 sets a measurement, and the hardware
this is being developed on (Intel Iris Xe integrated graphics, no discrete
GPU) sets a budget. This document works through the consequences and says what
to build against.

It deliberately comes *after* the geometry. Spec §3 is explicit: "Do not start
with the detector. The geometry is where projects like this fail." Everything
in stages 1–4 works without any of the models below.

---

## 1. The constraint that decides most of it

**Ultralytics YOLO is AGPL-3.0. YOLO-World is GPL-3.0.** Linking against
either forces this entire project under the same terms, and this is coursework
that may be published. They are out — not because they are bad, but because
the licence is not ours to accept on the university's behalf.

This matters more than it first appears, because a great deal of the tutorial
material, the Stack Overflow answers, and the "just use YOLO" folklore leads
straight into that trap. It is worth stating the reasoning in the report.

One specific trap: **RT-DETR exists under two licences.** The original
implementation (Baidu's, and the `lyuwenyu/RT-DETR` PyTorch port) is
Apache-2.0. Ultralytics also ships an RT-DETR class inside its AGPL package.
Importing it from `ultralytics` takes the AGPL path even though the
architecture is the same. Use the original repository.

### Candidates that pass the licence test

| Model | Licence | Vocabulary | Why it is on the list |
|---|---|---|---|
| **RF-DETR** (Roboflow) | Apache-2.0 | Closed, fine-tunable | The spec's suggested candidate. Modern DETR-family accuracy, permissive licence chosen deliberately as a differentiator from Ultralytics. |
| **D-FINE** | Apache-2.0 | Closed, fine-tunable | Strong real-time accuracy, RT-DETR lineage. |
| **RT-DETR** (original) | Apache-2.0 | Closed, fine-tunable | Well-established, many export paths. Not the Ultralytics build. |
| **YOLOX** (Megvii) | Apache-2.0 | Closed, fine-tunable | Older, but small, simple and very well supported by export toolchains. |
| **OWLv2 / OWL-ViT** (Google) | Apache-2.0 | **Open** (text-prompted) | Finds "a pair of eyeglasses" with no training data at all. |
| **Grounding DINO** (IDEA) | Apache-2.0 | **Open** (text-prompted) | Stronger open-vocabulary grounding, heavier. |

> **Verify before committing.** Licences get changed, and weights sometimes
> carry different terms from the code that loads them — a model can be
> Apache-2.0 while its released checkpoint is research-only. Check the
> `LICENSE` file of the exact repository *and* the model card of the exact
> checkpoint at integration time, and record both in the report. The table
> above is a starting shortlist, not a substitute for that check.

---

## 2. The problem the licence table does not solve

**COCO's 80 classes do not include glasses, keys, or a wallet.**

This is easy to miss and it invalidates the obvious plan. The objects a person
with dementia loses are, per spec §1, exactly: glasses, keys, remote, phone.
Of those, COCO covers `cell phone` and `remote`. It does not cover glasses,
keys, or wallets at all.

So a COCO-pretrained detector off the shelf solves about half the problem, and
the wrong half — `remote` and `cell phone` are the two *easiest* items, being
the largest and most distinctive. Two routes out:

**Route A — fine-tune a closed-vocabulary detector** (RF-DETR or D-FINE) on a
small custom dataset of the actual items in the actual room. Best accuracy per
unit of inference cost, and the fine-tuned model learns this room's lighting
and viewing angles. Costs: a few hundred labelled images per class, and a
training run. Training will not happen on Iris Xe — use a free Colab or Kaggle
GPU session, which is ample for a fine-tune of this size.

**Route B — open-vocabulary** (OWLv2). No training data, no training run;
prompt it with "eyeglasses", "keys", "tv remote". Weaker on small objects and
several times slower, but it can be running this week and it makes the item
vocabulary a configuration file rather than a retraining job — which matters
if the person's important objects turn out to be a particular mug and a
walking stick.

**Recommendation: start with Route B to get the pipeline end-to-end, then
fine-tune RF-DETR (Route A) for the final system, keeping the open-vocabulary
model as the fallback for unregistered items.** The detector interface in
`perception/detection/base.py` makes this swap a configuration change, which
is the point of building it before either model exists.

> **The measurement in §3 strengthens this considerably.** OWL-ViT was expected
> to be "weaker on small objects"; measured, it needs objects **four times
> larger** than DETR-R50 to reach the same recall. Route B remains the right
> way to get running, but it is a worse permanent answer than it looked, and
> the case for investing in the fine-tuning data of Route A is now quantified
> rather than assumed.

> **Measured against human labels on a GPU, that turned out to be a verdict on
> OWL-ViT B/32 alone** (§3, "Measured against human labels"). OWLv2 B/16 reaches
> 50% recall on glasses at 16 px, at one false alarm per twenty images, which
> makes Route B a credible permanent answer for glasses, phones, remotes and
> wallets. It is not one for keys: no zero-shot model tested finds more than 7%
> of them. The recommendation becomes **OWLv2 B/16 as the working detector,
> with the fine-tuning effort of Route A spent on keys**, and on whichever
> items photographs from the real cameras show it missing.

---

## 3. The constraint that actually decides it: 15–20 pixels

Spec §9 flags this and asks for it to be measured early because "it may
dictate camera placement". It is the binding constraint, and it is worth
understanding *before* choosing a model, because no choice of model rescues a
camera placement that renders the target 9 pixels wide.

Apparent size is `f · s / d` — focal length in pixels, times physical size,
over distance. For the camera in the spec's synthetic room (1280 px wide,
100° horizontal field of view, so `f ≈ 537 px`):

| Object | Size | At 2 m | At 3 m | At 4.5 m |
|---|---|---|---|---|
| Book | 0.22 m | 59 px | 39 px | 26 px |
| Remote | 0.16 m | 43 px | 29 px | 19 px |
| Phone | 0.15 m | 40 px | 27 px | 18 px |
| **Glasses (folded)** | 0.14 m | **38 px** | **25 px** | **17 px** |
| Keys | 0.08 m | 21 px | 14 px | 10 px |
| Hearing aid | 0.03 m | 8 px | 5 px | 3 px |

A corner-mounted camera in a 5 × 4 m room is 2–6 m from anything. So the
design target is roughly **10–40 px**, and the small end of that is where
detectors stop working. `experiments/detectability.py` computes this table for
the real room and camera configuration rather than these round numbers.

Four things help, in descending order of how much they help:

1. **Check what the model does to the frame before assuming anything.** This
   was listed here as "the single biggest lever", on the assumption that a
   detector resizes a 1280×720 frame down to 640 and halves every object. That
   is not what the chosen model does: DETR-R50 resizes 1280×720 to 1333×750, a
   slight *upscale*. YOLOS-tiny does shrink it, to 896×512, and OWL-ViT squashes
   it to 768×768. The lever is real, but it is model-specific and has to be
   looked up rather than assumed — and for DETR at 720p there is nothing to
   recover.

2. **Tile the frame** — but only if the camera resolves more than the model
   consumes. Measured (`experiments/tiling_benefit.py`): 1.11× recall at a
   1280 px camera, 1.30× at 2560 px. At 720p into DETR the gain is almost nil,
   because DETR resizes 1280×720 *up* to 1333×750 and there is no surplus
   detail to recover. Tiling and camera resolution are one decision, not two:
   whole-frame recall barely improved from 1280 px to 2560 px (59% → 62%)
   because the model discards the extra pixels; only tiling reached them.

3. **Add cameras, lower down.** Halving the distance doubles the apparent
   size, and this is free at inference time. It conflicts with the wide
   oblique coverage that §5 wants for multi-camera triangulation, so it is a
   genuine trade-off rather than a free win — and it is exactly the trade-off
   `experiments/detectability.py` exists to quantify.

4. **Accept that some objects are out of reach.** A hearing aid at 3 m is 5 px.
   No detector finds that, and the honest engineering answer is to say so in
   the report and exclude it from the item vocabulary, rather than to ship
   something that silently never finds it.

### Measured: recall against apparent size

The metric this document argued for, now run. `experiments/recall_curve.py`
measures each model on real photographs, shrinking each object's share of the
frame and recording where it is lost. Sizes are the equivalent in a 1280 px
frame, directly comparable to the table above.

| Model | Size at half recall | Can name glasses, keys, a wallet? |
|---|---|---|
| *(the value assumed before measuring)* | *18 px* | — |
| **DETR-R50** | **30 px** | No |
| YOLOS-tiny | 71 px | No |
| OWL-ViT B/32 | 121 px | **Yes** |

Three things follow, and the third is uncomfortable.

**The assumed figure was optimistic.** Nothing measured reaches half recall
near 18 px. Every number computed from that assumption — how long before an
object is believed, how long before absence is credible — was correspondingly
flattering, and has been recomputed.

**Read against the geometry, this is the project's central difficulty stated
precisely.** Folded glasses are 38 px at 2 m and 17 px at 4.5 m from a corner
camera. Those sit at or below the half-recall point of every model here. This
is the quantitative form of what §3 anticipated: camera placement and input
resolution matter more than model choice, and no model on this list rescues a
17 px object.

**The model that can name the objects is the worst at seeing them.** OWL-ViT is
the only one of the three that can detect glasses, keys or a wallet at all —
and it needs them four times larger than DETR-R50 does. The open-vocabulary
route is not a free lunch; it buys vocabulary at a steep cost in small-object
recall. That strengthens the case for Route A, fine-tuning a closed-vocabulary
detector on the actual items, and it is the clearest argument this project has
found for spending the effort on data collection.

The curves are also much shallower than assumed — a slope, not the cliff the
guessed steepness of 0.30 described — because aggregate recall mixes classes of
very different difficulty. A keyboard survives shrinking that a spoon does not.

### Measured against human labels, on a GPU

The curve above had two limits it could not escape on this laptop. Its
reference was each detector's own confident detections, not human labels, and
the only open-vocabulary model it could afford was OWL-ViT B/32.
`experiments/colab/open_vocab_lvis.py` removes both. It runs on a Colab T4
against LVIS, whose human annotations cover every item this project exists for,
and compares eight open-vocabulary detectors **at equal false-alarm cost**: each
model's threshold is set so that it raises one false alarm per twenty images
under the official LVIS rules. A shared score threshold would compare the
models' score calibrations instead of the models. Objects are shrunk through
six sizes and framed as a 1280×720 camera would record them. Full tables are in
`results/RESULTS.md`, the exported data in `results/open_vocab_lvis.json`.

Glasses, the hardest item that turns out to be findable:

| Model | 50% recall at | Ceiling | 2 m (38 px) | 3 m (25 px) | 4.5 m (17 px) | T4, FP32, per pass |
|---|---|---|---|---|---|---|
| **OWLv2 B/16** | **16 px** | 77% | 77% | **73%** | **51%** | 0.40 s |
| MM-Grounding DINO T | 18 px | 81% | **80%** | 72% | 43% | 0.70 s |
| LLMDet T | 23 px | 82% | 79% | 56% | 24% | 0.67 s |
| OWLv2 L/14 | 23 px | 70% | 68% | 55% | 29% | 1.97 s |
| Grounding DINO T | 24 px | 72% | 71% | 54% | 19% | 0.54 s |
| OmDet-Turbo | 33 px | 70% | 60% | 28% | 10% | 0.13 s |
| OWL-ViT B/32 | never | 31% | 22% | 4% | 1% | 0.06 s |
| Grounding DINO B | never | 49% | 3% | 1% | 1% | 0.71 s |

The room columns evaluate each model's fitted curve at the size of folded
glasses from a corner camera (the table in §3).

**The uncomfortable conclusion above was about one model, not about open
vocabulary.** OWL-ViT B/32 is still the weakest detector measured: it never
reaches 50% recall on glasses at any size. But OWLv2 B/16 reaches it at 16 px
and MM-Grounding DINO at 18 px, smaller than the 30 px DETR-R50 needed on the
earlier curve. The two curves were measured differently, and DETR-R50's 30 px
marked only 41% recall, so the comparison gives a direction rather than a ratio.
The direction is enough: the route that can name glasses no longer pays for it
in small-object recall. For the tracker it is the difference between about 6
consecutive missed frames before glasses at 4.5 m are believed gone and the 24
that the DETR-R50 curve implied. `DetectorProfile` now carries these measured
curves, one per item (`DetectorProfile.measured_per_item`), so the mock
detector, the detectability tables and the tracker's absence figures all
reflect them.

**Bigger is not better.** Both large checkpoints did worse on glasses than their
small siblings at the same false-alarm cost. OWLv2 L/14 needs 23 px where B/16
needs 16, at five times the compute. Grounding DINO B scores glasses and phones
so low that they sink beneath its own false alarms. It was checked against the
model card's reference image on two library versions and boxes it correctly on
both, so this is the model's behaviour with a five-item prompt, not a bug.

**Keys are not solved by any of them.** Recall on every item, all sizes pooled,
at one false alarm per twenty images:

| Model | Glasses | Keys | Wallet | Remote | Phone |
|---|---|---|---|---|---|
| OWLv2 B/16 | 35% | 6% | 20% | 25% | 38% |
| MM-Grounding DINO T | 34% | 2% | 16% | 19% | 41% |
| OWLv2 L/14 | 27% | 7% | 21% | 27% | 46% |

The pooled figures mix six sizes, most of them below 22 px, so they rank models
rather than predict performance. Even so, the best key recall is 7%, and 16% at
four times the false-alarm budget. Keys are thin, reflective and varied in
shape, and at 10–21 px from a corner camera they are smaller than the size at
which any model reliably finds even glasses. Zero-shot detection does not
deliver keys. The realistic options are fine-tuning on this household's own keys
(Route A, which may still fail at 10 px), a camera close to where keys are
actually put down, or something other than vision.

**Drinking glasses are not the worry.** Of 46 labelled drinking glasses, seven
of the eight models called none "eyeglasses" at the glasses operating point, and
OmDet-Turbo called two.

**A library regression nearly erased two candidates.** In transformers 5.16.1,
MM-Grounding DINO and LLMDet produce plausible scores with wrong boxes. They
measured 0% recall at every size, which is what exposed it. Under
transformers 4.57.1 the same checkpoints box the reference image correctly, and
by recall on glasses at 4.5 m they rank second and fourth. Deploying either means pinning a library version that
passes a reference-image check.

**What this does not show.** LVIS glasses are mostly worn on faces, in
photographs taken at eye level; a folded pair on a coffee table, seen obliquely
from a ceiling corner, is a different picture. These numbers rank the models and
bound what is plausible. They are not the recall this room will see, which only
photographs from the real cameras can measure. Timings are a T4 in FP32; the
RTX 4060/4070 this will deploy on is faster.

**Half precision costs OWLv2 B/16 nothing measurable, and runs it 3.6× faster**
(109 ms per pass on the T4, against 397 ms). Re-run in FP16 on the same images,
recall at one false alarm per twenty images moved by at most one percentage
point on every item. Its glasses curve came out practically identical: 50% at
16 px, ceiling 77%. The one outlier is instructive rather than alarming.
Phones at the strictest budget, 0.01 false alarms per image, fell from 31% to
13%. That budget allows two false alarms across 208 images, so one slightly
higher-scoring FP16 false alarm is enough to move the threshold from 0.38 to
0.53. The strictest operating point is simply too thinly sampled to certify
anything, in either precision.

---

### The thing that makes all of this affordable

**This system does not need real-time inference.** It tracks household objects
that spend hours motionless. One frame per second per camera is generous; one
every few seconds is probably enough. That single observation converts the
small-object problem from "we need a fast detector" to "we can spend seconds
per frame", which puts high-resolution tiled inference within budget.

**This has since been measured rather than assumed** — `experiments/inference_cost.py`,
timed on this machine's CPU with no accelerator of any kind:

| | YOLOS-tiny | DETR-R50 | OWL-ViT B/32 |
|---|---|---|---|
| Single pass, 320 px input | 0.26 s | 0.71 s | — |
| Single pass, 1280×720 | — | — | 1.7 s |
| **Tiled at native resolution, 1280×720** | **5.7 s** | **11.7 s** | **11.8 s** |
| Four cameras, one full sweep | 23 s | 47 s | 47 s |
| Finds glasses, keys, a wallet? | **No** | **No** | **Yes** |

These move by roughly ±30% run to run on this machine — the same measurement
gave 7.0 s, 3.9 s and 5.7 s on three occasions, the slowest while a large
download was competing for it. Take them as "a few seconds per frame, tens of
seconds per room sweep". Nothing in the argument turns on the second decimal.

The last row is the one that decides it. OWL-ViT costs about twice the cheapest
COCO model and is the only one of the three that can detect the objects this
project exists to find.

So a tiled sweep of a four-camera room costs about half a minute on a CPU.
Sweeping every 60 seconds is comfortable, and by the tracking measurements an
object has to be absent for several frames before absence is believable
anyway — so a slow sweep costs little that the detector's recall was not
already costing.

The comparison that matters is against the cheap alternative: a single 320 px
pass is about 21× faster and, by the detectability figures, misses most of the
objects the system exists to find. **The time buys the recall.** That is the
trade, stated in measured numbers, and it is the reasoning that makes an
unremarkable hardware budget adequate.

---

## 4. Running it on Intel Iris Xe

The measured numbers above are **CPU only** — no GPU was used at all. That is
worth stating plainly, because it reframes the iGPU from a constraint into an
optimisation: the system is already affordable without it, and anything Iris
contributes is improvement rather than rescue.

No CUDA, so the PyTorch-on-GPU path is unavailable. The route is **export to
ONNX, run on ONNX Runtime**:

- **`onnxruntime-openvino`** — Intel's execution provider, the fastest option
  on Iris Xe and the one to try first.
- **`onnxruntime-directml`** — DirectML provider, works on any DX12 GPU
  including Iris. Easier to install, usually a little slower.
- **`onnxruntime`** (plain, CPU) — already installed in this environment.
  Slowest, but a perfectly valid baseline and the right thing to benchmark
  against so the report can say what the iGPU actually bought.

ONNX Runtime is MIT; OpenVINO is Apache-2.0. Neither adds a licence problem.

Export also decouples the final system from PyTorch entirely, which keeps the
deployed perception server's dependency footprint close to the spec's
numpy/opencv/scipy baseline plus one runtime.

**Benchmark all three providers and report the numbers.** "We chose the
OpenVINO provider because it was 3.2× faster than CPU on the same model" is a
result; "we used the GPU" is not.

---

## 5. Instance identity — the honest part

Spec §7: "The person wants *their* glasses, not any glasses", and a wrong
binding is worse than no binding.

The standard approach is an appearance embedding — CLIP (MIT), OpenCLIP (MIT),
or DINOv2 (Apache-2.0, but check: v1 was released CC-BY-NC and later
relicensed, and DINOv3 ships under a separate Meta licence that is *not*
Apache) — computed over the detection crop and compared against embeddings
captured when the item was registered.

**At these object sizes, expect this to work poorly.** A 17 px crop of folded
glasses contains almost no distinguishing information; two pairs of
wire-framed reading glasses will be indistinguishable, and so will one pair of
glasses and a crumpled receipt. This is not a defect in the embedding model, it
is a lack of pixels.

**Measured** (`experiments/tracking.py`), against a decoy of the same class at
a controlled appearance similarity. Distinguishing two objects that look
nothing alike is solved down to about 17 px; distinguishing two *similar*
objects is where it degrades — and it degrades into refusal:

| Decoy similarity | Correct | Unidentified | Wrong |
|---|---|---|---|
| 0.00–0.70 | 100% | 0% | 0% |
| 0.85 | 98% | 2% | 0% |
| 0.95 | 65% | 35% | 0% |

The Wrong column is zero in every condition tested, including ones with three
noisy observations of a 17 px object. That is not luck: it took a threshold
that scales with each track's measured appearance noise plus a minimum
evidence requirement, because every *fixed* threshold tried was wrong in one
direction or the other — tight enough to be safe on scarce evidence meant
refusing four cases in five it would have got right, and loose enough to
answer those meant 6% wrong bindings when evidence was scarce.

The design consequences, which are already built into the layers below:

- The mock detector models embedding quality as *degrading with apparent size*
  (`DetectorProfile.embedding_noise_at`), so the weak-signal path is exercised
  by the test suite rather than discovered in the home.
- The tracker must lean primarily on **spatial and temporal continuity** —
  this object has been on this counter since 14:32 and nothing has been near
  it — with appearance as a secondary check.
- "Unidentified" must be a normal, frequent, comfortable output. Spec §7
  requires it and the storage layer's query interface has to carry it without
  special-casing.

This is a genuinely defensible finding for the report, and a more interesting
one than a benchmark table: *appearance-based instance identity is not viable
at the apparent sizes that ceiling-mounted cameras produce, so the system must
be architected to work without it.*

---

## 6. What is built, and what to do next

**Built** (`perception/detection/huggingface.py`, `tiling.py`):

- `ClosedVocabularyDetector` — any COCO model (YOLOS, DETR, RT-DETR) behind the
  same interface the mock implements. Validated end to end against real weights
  and a real photograph.
- `OpenVocabularyDetector` — OWL-ViT, prompted with text. The only path to
  glasses, keys and wallets.
- `TiledDetector` — native-resolution inference over overlapping tiles, the fix
  for the resolution problem in §3. Model-agnostic, and tested with a real
  pixel-reading detector rather than the mock.
- Appearance embeddings taken from the decoder state of the query that produced
  each box, rather than recomputed from a crop.

Licences of what was actually introduced, per spec §2: YOLOS and DETR weights
Apache-2.0, OWL-ViT Apache-2.0, `transformers` Apache-2.0, `timm` Apache-2.0,
`torchvision` BSD-3-Clause.

`OpenVocabularyDetector` now defaults to OWLv2 B/16 with the benchmark's
prompts and per-item thresholds calibrated for one false alarm per twenty
images, and refuses to load if it cannot find the glasses in a reference
photograph where they should be. (An earlier note here said a plain name swap
to OWLv2 would misplace its boxes; current transformers already scales OWLv2's
boxes correctly, so that was wrong.)

**Done since this list was written:** the open-vocabulary shortlist has been
benchmarked on the recall-versus-size curve against human labels (§3); its
per-item curves have replaced `DetectorProfile`'s DETR-R50 curve; and the
ONNX/OpenVINO path has been measured on the Iris Xe.

**Next, in order:**

1. **Photograph the real items from the real camera positions** — folded
   glasses on the actual tables, keys where they are actually dropped — and
   measure OWLv2 B/16 on them with `experiments/room_photos.py`, which labels,
   detects and checks the result against this benchmark's prediction. LVIS
   ranks the models; only this measures the room.
2. **Measure OWLv2 B/16 in FP16 on the RTX 4060/4070.** On the T4 it matched
   FP32 on every item at the budgets that are well sampled, at 3.6× the speed.
   The server now runs it with `"precision": "float16"`, and the reference
   check at start-up refuses a GPU on which half precision moves the boxes;
   its speed there, and recall on the real photographs, are still to measure.
3. Decide what to do about keys: fine-tuning on this household's keys, a camera
   covering where they are put down, or a non-visual answer.
