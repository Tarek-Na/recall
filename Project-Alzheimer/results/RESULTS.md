# Measured results

Spec §9's "must be measured and reported, with no pass/fail threshold" figures.
These are observations, not assertions -- the test suite covers the
pass/fail criteria separately.

Generated 2026-09-14 00:46:26 UTC · Python 3.14.3 · numpy 2.4.4

Regenerate with `python -m experiments.run_all`.

---

## Detectability: apparent object size

Camera: 1280 px wide, 100° horizontal FOV (f = 537 px), mounted at 2.60 m.

Sightlines run 1.9–6.5 m (median 4.7 m).

Apparent size at 0.75 m height, in the camera with the best view of each point:

| Object | Size | Median px | Min px | % of room < 15 px | Mean expected recall |
|---|---|---|---|---|---|
| book * | 0.22 m | 50 | 35 | 0% | 0.77 |
| remote | 0.16 m | 36 | 26 | 0% | 0.46 |
| phone | 0.15 m | 34 | 24 | 0% | 0.41 |
| glasses | 0.14 m | 32 | 23 | 0% | 0.75 |
| wallet | 0.11 m | 25 | 18 | 0% | 0.07 |
| mug * | 0.10 m | 23 | 16 | 0% | 0.68 |
| keys | 0.08 m | 18 | 13 | 19% | 0.04 |
| hearing_aid * | 0.03 m | 7 | 5 | 100% | 0.07 |

\* No measured curve for this item; the glasses curve stands in, and
flatters it. A 7 px hearing aid is not found 7% of the time.

### The factor that undoes all of the above: shrinking the frame

The sizes above are sizes **in the 1280 px frame**, and so are the
measured curves -- which therefore already include whatever the model
does to the frame internally (OWLv2 resizes it to 960 px). What they do
not include is a frame shrunk *before* it reaches the model: a
lower-resolution camera stream, or a resize to save compute. That
discards detail no model can recover. Median sizes in a frame
downscaled that way:

| Frame given to the detector | Scale | Glasses | Keys | Glasses recall | Keys recall |
|---|---|---|---|---|---|
| 416px | 0.33× | 10 px | 6 px | 0.19 | 0.00 |
| 640px | 0.50× | 16 px | 9 px | 0.47 | 0.02 |
| 960px | 0.75× | 24 px | 14 px | 0.72 | 0.03 |
| 1280px | 1.00× | 32 px | 18 px | 0.76 | 0.04 |

Hand the detector the full frame. Halving it to 640 px costs glasses
nearly 40% of their recall, because it lands them on the steepest part
of the curve. Keys have nothing to lose: they are unfindable at every
resolution here. Tiled inference over a higher-resolution camera is what
adds detail beyond the frame.

### What camera height buys

| Mounting height | Median glasses px | % room < 15 px | Mean recall | Multi-view coverage |
|---|---|---|---|---|
| 1.6 m | 44 | 0% | 0.76 | 100% |
| 2.0 m | 37 | 0% | 0.76 | 100% |
| 2.3 m | 34 | 0% | 0.76 | 100% |
| 2.6 m | 32 | 0% | 0.76 | 100% |

Lowering the cameras enlarges every object, and in this model it costs
nothing in coverage -- the cameras are aimed at the room centre with a
wide field of view, so overlap survives. That is a genuine result, but
note what the model does **not** include: occlusion by furniture and by
people. Mounting high is what buys sightlines over a sofa back and past
someone standing at the counter, and none of that appears in these
numbers. Treat the height column as an upper bound on what lowering the
cameras would gain.

For glasses it gains almost nothing: at 32 px and above, the measured
curve is already near its ceiling. The items that would benefit are the
small, hard ones -- keys and wallets -- and their curves are so low that
no mounting height in this range rescues them.

_Recall figures are OWLv2 B/16's per-item curves, measured against LVIS human labels at one false alarm per twenty images; items with no measured curve use the glasses curve. Apparent sizes are exact geometry and do not depend on any model._

## Detector recall against apparent size

The first measured replacement for the invented curve in `DetectorProfile`
-- since superseded by OWLv2 B/16's curves, measured against human labels
in the LVIS section below -- and the metric `docs/DETECTOR_SELECTION.md`
argues should decide the model: COCO mAP is dominated by objects far
larger than anything in this room.

Objects each detector finds confidently in 40 photographs are re-detected
as those photographs are embedded in progressively larger padded canvases.
Objects stay in their own scenes at native resolution -- nothing composited,
nothing resampled. Sizes are given as the equivalent in a 1280 px frame, so
they read directly against the camera geometry.

| Apparent size | YOLOS-tiny | DETR-R50 | OWL-ViT B/32 |
|---|---|---|---|
| 8-12 px | 0% | 6% | -- |
| 12-16 px | 0% | 13% | -- |
| 16-22 px | 13% | 22% | -- |
| 22-30 px | 16% | 30% | -- |
| 30-40 px | 25% | 49% | -- |
| 40-55 px | 34% | 68% | 0% |
| 55-75 px | 51% | 85% | 0% |
| 75-100 px | 54% | 78% | 25% |
| 100-140 px | 68% | 77% | 75% |

### Fitted, against the number that was invented

| Model | Size at half recall | Steepness | Ceiling |
|---|---|---|---|
| *(guessed, used until now)* | *18 px* | *0.30* | *0.97* |
| **YOLOS-tiny** | **71 px** | 0.03 | 0.93 |
| **DETR-R50** | **30 px** | 0.10 | 0.82 |
| **OWL-ViT B/32** | **121 px** | 0.04 | 1.00 |

**The guess was optimistic.** Even the best of these, DETR-R50, needs objects
about 30 px across to find half of them -- 1.7x the 18 px assumed.
Every figure computed from the old curve was correspondingly flattering.

Read against the camera geometry, this is the project's central
difficulty stated precisely. Folded glasses are 38 px at 2 m and 17 px
at 4.5 m from a corner camera. Those sit at or below the half-recall
point of every model measured here, which is the quantitative form of
the conclusion the spec anticipated: **camera placement and input
resolution matter more than model choice**, and no model on this list
rescues a 17 px object. (The GPU benchmark below measured models that
do: OWLv2 B/16 reaches 50% recall on glasses at 16 px.)

Note also how shallow the fitted curves are. The assumed steepness of
0.30 described a cliff; the measured ones describe a slope,
because the aggregate mixes classes of very different difficulty. A
keyboard survives shrinking that a spoon does not.

### What this is, and what it is not

**Relative recall.** Of the objects each detector sees at full resolution,
the fraction surviving reduction to a given share of the frame. Recall is
1.0 unpadded by construction. Absolute recall against human labels would
need the COCO annotation set, a 250 MB download this connection will not
deliver -- so these numbers compare models against each other and against
size, not against ground truth. The LVIS benchmark below does measure
against human labels, on a Colab GPU.

**Each model defines its own reference set**, being measured on what it
can see at full resolution. That is the fair comparison for degradation
with size, but it means a model that finds little to begin with is not
penalised here for that.

**The tiling benefit is measured elsewhere.** It needs photographs with
more detail than the detector's input consumes, and every image used here
is 640 px or less against an 800 px model input -- no surplus to recover.
See the tiling section below, run on 3840 px originals: the gain is 1.11x
at a 1280 px camera and 1.30x at 2560 px, so it is a question about camera
resolution rather than about inference strategy.

## Open-vocabulary detectors against human labels (LVIS)

Human-annotated LVIS validation photographs; each object shrunk through six
sizes by embedding it in a larger scene, then framed as a 1280x720 camera
would record it. Sizes are in that frame. Every model's threshold is set to
produce 0.05 false alarms per image under the official
federated LVIS rules, so recall is compared at equal false-alarm cost.

Run on a Tesla T4 in float32, torch 2.11.0+cu128, transformers 5.16.1; LVIS v1 val, 918 images, 2503 passes per model.

### Glasses, by apparent size

| Model | All sizes | <16 px | 16-22 px | 22-30 px | 30-40 px | 40-55 px | 55-100 px | >=100 px | 50% recall at | Ceiling | ms/pass (T4) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| *instances* | *1458* | *884* | *161* | *137* | *102* | *78* | *80* | *16* | | | |
| OmDet-Turbo (Swin-T) | 17% | 1% | 14% | 36% | 49% | 59% | 80% | 56% | 33 px | 70% | 126 |
| OWL-ViT B/32 | 5% | 0% | 1% | 7% | 15% | 32% | 34% | 12% | never | 31% | 64 |
| OWLv2 B/16 | 35% | 12% | 57% | 69% | 76% | 81% | 85% | 56% | 16 px | 77% | 397 |
| Grounding DINO T | 23% | 2% | 30% | 55% | 60% | 74% | 81% | 56% | 24 px | 72% | 545 |
| MM-Grounding DINO T † | 34% | 10% | 53% | 66% | 77% | 85% | 89% | 69% | 18 px | 81% | 698 |
| LLMDet T † | 27% | 5% | 33% | 58% | 71% | 83% | 86% | 75% | 23 px | 82% | 674 |
| Grounding DINO B | 3% | 0% | 0% | 1% | 2% | 8% | 25% | 50% | never | 49% | 709 |
| OWLv2 L/14 | 27% | 8% | 37% | 53% | 63% | 74% | 75% | 50% | 23 px | 70% | 1969 |

### Read against this room

Folded glasses from a corner camera, recall from each model's fitted curve,
and the consecutive missed frames the tracker needs before it believes they
are gone at 4.5 m (99% confidence, `frames_for_confident_absence`).

| Model | 2 m (38 px) | 3 m (25 px) | 4.5 m (17 px) | Frames to believe absence at 4.5 m |
|---|---|---|---|---|
| OmDet-Turbo (Swin-T) | 60% | 28% | 10% | 46 |
| OWL-ViT B/32 | 22% | 4% | 1% | 586 |
| OWLv2 B/16 | 77% | 73% | 51% | 6 |
| Grounding DINO T | 71% | 54% | 19% | 22 |
| MM-Grounding DINO T † | 80% | 72% | 43% | 8 |
| LLMDet T † | 79% | 56% | 24% | 17 |
| Grounding DINO B | 3% | 1% | 1% | 758 |
| OWLv2 L/14 | 68% | 55% | 29% | 13 |

### Every item, all sizes

| Model | glasses | keys | wallet | remote | phone |
|---|---|---|---|---|---|
| *instances* | *1458* | *618* | *174* | *852* | *780* |
| OmDet-Turbo (Swin-T) | 17% | 0% | 14% | 9% | 23% |
| OWL-ViT B/32 | 5% | 0% | 3% | 2% | 9% |
| OWLv2 B/16 | 35% | 6% | 20% | 25% | 38% |
| Grounding DINO T | 23% | 1% | 21% | 6% | 28% |
| MM-Grounding DINO T † | 34% | 2% | 16% | 19% | 41% |
| LLMDet T † | 27% | 0% | 9% | 23% | 38% |
| Grounding DINO B | 3% | 0% | 12% | 9% | 6% |
| OWLv2 L/14 | 27% | 7% | 21% | 27% | 46% |

### Does "eyeglasses" fire on a drinking glass?

Share of 46 labelled drinking glasses given an unmatched
"eyeglasses" box at the glasses operating point above. A small
sample: indicative only.

| Model | Drinking glasses called eyeglasses |
|---|---|
| OmDet-Turbo (Swin-T) | 4% |
| OWL-ViT B/32 | 0% |
| OWLv2 B/16 | 0% |
| Grounding DINO T | 0% |
| MM-Grounding DINO T † | 0% |
| LLMDet T † | 0% |
| Grounding DINO B | 0% |
| OWLv2 L/14 | 0% |

### Half precision: OWLv2 B/16

FP16 took 109 ms per pass against 397 ms in FP32 (3.6x). Recall, FP32 → FP16:

| Item | 0.01 false alarms/image | 0.05 false alarms/image | 0.2 false alarms/image |
|---|---|---|---|
| glasses | 8% → 8% | 35% → 35% | 43% → 43% |
| keys | 1% → 1% | 6% → 6% | 14% → 13% |
| wallet | 13% → 13% | 20% → 20% | 40% → 40% |
| remote | 16% → 16% | 25% → 25% | 35% → 35% |
| phone | 31% → 13% | 38% → 38% | 52% → 52% |

† Measured with transformers 4.57.1. MMGroundingDinoForObjectDetection in transformers 5.16.1 decodes wrong boxes (0% recall at every size); under 4.57.1 the same checkpoints box the model card's COCO cats image correctly.

Timings: OWLv2 L/14, MM-Grounding DINO T and LLMDet T ran concurrently and were re-timed alone afterwards on 30 sample images; OWLv2 B/16 was re-timed the same way as a reference.

Caveats: COCO photographs are not ceiling-camera views of a living room;
wallets have only 29 labelled instances; T4 timings indicate the direction
of an RTX 4060/4070's, not its magnitude.

## Positional accuracy under pixel noise

Horizontal error over points spread across every surface in the room.
The single-view column is given the **correct** surface, so it is the
best that path can do before any misidentification is counted.

| Pixel noise | Single view median | Single view p95 | Multi view median | Multi view p95 |
|---|---|---|---|---|
| 1 px | 0.6 cm | 1.6 cm | 0.5 cm | 1.1 cm |
| 2 px | 1.2 cm | 3.2 cm | 1.0 cm | 2.1 cm |
| 4 px | 2.4 cm | 6.3 cm | 2.0 cm | 4.2 cm |

## Error when the supporting surface is misidentified

Median **0.58 m**, 95th percentile **2.09 m**, worst 3.29 m, over 3100 camera-point-surface combinations.

This dwarfs the pixel-noise error above by an order of magnitude, and it
is systematic rather than random, so averaging over frames does not
reduce it. It is the justification for overlapping camera coverage:
a second camera removes the height assumption entirely.

Worst confusions, by median error:

| Confusion | Median | p95 | Max |
|---|---|---|---|
| kitchen_counter -> floor | 2.12 m | 3.13 m | 3.29 m |
| sideboard -> floor | 1.62 m | 2.34 m | 2.43 m |
| dining_table -> floor | 1.27 m | 1.66 m | 1.82 m |
| floor -> kitchen_counter | 1.25 m | 1.96 m | 2.06 m |
| kitchen_counter -> coffee_table | 1.15 m | 1.70 m | 1.79 m |
| floor -> sideboard | 1.09 m | 1.70 m | 1.79 m |
| floor -> dining_table | 1.02 m | 1.59 m | 1.68 m |
| coffee_table -> kitchen_counter | 0.77 m | 1.14 m | 1.21 m |

## Camera coverage

Fraction of the floor plan seen by two or more cameras -- that is, the
fraction where the system can triangulate and needs no height assumption.
Measured at 0.75 m, the height most objects in this room actually sit at.

| Cameras | Multi-view | Single-view only | Unseen |
|---|---|---|---|
| 1 | 0% | 98% | 2% |
| 2 | 96% | 4% | 0% |
| 3 | 100% | 0% | 0% |
| 4 | 100% | 0% | 0% |

Anywhere in the single-view column is somewhere the system inherits the
support-plane error measured in the accuracy section. That is what the
extra cameras are buying.

## Tracking

### Instance identity: how often the system must say it cannot tell

Spec §7 requires a track whose appearance signal is weak to stay
*unidentified* rather than be bound to the wrong item. One object is
placed in the room and two items are registered: the real one, and a
decoy of the same class at a controlled appearance similarity. Each
row is 40 trials.

**Wrong is zero in every row of both tables below.** That is the §7
guarantee holding. Everything else here is the price paid for it.

#### By apparent size, against a visually distinct decoy

| Object | Apparent size | Correct | Unidentified | Wrong | Not tracked |
|---|---|---|---|---|---|
| 30 cm | 49 px | 100% | 0% | 0% | 0% |
| 20 cm | 32 px | 100% | 0% | 0% | 0% |
| 14 cm | 23 px | 100% | 0% | 0% | 0% |
| 10 cm | 16 px | 100% | 0% | 0% | 0% |
| 6 cm | 10 px | 55% | 32% | 0% | 12% |
| 3 cm | 4 px | 0% | 5% | 0% | 95% |

Identity against a dissimilar object is close to solved down to about
17 px, and then collapses -- but into the *last* column, not into wrong
answers. Below roughly 10 px the object is not reliably detected at
all, so there is no track to identify. That is the detector's problem
rather than identity's, and it is the same cliff the detectability
section measures.

#### By how alike the two objects are, at 14 cm (folded reading glasses)

| Decoy similarity | Correct | Unidentified | Wrong |
|---|---|---|---|
| 0.00 | 100% | 0% | 0% |
| 0.30 | 100% | 0% | 0% |
| 0.50 | 100% | 0% | 0% |
| 0.70 | 100% | 0% | 0% |
| 0.85 | 100% | 0% | 0% |
| 0.95 | 78% | 22% | 0% |

Identity holds up until the two objects are almost the same, and then
degrades *into refusal* rather than into error. Even at 0.95 -- two
objects whose appearances are 95% aligned -- the system still names the
right one about two times in three and declines the rest. It never
names the wrong one.

An earlier version of this threshold made that a cliff instead of a
slope: a fixed margin refused *everything* past 0.85, correct cases
included. The separation demanded is **not a constant**, and getting
measuring. A fixed threshold is wrong in one direction or the other
depending on how much evidence a track has. Tested against a decoy at
similarity 0.9, in conditions with plentiful clean observations and
again with three noisy ones:

| Rule | Plentiful: correct | Plentiful: wrong | Scarce: correct | Scarce: wrong |
|---|---|---|---|---|
| Fixed margin 0.12 | 18% | 0% | 3% | 0% |
| Fixed margin 0.06 | 98% | 0% | 18% | **6%** |
| Scaled by noise, min 5 observations | 96% | 0% | 0% | 0% |

The tight fixed threshold buys safety by refusing four cases in five it
would have got right. The loose one buys those back and starts binding
objects to the wrong item. Scaling the requirement by the measured
noise in each track's own appearance observations -- and refusing to
bind at all below five of them -- gets the accuracy of the loose
setting with no wrong bindings in any condition tested.

The minimum-observations rule is doing separate work from the margin,
and it is worth saying why: three noisy crops can agree closely with
*each other* and still average out nearer the wrong item. The error is
in the mean, not the spread, so no margin test can see it. Only having
more observations helps.

So the difficulty is not identity in general. Anyone who owns one pair
of glasses is well served. Anyone who owns two similar pairs is the
reason this system says "I am not sure which" instead of guessing --
and telling someone with Alzheimer's to look in the wrong room, with
confidence, is the failure worth engineering hardest against.

### Latency: how fast the tracker reacts

Both directions depend on the detector's recall, and this is the same
finding as the detectability section arriving from another angle:
input resolution does not merely cost accuracy, it sets how
responsive everything above it can be.

| Detector recall | Frames to confirm | Frames to declare absent |
|---|---|---|
| 1.00 | 3 | 1.0 |
| 0.95 | 3 | 1.5 |
| 0.60 | 3 | 5.0 |
| 0.33 | 4 | 11.5 |

"Frames to declare absent" is the 99%-confidence figure from
`frames_for_confident_absence`. At recall 0.33 -- glasses at a 640 px
detector input -- the system must wait about twelve frames before
believing an object has gone, against under two at recall 0.95. A
tracker tuned for the second and deployed against the first tells the
person their glasses have vanished while they sit in plain view.

### Smoothing

| | Median | 95th percentile |
|---|---|---|
| Raw per-frame fix | 0.68 cm | 1.31 cm |
| Smoothed track | 0.24 cm | 0.45 cm |

Smoothing improves median error by a factor of 2.8. The larger benefit is not in the
median though: it is that a stationary object stops jittering across
the movement threshold, so it writes one row to the event log instead
of one every few frames.
## False alarms that repeat

The phone is in the person's pocket for 20 minutes; a picture frame on the sideboard is taken for a phone by some cameras. Detector: OWLv2's measured recall with random false alarms at its operating point. 2 runs each; "claiming" is the share of sweeps in which asking for the phone gets "I can see ... phone".

| repeated false alarm | dismissed when heard | first claim | claiming | claims after the dismissal |
|---|---|---|---|---|
| none (random false alarms only) | no | never | 0.0% | - |
| one camera, 30% of frames | no | 318 s (1 of 2 runs) | 36.8% | - |
| one camera, 30% of frames | yes | 318 s (1 of 2 runs) | 0.1% | 0 |
| one camera, 60% of frames | no | 26-56 s | 96.6% | - |
| one camera, 60% of frames | yes | 26-56 s | 0.2% | 0 |
| two cameras, 10% of frames | no | 6-394 s | 82.8% | - |
| two cameras, 10% of frames | yes | 6-394 s | 0.2% | 0 |
| two cameras, 30% of frames | no | 4 s | 99.7% | - |
| two cameras, 30% of frames | yes | 4 s | 0.2% | 0 |

The phone is marked `unique_in_home`, so the claim is about *your* phone: "I can see your phone now, probably on the sideboard." Without the mark it is "I don't know where to find your phone. I haven't seen it recently. I can see a phone on the sideboard right now, but I can't tell whose."

What dismissing costs, with the frame dismissed and then the real phone put down:

| real phone put down | found after | answer at the end |
|---|---|---|
| at the dismissed spot | never | I don't know where to find your phone. I haven't seen it recently. |
| on the dining table | 4 s | I can see your phone now, on the dining table. |
## People blocking the view

A person moves about the room for 60 minutes while glasses, phone, remote and wallet stay put; some camera's view of some item is blocked in 40% of sweeps. Every "disappeared" is false. 3 runs each, OWLv2's measured recall. Person-detection rates are assumed, not measured.

| detector | glasses: false gone /h | phone: false gone /h | remote: false gone /h | wallet: false gone /h | glasses visible | phone visible | remote visible | wallet visible | person tracks |
|---|---|---|---|---|---|---|---|---|---|
| nobody in the room | 0.0 | 0.0 | 0.0 | 3.0 | 100% | 100% | 100% | 98% | 0 |
| not looking for people | 0.0 | 0.3 | 0.0 | 1.7 | 100% | 100% | 100% | 97% | 0 |
| people found 95% of the time | 0.0 | 0.3 | 0.0 | 1.7 | 100% | 100% | 100% | 97% | 0 |
| people found 95%, no margin round their boxes | 0.0 | 0.3 | 0.0 | 1.7 | 100% | 100% | 100% | 97% | 0 |
| people found 80% of the time | 0.0 | 0.3 | 0.0 | 1.7 | 100% | 100% | 100% | 97% | 0 |

The cost, when someone really does take something: they walk to the dining table, pick up the glasses five seconds after arriving, stand there 25 s more, and leave.

| detector | reported gone after the glasses were taken | person out of the way after |
|---|---|---|
| not looking for people | 14 s, 14 s, 14 s | 26 s |
| people found 95% of the time | 14 s, 14 s, 14 s | 26 s |
| people found 95%, no margin round their boxes | 14 s, 14 s, 14 s | 26 s |
| people found 80% of the time | 14 s, 14 s, 14 s | 26 s |

The case the discount is for: someone sits at the dining table for 10 minutes with the glasses 5 cm in from the edge in front of them, hidden from every camera. "Taken": picked up a minute after sitting down, the person staying seated.

| cameras | detector | glasses still there: falsely gone | answered "visible" while seated | taken: reported gone after | taken: person got up after |
|---|---|---|---|---|---|
| 4 | not looking for people | 9 in 3 runs | 50% | never, never, never | 540 s |
| 4 | people found 95% of the time | 1 in 3 runs | 18% | 558 s, 560 s, 560 s | 540 s |
| 4 | people found 95%, no margin round their boxes | 1 in 3 runs | 18% | 558 s, 560 s, 560 s | 540 s |
| 4 | people found 80% of the time | 1 in 3 runs | 19% | 550 s, 552 s, 552 s | 540 s |
| 2 | not looking for people | 5 in 3 runs | 16% | never, never, never | 540 s |
| 2 | people found 95% of the time | 0 in 3 runs | 3% | 560 s, 558 s, 558 s | 540 s |
| 2 | people found 95%, no margin round their boxes | 0 in 3 runs | 3% | 560 s, 558 s, 558 s | 540 s |
| 2 | people found 80% of the time | 0 in 3 runs | 4% | 556 s, 554 s, 548 s | 540 s |
## Do OWLv2's misses persist? (measured)

OWLv2 B/16 (FP16, Colab T4) shown each of 317 LVIS photographs, framed as a 1280x720 camera would record them, 6 times with independent camera-like noise, JPEG re-encoding, exposure flicker and up to 1 px of shake; found = matched at the 0.05 false alarms per image threshold. The perturbation sizes are assumptions about consecutive IP-camera frames. The correlation time maps the latent correlation between two looks to the mock's model at a 2 s sweep, and is a lower bound: the part that is "hard from this view" lasts until the view changes.

| item | instances | latent correlation of two looks | correlation time |
|---|---|---|---|
| glasses | 911 | 0.96 | 49 s |
| keys | 331 | 0.87 | 14 s |
| phone | 503 | 0.96 | 51 s |
| remote | 568 | 0.97 | 64 s |
| wallet | 82 | 0.97 | 70 s |

Missed in every look, measured against what independence would give:

| item, size | found per look | missed in all looks | if independent |
|---|---|---|---|
| glasses, 12-16 px | 44% | 44% | 3% |
| glasses, 16-22 px | 60% | 31% | 0% |
| phone, 22-30 px | 42% | 47% | 4% |
| remote, 22-30 px | 39% | 51% | 5% |
| wallet, 40-55 px | 38% | 55% | 6% |

## Correlated misses

Glasses, phone, remote and wallet sit still for 30 minutes, then are all taken. OWLv2's measured recall is kept exactly, but each camera's hit or miss on each object persists for the stated time. 3 runs each. **The correlation time of a real detector has not been measured**; 0 s is the independence every absence figure above assumes.

| miss correlation | tracker assumes | glasses: false gone /h | phone: false gone /h | remote: false gone /h | wallet: false gone /h | glasses: longest unseen | phone: longest unseen | remote: longest unseen | wallet: longest unseen |
|---|---|---|---|---|---|---|---|---|---|
| 0 s | 0 s | 0.0 | 0.0 | 0.0 | 2.7 | 6 s | 14 s | 8 s | 62 s |
| 0 s | 60 s | 0.0 | 0.0 | 0.0 | 0.0 | 6 s | 14 s | 8 s | 62 s |
| 10 s | 0 s | 0.0 | 9.3 | 2.0 | 16.7 | 8 s | 28 s | 42 s | 94 s |
| 10 s | 60 s | 0.0 | 0.0 | 0.0 | 0.0 | 8 s | 28 s | 42 s | 94 s |
| 30 s | 0 s | 0.0 | 15.3 | 14.0 | 22.0 | 6 s | 50 s | 52 s | 264 s |
| 30 s | 60 s | 0.0 | 0.0 | 0.0 | 0.0 | 6 s | 50 s | 52 s | 264 s |
| 50 s | 0 s | 0.0 | 14.7 | 8.0 | 20.0 | 4 s | 80 s | 84 s | 614 s |
| 50 s | 60 s | 0.0 | 0.0 | 0.0 | 0.7 | 4 s | 80 s | 84 s | 1258 s |
| 70 s | 0 s | 0.7 | 14.0 | 4.0 | 16.7 | 16 s | 88 s | 68 s | 364 s |
| 70 s | 60 s | 0.0 | 0.0 | 0.0 | 0.7 | 16 s | 88 s | 68 s | 364 s |
| 120 s | 0 s | 2.0 | 13.3 | 8.0 | 16.7 | 80 s | 140 s | 62 s | 950 s |
| 120 s | 60 s | 0.0 | 0.0 | 0.0 | 0.7 | 80 s | 140 s | 62 s | 950 s |
| 300 s | 0 s | 0.7 | 4.7 | 6.0 | 8.0 | 24 s | 270 s | 224 s | 1374 s |
| 300 s | 60 s | 0.0 | 0.0 | 0.0 | 0.7 | 24 s | 270 s | 224 s | 1374 s |

And when they really are taken -- the cost side, which correlation should not change much:

| miss correlation | tracker assumes | glasses reported gone after | phone reported gone after | remote reported gone after | wallet reported gone after |
|---|---|---|---|---|---|
| 0 s | 0 s | 14 s | 12-14 s | 14 s | 36-52 s |
| 0 s | 60 s | 118 s | 296-358 s | 178 s | 1254-1676 s |
| 10 s | 0 s | 14 s | 14 s (1 never) | 12-14 s | 18-48 s |
| 10 s | 60 s | 118 s | 282-358 s | 118-176 s | 718-1498 s |
| 30 s | 0 s | 14 s | 14 s | 10-14 s | 12-118 s (1 never) |
| 30 s | 60 s | 118 s | 178-594 s | 118-234 s | 296-2192 s (1 never) |
| 50 s | 0 s | 14 s | 14 s (1 never) | 14 s | 116 s (2 never) |
| 50 s | 60 s | 118 s | 118-208 s | 118-178 s | 350-380 s (1 never) |
| 70 s | 0 s | 14 s | 14 s (1 never) | 14 s | 16-80 s |
| 70 s | 60 s | 118-178 s | 118-358 s | 118-178 s | 596-2038 s (1 never) |
| 120 s | 0 s | 14 s | 16-30 s (1 never) | 14 s | 14 s (2 never) |
| 120 s | 60 s | 118-178 s | 332-958 s | 118-178 s | 70-118 s (1 never) |
| 300 s | 0 s | 14 s | 14 s | 14 s (1 never) | never |
| 300 s | 60 s | 118 s | 118 s | 14-118 s | 100-264 s (1 never) |
## Pixels as a second witness to absence

Glasses, phone, remote and wallet sit still for 30 minutes, then are all taken; the detector's misses persist 50 s and the tracker counts absence in 60 s. Rendered frames: textured room, items as small dark patches, fresh sensor noise each frame. 3 runs each; removals watched for 20 minutes. Flat patches and Gaussian noise -- a real camera's compression and shadows are not modelled.

| condition | glasses: false gone /h | phone: false gone /h | remote: false gone /h | wallet: false gone /h | spots called changed while the item was there, /h |
|---|---|---|---|---|---|
| without the pixel check | 0.0 | 0.0 | 0.0 | 0.7 | 0.0 |
| with it | 0.0 | 0.0 | 0.0 | 0.7 | 0.0 |
| with it, light dropping to 75% halfway | 0.0 | 0.0 | 0.0 | 0.7 | 0.0 |

| condition | glasses reported gone after | phone reported gone after | remote reported gone after | wallet reported gone after |
|---|---|---|---|---|
| without the pixel check | 118 s | 118-208 s | 118-178 s | 350-380 s (1 not within the window) |
| with it | 14 s | 6-14 s | 14 s | 12-118 s |
| with it, light dropping to 75% halfway | 14 s | 6-14 s | 14 s | 12-118 s |

## Loopholes found in review

Each fix switched off and on in the same code. OWLv2's measured recall throughout.

| situation | measure | without the fix | with it |
|---|---|---|---|
| wallet sitting still for 40 min | declared gone, per hour | 60.0 | 0.0 |
| wallet then taken | reported gone after | 14 s | 66 s |
| glasses then taken | reported gone after | 14 s | 14 s |
| phone on the counter, 1 box in 5 called a remote, remote in a drawer | "I can see the remote" | 98% of the time | 0% |
| phone on a seat the surface model lacks | most confirmed phone tracks | 3 | 1 |
| | answer over 0.5 m out | 100% | 0% |
| | median error | 0.91 m | 0.003 m |
| 3 in 10 boxes duplicated | sweeps with a second track of one object | 82% | 0% |

Not fixed, and why view-joining needs three cameras when another object of the kind is about: rays to two *different* objects from two cameras meet within 5 cm, inside the room, in 5.2% of 18517 random pairings. Two views alone cannot tell one object from two without an appearance signal, and OWLv2 gives none.
## Inference cost on this machine

Measured on CPU -- this development machine has integrated graphics and
no CUDA device, so these are the numbers a modest deployment would see.
Frame 1280x720, median of 3 passes after a warm-up.

**Run these on an otherwise idle machine.** An earlier set of figures
was taken while a large download was running and came out close to
twice as slow across the board. Nothing about the conclusions changed,
but the absolute numbers did, and a timing measured under load is not
worth reporting.

| Model | 320 px | 480 px | 640 px | 800 px | 1080 px |
|---|---|---|---|---|---|
| YOLOS-tiny | 150 ms | 467 ms | 1238 ms | 2213 ms | 6060 ms |
| DETR-R50 | 497 ms | 1078 ms | 1783 ms | 3080 ms | 5202 ms |

Cost grows with input resolution roughly as the pixel count, which is
the trade the detectability section priced in recall: a detector run at
320 px is quick and half-blind to these objects.

### Tiled at native resolution

Timed for real, not extrapolated from the table above.

| Model | Passes per frame | Per pass | Seconds per frame | Four cameras |
|---|---|---|---|---|
| YOLOS-tiny | 7 | 583 ms | 4.1 s | 16 s |
| DETR-R50 | 7 | 1290 ms | 9.0 s | 36 s |

A full tiled sweep of one frame costs 4.1 s with YOLOS-tiny on a CPU with no
accelerator at all, so covering four cameras takes about 16 s.

That is a real cost and it rules some things out: this cannot run once a
second, and it cannot follow a person across a room. What it can do is
the job actually being asked of it. A pair of glasses left on a table is
still there a minute later, so sweeping the room every 60 s
misses nothing that matters -- and the tracking section's own figures
say the same thing from the other side, since an object has to be
absent for several frames before absence is believable anyway.

The comparison worth drawing is with the alternative. A single resized
pass at 320 px is about 27x cheaper than the tiled sweep, and would,
by the detectability figures, miss most of the objects this system
exists to find. Spending the time is what buys the recall.

These numbers need no GPU. Integrated graphics would improve on them
rather than being the constraint.

### The open-vocabulary model

OWL-ViT B/32, prompted with 8 phrases. Timed apart from the
table above because it has no comparable resolution setting -- it
resizes to a fixed 768 px whatever it is handed.

| | Seconds |
|---|---|
| Single pass, 1280x720 | 1.22 s |
| Tiled, 7 passes | 9.1 s |
| Four cameras, full sweep | 37 s |

That is 2.2x the cost of the cheapest COCO model above --
and it is the only one of the three that can find glasses, keys or a
wallet **at all**, since COCO has no class for any of them. Paying
that premium to detect the objects the project exists to find is not
a close decision.

Note that it gains less from tiling than the others do, because it
resizes every input to 768 px regardless: a 640 px tile is scaled up
to the same cost as a whole frame. Tiling still buys the recall --
each tile's objects are larger relative to that fixed input -- but
the per-pass saving the COCO models get from smaller tiles does not
apply here.

## Does tiling actually help?

The claim this project has leaned on throughout, finally measured rather
than argued. High-resolution photographs stand in for a camera; each is
downscaled to the resolution under test and detected both ways. The
reference set is what the detector finds in the full-resolution original
with tiling -- the most information it can be given.

DETR-R50, 10 photographs, 96 reference objects, 640 px tiles with 192 px overlap.

| Camera | Median object | Whole frame | Tiled | Gain | Tiled cost |
|---|---|---|---|---|---|
| 1280 px wide | 57 px | 59% | 66% | 1.11x | 7 passes |
| 1920 px wide | 86 px | 62% | 74% | 1.18x | 9 passes |
| 2560 px wide | 115 px | 62% | 81% | 1.30x | 19 passes |

### Reading this

At 1280 px the gain is 1.11x for 7x the inference. DETR resizes a
1280x720 frame to 1333x750 -- a slight *upscale* -- so there is no
surplus detail for tiling to recover, and the arithmetic predicts
exactly this.

At 2560 px the gain is 1.30x. The camera now
resolves more than the model consumes, and tiling is what reaches it.

**Tiling is a function of camera resolution, not a general-purpose
improvement.** Enabling it on a 720p camera feeding DETR costs several
times the compute for nothing. That is a correction to what this
project previously asserted: the claim that a detector 'halves every
object' was written with a 640 px input in mind, and is not true of
the model actually chosen at the frame size actually assumed.

The practical consequence points at hardware rather than software. If
the objects are too small -- and the recall curve says folded glasses
at 17-38 px sit at or below every measured model's half-recall point
-- the answers are a higher-resolution camera, or a closer one, with
tiling to exploit it. Tiling alone, at 720p, is not one of them.

## What the integrated GPU buys

The same forward pass on every runtime this machine offers. Timing is the
median of 7 passes after 3 warm-up passes, forward pass only, on 640x640 tiles.

Agreement is summed over 16 real tiles cut from desk photographs exactly as
the tiled pipeline cuts them, and split in two because only one half matters:

- **Found** -- the PyTorch model's objects the runtime still detects, same class,
  IoU at least 0.5. The gate. An object that vanishes is a real change.
- **Exact box** -- the stricter IoU 0.9. Reported, not gated on: see below for why.

### YOLOS-tiny

| Runtime | Device | Per pass | Speed-up | Tiled frame | Found | Exact box |
|---|---|---|---|---|---|---|
| PyTorch | CPU | 1075 ms | 1.0x | 7.5 s | 154/154 | 100% |
| ONNX Runtime | CPU | 1235 ms | 0.9x | 8.6 s | 154/154 | 100% |
| OpenVINO | CPU | 760 ms | 1.4x | 5.3 s | 154/154 | 100% |
| OpenVINO | GPU (Iris Xe), FP16 | 124 ms | 8.7x | 0.9 s | 154/154 | 97% |
| OpenVINO | GPU (Iris Xe), FP32 | 589 ms | 1.8x | 4.1 s | 154/154 | 100% |

Fastest runtime that finds every object: **OpenVINO on GPU (Iris Xe), FP16**, at 8.7x PyTorch. A tiled frame drops from 7.5 s to 0.9 s, and a four-camera sweep from 30 s to 3 s.

OpenVINO on GPU (Iris Xe), FP16 finds every object, but 5 boxes moved (weakest overlap IoU 0.52). The objects whose boxes moved: chair x2, dining table x2, laptop.

That is why the shipped detector still defaults to FP32. Every moved box
belongs to a large object with no crisp edge, which is encouraging -- and these
tiles contain very few small, well-defined items like glasses or keys, which is
where a few pixels of drift would matter most. FP16 is one argument away once it
has been measured on the objects this system actually tracks.

Start-up: the GPU spends **61.1 s** compiling the model from scratch. With OpenVINO's on-disk kernel cache that falls to **0.5 s** on later starts. The cold cost is paid once per install rather than once per run, which matters for a device that may be power-cycled in a home.

### DETR-R50

| Runtime | Device | Per pass | Speed-up | Tiled frame | Found | Exact box |
|---|---|---|---|---|---|---|
| PyTorch | CPU | 1889 ms | 1.0x | 13.2 s | 145/145 | 100% |
| ONNX Runtime | CPU | 629 ms | 3.0x | 4.4 s | 145/145 | 100% |
| OpenVINO | CPU | 724 ms | 2.6x | 5.1 s | 145/145 | 100% |
| OpenVINO | GPU (Iris Xe), FP16 | 201 ms | 9.4x | 1.4 s | 145/145 | 97% |
| OpenVINO | GPU (Iris Xe), FP32 | 433 ms | 4.4x | 3.0 s | 145/145 | 100% |

Fastest runtime that finds every object: **OpenVINO on GPU (Iris Xe), FP16**, at 9.4x PyTorch. A tiled frame drops from 13.2 s to 1.4 s, and a four-camera sweep from 53 s to 6 s.

OpenVINO on GPU (Iris Xe), FP16 finds every object, but 4 boxes moved (weakest overlap IoU 0.77). The objects whose boxes moved: keyboard x2, chair, dining table.

That is why the shipped detector still defaults to FP32. Every moved box
belongs to a large object with no crisp edge, which is encouraging -- and these
tiles contain very few small, well-defined items like glasses or keys, which is
where a few pixels of drift would matter most. FP16 is one argument away once it
has been measured on the objects this system actually tracks.

Start-up: the GPU spends **17.6 s** compiling the model from scratch. With OpenVINO's on-disk kernel cache that falls to **0.7 s** on later starts. The cold cost is paid once per install rather than once per run, which matters for a device that may be power-cycled in a home.
