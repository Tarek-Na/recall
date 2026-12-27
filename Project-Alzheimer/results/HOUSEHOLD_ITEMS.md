# Household item detection

The [Colab notebook](../experiments/colab/Recall_household_items.ipynb)
runs the comparison on public photos. All inference ran on a Tesla T4.
The project can use these results to choose a short list of physical
objects for a four-camera test.

## Model choice

Use OWLv2 Base (patch 16, ensemble) for an initial household prototype.
For the five main items below, its average instance recall was 77%,
compared with 68% for MM Grounding DINO Tiny and 66% for OWLv2 Large.
Each item has equal weight in this comparison. The mean false alarm
rates per eligible image were 0.059, 0.084 and 0.054 respectively.
The target of 0.05 applied to calibration, and evaluation exceeded it
for some items. The five-item shortlist was chosen after reviewing the
results, so these figures are exploratory.

RF-DETR Small also found 28 of 37 phones and all 32 laptops. It was
the fastest and found more remotes, with 12 false alarms on 65 eligible
remote photos. It covers six of the ten items.

| Model | Mean time per photo | Four sequential photos |
|---|---:|---:|
| OWLv2 Base | 180 ms | 0.72 s |
| RF-DETR Small | 82 ms | 0.33 s |
| MM Grounding DINO Tiny | 366 ms | 1.46 s |
| OWLv2 Large | 523 ms | 2.09 s |

Four-photo estimates multiply the measured time by four and exclude
tracking, image acquisition and position estimation.

## Prototype items

Start with a phone, laptop, water bottle and backpack. These are common
household objects that can be borrowed for a test. OWLv2 Base located
at least one correct phone in 25 of 32 phone photos, a laptop in all
29 laptop photos, a water bottle in 21 of 25, and a backpack in 25 of 30.
A remote is also a reasonable candidate, with hits in 22 of 25 photos.
Backpacks and remotes need particular attention to false detections.

For clothing, a pair of shoes is a more promising test object than a
shirt or jacket. On the 94 additional photos with no COCO person annotation,
OWLv2 Base located 91 of 124 shoes, 4 of 45 shirts and 5 of 48 jackets.
The sample includes footwear in groups, so finding a particular person's
shoe requires a separate identity check.

## Model comparison

Each cell shows matched instances out of the annotations, followed by
false alarms out of eligible photos. A dash indicates an unsupported class.
A photo can contain multiple instances of the same class. For example, the
32 positive book photos contained 586 individual books.

| Item | OWLv2 Base | RF-DETR Small | MM DINO Tiny | OWLv2 Large |
|---|---:|---:|---:|---:|
| phone | 28/37 and 2/72 | 28/37 and 3/72 | 25/37 and 3/72 | 24/37 and 2/72 |
| remote | 36/48 and 4/65 | 43/48 and 12/65 | 33/48 and 10/65 | 38/48 and 7/65 |
| backpack | 34/55 and 7/69 | 27/55 and 1/69 | 31/55 and 7/69 | 26/55 and 5/69 |
| handbag | 15/56 and 3/70 | 31/56 and 6/70 | 10/56 and 3/70 | 16/56 and 6/70 |
| laptop | 32/32 and 5/69 | 32/32 and 5/69 | 31/32 and 2/69 | 29/32 and 2/69 |
| book | 10/586 and 5/65 | 17/586 and 1/65 | 12/586 and 5/65 | 7/586 and 0/65 |
| water bottle | 32/44 and 2/65 | — | 22/44 and 6/65 | 22/44 and 2/65 |
| shirt | 25/107 and 2/67 | — | 33/107 and 3/67 | 25/107 and 1/67 |
| jacket | 24/85 and 3/65 | — | 3/85 and 0/65 | 27/85 and 5/65 |
| shoe | 33/140 and 1/72 | — | 80/140 and 4/72 | 10/140 and 0/72 |

## Additional clothing photos

| Model | Shirts | Jackets | Shoes |
|---|---:|---:|---:|
| OWLv2 Base | 4/45 | 5/48 | 91/124 |
| MM Grounding DINO Tiny | 4/45 | 9/48 | 71/124 |
| OWLv2 Large | 6/45 | 11/48 | 92/124 |

## Clothing and people

The main evaluation set contained 107 shirts, 85 jackets and 140 shoes.
At least half of the annotated box overlapped a COCO person box for
105 shirts, 80 jackets and 121 shoes. This overlap is a proxy for proximity
to a person. The supplementary sample consists of separate LVIS training
photos selected for an annotated garment and no COCO person box. It
measures recall with the same frozen cutoffs. A missing person annotation
can also mean an incomplete label. MM Grounding DINO Tiny located a shoe in all 36 positive photos in the
main evaluation set. OWLv2 Base located a shoe in 18 of 36. The additional
photos favor OWLv2 Base and Large for footwear. Shirts and jackets remain
weak targets when no person is labeled.

## Method

The LVIS validation images were shuffled with seed 172 and divided by
image ID before selecting positives and verified negatives. The two
pools supplied 690 calibration photos and 679 evaluation photos. The
selection included photos of glasses and wallets, but the actual queries
and scores cover ten other categories. The open-vocabulary models received
all ten prompts together. RF-DETR Small uses the six matching COCO labels.
The generic COCO bottle class was excluded because the target is specifically
a water bottle.

Scores are calibrated separately for each model and item. The cutoff
permits at most 0.05 unmatched detections per eligible calibration photo.
It stays fixed for evaluation. A correct detection requires an intersection
over union of at least 0.5 and a unique match to a labeled instance.
False alarms count unmatched boxes on photos with exhaustive annotations
or verified absence for that class. The verified-absence count is also
reported separately in the [measurements](household_items.json).
Mean latency covers a single image including preprocessing and transferring
predictions to the CPU. RF-DETR Small and MM Grounding DINO Tiny shared the GPU for part of their
runs, so their timings include contention.

The test uses original public photographs. The results describe 2D
detection. A room trial still needs distinct camera viewpoints, identity
checks and a measurement of 3D location error.
