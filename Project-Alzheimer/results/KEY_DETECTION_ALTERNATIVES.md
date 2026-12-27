# Key detection and camera placement

The optional ArUco adapter connects a printed marker to a registered item.
The two-view test runs from rendered camera images through tracking, SQLite,
the assistant and a simulated trip. The assistant withholds a destination
for the initial single-camera sighting. A second view produces a measured
location on the dining table, and the rover reaches a nearby free spot.

## What to use in the prototype

Keep the four wide cameras for general coverage. If keys are a priority,
test a tagged key ring and a pair of close views over the usual drop zone.
The layout depends on where people actually leave their belongings.
The simulated trade-off is substantial for glasses and remotes.

For the example room, the local runtime accepts
`--item-tag keys_front_door=49` with the existing calibrated room config.
The tag must use the room's ArUco dictionary and an ID distinct from every
calibration marker. Use a separate ID for each tracked item. The example
uses DICT_4X4_50. A 60 mm black square with white margins is a reasonable
starting point for a close-view trial. The tag's measured position represents
the key ring while the tag stays attached.

Enabling tags for a category replaces its generic detections with decoded
markers for enrolled items. Untagged keys of that category are omitted.
Other categories continue through their ordinary detection paths. The tracker
requires repeated observations and uses its existing appearance evidence
for the decoded identity. The stored coordinates use the ordinary geometry
and freshness rules. Single-view depth from the known tag size is an
experimental calculation only.

## Four cameras, three layouts

A simulation uses 50 positions per surface, 200 draws per position and the
existing OWLv2 size-dependent recall curves. Half the trials share an
object difficulty draw between cameras. The detail cameras use 50-degree
horizontal fields of view from opposite sides of the dining table, about
1.25 m sideways and 0.95 m above the target. The object size and optical
coverage determine the modeled detection probability. The table counts
a pair only when both views detect the target and the rays have sufficient
angle for triangulation.

| Layout | Keys on dining table, any view | Keys on dining table, usable pair | Keys across room, pair | Glasses across room, pair | Phone across room, pair | Remote across room, pair |
|---|---:|---:|---:|---:|---:|---:|
| Four wide | 7.0% | 1.5% | 1.6% | 77.2% | 30.6% | 45.4% |
| Three wide, one close | 24.4% | 2.4% | 1.5% | 66.5% | 25.1% | 37.2% |
| Two wide, two close | 33.4% | 12.4% | 3.5% | 58.8% | 25.9% | 31.9% |

The second-best view of a key on the table grew from a median 13 to
60 pixels with two close cameras. The room average weights each surface
equally. These curves predict the chance of a usable pair before
association, identity and tracking. [Layout results](key_camera_layouts.json)
and [other items and drift](layout_tradeoffs.json).

## Printed tag size and depth

A separate renderer projected the black square with a white border onto
a flat background, applied mild blur and noise, and ran OpenCV marker
detection. Among 32 sampled furniture positions in the wide layout,
25 and 40 mm tags yielded zero two-view reads in both lighting conditions.
The 60 mm tag gave six clear pairs and zero dim pairs. The 90 mm tag
gave 19 clear and four dim pairs. [Tag sizes](key_tag_geometry.json).

In the focused dining-table trial a 40 mm tag in dim, blurred conditions
gave zero two-view reads with four wide cameras, zero with one close
camera, and 29 of 50 with two close cameras. One close camera alone
read it at 33 positions. A second experiment used 100 table positions and
compared known-size single-camera pose with two-camera triangulation.

| Tag and condition | First camera pose count | First camera p95 error | Two-camera pairs | Two-camera p95 error |
|---|---:|---:|---:|---:|
| 40 mm clear | 80 | 47.5 mm | 62 | 0.58 mm |
| 60 mm clear | 79 | 17.6 mm | 60 | 0.41 mm |
| 40 mm dim and blurred | 67 | 188.1 mm | 58 | 0.78 mm |
| 60 mm dim and blurred | 77 | 85.3 mm | 60 | 0.51 mm |

When the second camera missed the dim 40 mm tag, the 11 first-camera
estimates had a p95 error of 235 mm. That exceeds the assistant's default
200 mm search radius. The two-camera figures assume exact calibration,
flat face-up tags and clean backgrounds. With 0.5 degrees of yaw error
in one camera, 17 of 29 pairs exceeded a 4 px reprojection budget.
The p95 position error rose to 8.83 mm before rejecting those pairs.
[Depth results](key_tag_depth.json).

## Detector and verification alternatives

A local HOG and linear SVM benchmark used 50 training images, 25
calibration images and 25 test images. The original classifier, two
rounds of hard-negative mining (1,800 added patches), and a three-aspect
scan each found zero of 33 held-out keys. False alarms were two, two
and one respectively. The scan was expensive and the training set small.
[Classifier results](key_hard_negatives.json).

With injected camera errors, tightening the two-view reprojection limit
from 4 to 1.5 px reduced unrelated matches from 28 to 12 per 300 trials.
A narrow height range cut them to eight but accepted only 131 of 300
varied-height targets. Three views rejected all unrelated matches while
accepting 262 varied-height targets. A physical lookalike still passed
in 268 trials. This supports using an explicit identity signal for
registered keys. [Verification results](verification_tradeoffs.json).

## Reproduction

Run the experiments from the perception project with the local environment.
The classifier requires the cached public LVIS subset and scikit-learn.

```powershell
python -m experiments.key_hard_negatives
python -m experiments.verification_tradeoffs
python -m experiments.key_tag_geometry
python -m experiments.key_camera_layouts
python -m experiments.key_tag_depth
python -m experiments.layout_tradeoffs
```

Run the cross-project test from FYP with
`Project-Alzheimer/.venv/Scripts/python.exe -m pytest test_recall_demo.py`.
