# Detection in the four-camera room

The [key detection follow-up](KEY_DETECTION_ALTERNATIVES.md) covers camera
placement, printed tags, single-camera depth and the optional tag adapter.

The current detector runs on each calibrated camera separately. Its boxes
stay in that camera's original pixel coordinates. The tracker associates
compatible detections and triangulates with the cameras' projection models.
A single matched view can produce a surface-dependent estimate, which the
assistant annotates and withholds from rover navigation.

## Detecting keys and triangulating them are different targets

The sensitivity analysis samples 60 positions on each configured room surface.
For each position it uses the existing OWLv2 recall curves and the apparent
size seen by each simulated camera. A usable pair also needs sufficient ray
separation. In the shared-difficulty scenario, half the draws share one
difficulty value across cameras. The probability of detection in each camera
stays the same as in the independent scenario. One stress case also blocks the
most favorable camera at each position. This simulation omits false boxes,
instance association failures, timing differences and real occlusion patterns.

| Object | Best single view | Four views with shared difficulty | At least two usable views | At least two usable views with best view blocked |
|---|---:|---:|---:|---:|
| Keys | 4.0% | 7.3% | 1.7% | 1.2% |
| Glasses | 74.9% | 86.4% | 76.4% | 57.0% |
| Remote | 45.3% | 64.8% | 45.0% | 30.9% |
| Phone | 39.9% | 56.5% | 30.4% | 18.2% |

In the four-view keys scenario, doubling effective object pixels increases
modeled detection in at least one camera from 7.3% to 17.9%. The probability of
two usable observations rises from 1.7% to 4.8%. This is a size sensitivity
check based on the existing curves. It assumes the extra detail reaches the
detector and leaves camera positions and optics otherwise fixed.

Run `python -m experiments.multiview_detection` in Project-Alzheimer to
regenerate the probabilities, including the breakdown by surface.
[Detailed results](multiview_detection.json).

## Prototype camera layout and detector improvements

1. **Design around two good looks at each drop zone.** Mark the key tray,
   coffee table, counter and other frequent surfaces. Aim the four cameras so
   two separated views cover each priority zone. Give the key tray a close
   view and another usable angle. Check each camera's key size and the
   second-best camera's key size in recorded frames. Use the actual images to
   judge focus, motion blur and glare.
2. **Spend detail on priority regions.** Run the full view for discovery.
   Optionally add an original-resolution crop for a known surface on selected
   cameras. The runtime restores the crop's boxes to the full image, removes
   duplicates within that view, then applies the normal cross-camera geometry.
   This keeps one camera from counting twice. The extra pass needs its own
   calibration against false alarms per room sweep. Slice-based inference has
   improved small-object benchmarks in other domains. [SAHI paper](https://arxiv.org/abs/2202.06934).
3. **Use geometry to recheck weak candidates.** A strong sighting can define
   a narrow band in another view. A bounded second pass in that band can
   recover a weak box with fewer false candidates than globally lowering
   scores. Require a compatible class, reprojection error and plausible
   triangulation angle. Leave conflicting same-class candidates unresolved.
   Similar calibrated association is used in multi-view multi-class detection.
   [MVDet paper](https://link.springer.com/article/10.1007/s10044-023-01168-6).
4. **Fine-tune for the camera viewpoint.** Keep a baseline OWLv2 run. Train a
   specialist with tabletop and ceiling-angle images, including partial keys,
   reflections and confusing metal objects. Compare crop-aware training and a
   higher-resolution backbone. Split by physical object and recording session
   so near-duplicate frames cannot land on both sides. Include all four views
   of a recording in the same split.
5. **Score what the assistant needs.** Per item and surface, measure how often
   at least one camera detects it, how often two views yield a correct 3D
   position, and how often the system reports the wrong item. Track XY error,
   stale sightings, false alarms per room sweep and latency. Log the original
   capture time for each camera and measure frame skew while items move.
   Treat four angles of one object as one trial when scoring room-level recall.

The optional runtime syntax is `--camera-crop CAMERA=X0,Y0,X1,Y1`. Repeat it
for several cameras or regions. Bounds refer to the calibrated native stream.
Use them for an experiment with fixed zones and retain the unchanged detector
configuration for the comparison.

Four full-frame passes plus a crop on two cameras means six model calls per
sweep. Start with those two crops on the same priority surface so they can
improve the chance of a triangulated fix. Measure timing with the intended
stream resolutions and hardware before adding regions across the room.

## Real-model crop comparison on public photos

On the Colab Tesla T4, OWLv2 processed the full image and optionally a fixed
center crop covering the middle 60% of each image dimension. The crop was the
same for every photo and did not use annotation locations. We mapped crop
boxes back to their original coordinates, removed boxes touching an interior
crop edge, and suppressed duplicates. Each policy had its own score cutoff
calibrated for at most five false alarms on 112 exhaustively labeled
calibration images. The cutoffs were then frozen for the 88 reserved photos
from the [keys holdout experiment](KEYS_HOLDOUT.md).

| OWLv2 policy | Calibrated score cutoff | Held-out keys found / 105 | False alarms / 83 eligible photos |
|---|---:|---:|---:|
| Full image | 0.487018 | 11 | 4 |
| Full image and center crop | 0.487643 | 12 | 4 |

A generic crop recovered one additional key in this sample. A camera-specific
crop aimed at a real drop zone remains a separate hypothesis to test.

The [guided cross-camera pilot](GUIDED_KEY_SEARCH.md) evaluates a second crop
when the first observation can seed the search.

## Timing and verification before detector integration

The runtime can now limit which cameras contribute to a detection sweep via
`runtime.max_inter_camera_skew_s`. It keeps the largest trusted group within
that capture-time window, with the newest group winning ties. A camera
outside the group is left out of that sweep. The option is disabled in the
example configuration until the actual capture delay is measured. Stream
timestamps indicate when the software received a frame and can differ from
actual exposure times.

The experimental three-view verifier requires a seed and two other
distinct views. Each candidate has to agree with the seed, and all selected
observations have to agree with the joint reprojection and capture-time checks.
It abstains if two candidates fit in one camera. This is a geometry utility
that can be evaluated before changing the production detector policy.

| Injected scenario, 300 sweeps each | Two-view accepted | Three-view accepted |
|---|---:|---:|
| True key-sized target | 298 | 281 |
| Unrelated false boxes | 21 | 0 |
| Same physical lookalike in several cameras | 298 | 260 |
| Candidate cameras delayed by 0.2 s | 0 | 0 |

The simulation uses the four calibrated virtual cameras, known approximate
table height, 0.65 px standard deviation of image-coordinate noise and an
assumed 80% chance for each supporting view to contain a candidate. It uses
a 0.12 s timestamp window and 4 px reprojection limit. These are test inputs
and require room-specific measurement before deployment.

Run `python -m experiments.four_camera_verification` for the
[raw results](four_camera_verification.json). The detector must still
distinguish actual keys from lookalikes seen consistently across views.
