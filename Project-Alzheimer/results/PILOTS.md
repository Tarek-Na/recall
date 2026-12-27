# CPU detector pilots, 22 December 2026

These are development measurements on public photographs. The default camera configuration is unchanged. For reproduction, run the following from Project-Alzheimer with the perception environment, its local YOLOS-tiny weights and the optional pilot dependencies.

```powershell
curl.exe -fS https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip -o .cache/lvis_v1_val.json.zip
python -m experiments.public_subset
python -m experiments.specialists keys
python -m experiments.specialists person
python -m experiments.reference_pilot
```

The sample uses [LVIS v1](https://www.lvisdataset.org/) validation annotations and 220 public COCO photographs in the local cache. Keep the photos local and consult each source image's licence before redistribution. Neither the photo files nor the annotation archive belong in a software release. The training code uses scikit-learn (BSD-3-Clause) and OpenCV. Only exhaustively annotated positives and verified negatives enter a class's sample. Images are shuffled with seed 42 within each class and presence group. Key training, threshold selection and evaluation use disjoint images. No tuning on the held-out split. These are small pilot splits from a public validation set, unsuitable for official benchmark claims.

| Task | Train images | Calibration images | Test images | Detected / labeled | Test false alarms | Seconds/image |
|---|---:|---:|---:|---:|---:|---:|
| Keys, HOG plus linear SVM | 50 | 25 | 25 | 0 / 33 | 2 | 0.210 |
| Anonymous people, cached YOLOS-tiny | 0 | 60 | 60 | 36 / 68 | 0 | 0.229 |

The operating point targets at most 0.05 false alarms per calibration image with IoU at least 0.5, one detection per annotation. Data and timings are in [keys_pilot.json](keys_pilot.json) and [person_pilot.json](person_pilot.json). Timing includes local processing under concurrent load. The small samples give imprecise estimates.

## Keys

The 32-pixel square HOG classifier scans a pyramid after 2x upsampling. The squashed SVM margin is a ranking score. At the calibrated cutoff 0.9963515984 the classifier missed every test key and exceeded the test false-alarm target. The weights are saved locally in `models/keys_pilot.npz` for reproduction. **Do not deploy this classifier.** The next experiment should use a larger dedicated training set with consistent keyring boxes, hard negatives and a separate untouched test set. The default OWLv2 path still needs close views to have a reasonable chance of seeing keys.

## Person boxes

The optional `--person-threshold 0.9771381626592407` flag on `python -m perception.run` adds a cached YOLOS-tiny pass with shortest edge 384. The tracker treats boxes as potential occluders. This detector provides no identity, has no role in rover collision prevention and missed 32 test instances. Its current cutoff applies only to this model and input size.

## Optional local object references

Pass `--reference glasses_reading=private/reading.png` once per enrolled object to the perception runtime. Use a tightly cropped, detailed local image with minimal background, no people and no other items. The object must be registered with `unique_in_home` false. Unenrolled objects keep the normal behavior. No image is uploaded. Keep reference crops and the private room file outside shared folders.

The adapter matches SIFT landmarks with a geometric consistency check. It rejects ambiguous matches, clipped boxes, crops below 40 pixels on either axis and insufficient landmarks. A fresh observation contradicting the previous visual code clears its accumulated appearance evidence. A track still needs repeated evidence to bind.

In [reference_pilot.json](reference_pilot.json) only 13 of 93 public key crops had enough texture to enroll. After a 7-degree rotation and 0.95 scaling, 9 crops matched their own reference. None of 8,308 cross-photo comparisons matched, including many rejected for inadequate detail. This measures image perturbations only. Background texture, duplicate possessions and different viewpoints can defeat this approach. Neither these results nor the simulated identity test validate ownership in a home.
