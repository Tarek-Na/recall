# Cross-camera guided search pilot

The [Colab notebook](../experiments/colab/Recall_guided_keys.ipynb) tests
whether OWLv2 can recover a second box after the full-frame pass misses it.
It uses the existing public LVIS photo splits, one original-size view and
three smaller, rotated views derived from each photo. These derived frames
share texture and use known image transforms. They lack real changes in
camera perspective, occlusion and lighting.

The anchor must be a detection from the full image at the previously
calibrated 0.487018 threshold. In each other view, the baseline searches the
full image for a geometrically compatible box at the same threshold. If
none qualifies, the guided policy searches a fixed 256-pixel region around
the projected anchor. The projection is deliberately shifted by 9 pixels
horizontally and 7 vertically. The ground truth is used only for scoring.
A confirmed key needs both boxes to match the same labeled instance at
IoU 0.5. A false pair is counted on exhaustively labeled scenes. The
crop's score cutoff is selected on calibration and frozen for evaluation.

## Results on the Tesla T4

The full-frame pairs already exceeded the calibration budget of five false
pairs in 112 eligible scenes. They produced 17 false pairs across two scenes.
The conservative crop cutoff of 0.570092 therefore allows no additional
calibration false pairs above the existing baseline.

| Policy | Reserved keys confirmed / 105 | False pairs / 83 eligible scenes | Scenes with a false pair |
|---|---:|---:|---:|
| Full-frame matching | 7 | 7 | 3 |
| Full frame plus guided crop, conservative cutoff | 7 | 7 | 3 |
| Full frame plus guided crop, exploratory cutoff of 0.02 | 8 | 17 | 6 |

The test contained 88 scenes. Only 11 of the 48 key-positive scenes produced
any high-score seed, and seed detections were sometimes incorrect. A guided
pass can only help after the seed stage. A bad source box can also persist in
several derived views of the same image, which explains why pair counts and
scene counts differ. The exploratory cutoff was inspected after the
conservative run.

The measured gain at a controlled cutoff was zero. Use the current
full-frame detector in the runtime and prioritize a closer or sharper anchor
camera for the key drop zone. Revisit guided crops with actual overlapping
views and score unique wrong locations per room sweep.

In the local code, [guided_search.py](../perception/geometry/guided_search.py)
uses camera calibration instead of image transforms. It projects a seed
ray through a height interval over an explicitly chosen support surface
and returns a bounded region in a second camera. This geometry code also
checks capture-time skew, class, reprojection error, height and surface
extent before accepting a triangulation. It remains an experimental
geometry utility pending a measurement with real synchronized cameras.
