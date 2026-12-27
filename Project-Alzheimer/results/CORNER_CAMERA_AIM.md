# Four upper-corner cameras

For the simulated 5 m by 4 m room with a 2.8 m ceiling, start with a
90-degree horizontal field of view. Aim each camera at the center of the
floor. At 2.60 m lens height, the required tilt is 41 degrees down from
horizontal. With the lens at 2.75 m, the tilt is 42.6 degrees. The optical
centers are 15 cm from both adjoining walls.

For a different room, place a temporary target at the center of the floor,
center it in each image, then calibrate each camera. Check each furniture
surface from at least two cameras, particularly the edges closest to a wall.

## Results

| Horizontal field | Lens height | Furniture with two usable sightlines | Phone detected in a usable pair | Remote detected in a usable pair |
|---|---:|---:|---:|---:|
| 100 degrees | 2.60 m | 100% | 31.7% | 45.9% |
| 90 degrees | 2.60 m | 100% | 37.7% | 48.9% |
| 85 degrees | 2.60 m | 99.8% | 40.2% | 49.0% |
| 90 degrees | 2.75 m | 100% | 36.5% | 48.8% |
| 85 degrees | 2.75 m | 99.0% | 38.9% | 48.9% |

All five configurations covered every sampled floor point with at least two
usable sightlines. The 85-degree lens improves the phone estimate slightly.
Its coverage drops to 96% on the kitchen counter at 2.75 m. The 90-degree
lens covers every sampled point at both mounting heights.

## Method

Run `python -m experiments.corner_camera_aim` from Project-Alzheimer.
The [data](corner_camera_aim.json) cover 24 combinations of field of view
and aim height, plus three higher mounting configurations. Each uses the
same 300 points per surface, with four furniture surfaces and a floor.
The simulated cameras use 1280 by 720 pixels and the room's default lens
distortion. A usable pair needs a ray angle of at least five degrees and
the object center inside the central 90% of both image dimensions.

The detection estimates use the project's OWLv2 size curves for a 15 cm
phone and a 16 cm remote. The calculation averages two scenarios equally.
One assumes independent detections. The other shares one difficulty draw
across cameras. This analysis uses a border margin and reports furniture
separately from the floor, so its percentages differ from the earlier
[whole-room estimate](FOUR_CAMERA_DETECTION.md).

The results assume unobstructed lines of sight, correct calibration and an
object visible from above. A usable pair still requires correct association
and triangulation before the rover can use a position.
