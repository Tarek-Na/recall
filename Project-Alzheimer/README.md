# Perception server — item tracking and coordinate mapping

See the [four-camera detection plan and measurements](results/FOUR_CAMERA_DETECTION.md)
for overlapping room coverage, targeted native-resolution crops and key detection.

Cameras in, timestamped item positions out. The perception component of an
assistive robot for a person with Alzheimer's living at home: fixed cameras
track where everyday objects are, so that when the person asks "where are my
glasses", the system can answer with a position, an age, and a confidence.

Built to [`PERCEPTION_SPEC.md`](PERCEPTION_SPEC.md). This README covers setup,
configuration, the calibration procedure, running the server, and how the rest
of the system consumes this component.
[`ARCHITECTURE.md`](ARCHITECTURE.md) is the companion: what the parts are, how
a sweep flows through them, and which rules every part is written to keep.

---

## Status

| Stage | State |
|---|---|
| 1. Geometry — pixel ↔ world, calibration, uncertainty | **Done** |
| 2. Storage — timestamped, confidence-carrying records | **Done** |
| 3. Tracking — detections → stable identities | **Done** |
| 4. Detection interface + mock | **Done** |
| 5. Real detector | **Done** — closed- and open-vocabulary, both validated against real weights |
| 6. Calibration tooling — printable targets, lens, pose, drift check | **Done** |
| 7. Live runtime — streams, sweeps, events, dismissals | **Done** |
| 8. Critical review — eight loopholes found and fixed | **Done** ([below](#critical-review-loopholes-found-and-fixed)) |

Hardware validation still requires photographs from the real cameras, a lens
calibrated from a real stream, and FP16 timings on the deployment GPU. Nothing
has yet run against a real camera or a real room.

See the [workspace guide](../README.md) for current checks, public detector pilots and the integrated simulator. Everything above runs with no model, no camera and no GPU —
`python demo.py` walks the whole path end to end. Measured figures for the
report are in [`results/RESULTS.md`](results/RESULTS.md), regenerated with
`python -m experiments.run_all`.

### Four numbers worth knowing

**Pixel noise costs 1–2 cm of positional error. Getting the supporting surface
wrong costs a median of 0.58 m**, with a 95th percentile of 2.09 m. That is a
factor of roughly fifty, and unlike pixel noise it is systematic — it does not
average away over frames. It is the entire argument for overlapping camera
coverage, and why multi-camera triangulation is the default path here rather
than a fallback.

**Identity fails into refusal, never into error.** Across every condition
measured — object sizes from 49 px down to 2 px, decoys from visually distinct
to 95% identical, and detectors from clean to brutal — the system produced
**zero wrong bindings**. It pays for that in "I am not sure which", and the
size of that bill is measured too.

**Glasses 17 px across are found about half the time — by the right model.**
Folded glasses are 38 px at 2 m from a corner camera and 17 px at 4.5 m, and
that range is the project's central difficulty. Measured against human labels
on a GPU, at one false alarm per twenty images, OWLv2 B/16 reaches 50% recall
at 16 px, while the model this project started with, OWL-ViT B/32, never
reaches it at any size. Model choice turned out to matter as much as camera
placement — but no model tested finds keys more than 7% of the time.

**A detector's repeatable mistakes cost more than its random ones.** Random
false alarms land somewhere new each frame and never became objects in a
half-hour run. The same detector calling one phone box in five a "remote"
answered *"I can see the remote"* — about the phone, with the remote in a drawer
— 98% of the time; and a fixed wait before believing absence declared a wallet
sitting in plain view gone 60 times an hour. Both are now measured, fixed, and
[written up in full](#critical-review-loopholes-found-and-fixed).

---

## Setup

Python 3.10+. Everything except the real detector runs on `numpy`, `scipy` and
`opencv-python` alone — all BSD-3-Clause or Apache-2.0, so none of them
constrains how this coursework may be published.

Running an actual model additionally needs `torch`, `torchvision`,
`transformers` and `timm`; running it on the integrated GPU needs `onnx` and
`openvino`. All are BSD-3-Clause or Apache-2.0, and all are **optional**: the
test suite skips model-backed tests when weights or runtimes are absent, and
every other stage runs without them.

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
# source .venv/bin/activate     # Linux/macOS

pip install -e ".[test]"
pytest                          # 715 tests, ~4 minutes
python demo.py                  # the whole path, end to end
python -m experiments.run_all   # regenerate results/
```

Everything the installed package does, in the order an installation needs it:

| Command | What it is for |
|---|---|
| `python -m perception.calibrate` | print the targets, calibrate each lens and pose, check for drift |
| `python -m perception.run` | the server: streams in, events out |
| `python -m perception.sightings` | what it cannot name, and dismissing what is not an item |
| `python -m experiments.room_photos` | measure the detector on photographs of the real room |
| `python -m experiments.run_all` | regenerate every measured figure into `results/` |
| `python demo.py` | the whole pipeline on the synthetic room, no model needed |

> **Note on this machine's environment.** The venv was created with
> `include-system-site-packages = true` so it inherits the system Python's
> `numpy` and `scipy`, and OpenCV 4.10 was copied in from an existing
> install rather than downloaded, because the network here could not
> complete a 40 MB download. OpenCV ships `cp37-abi3` stable-ABI wheels, so
> the binary loads correctly on Python 3.14. On a machine with working
> network, `pip install -e ".[test]"` is all that is needed and will fetch a
> current OpenCV normally.

---

## Conventions — read these before changing anything

Fixed by spec §4. Other components depend on them, and getting them wrong
corrupts positions silently rather than raising.

- **World frame**: right-handed, metres, `Z` up, `Z = 0` at the floor. Origin
  anchored to a permanent physical marker.
- **Camera frame**: OpenCV convention — `x` right, `y` **down**, `z` forward.
- **Transforms** are named `<target>_from_<source>` and are stored
  `cam_from_world`, the same direction `cv2.solvePnP` returns. The inverse is
  always spelled out (`R_world_from_cam`), never implied.
- **Time**: UTC epoch seconds as a float. Never local time, never naive
  datetimes.
- **Units**: metres and seconds. No centimetres, no milliseconds, ever.

See [`perception/geometry/frames.py`](perception/geometry/frames.py).

---

## Calibration procedure

The software half is `perception.geometry.calibration`, driven by
`python -m perception.calibrate`; the physical half is below. Budget about
twenty minutes a camera the first time, and five to redo one that has been
bumped. None of it needs the GPU.

**1. Print the markers.**

```bash
python -m perception.calibrate markers --ids 0-5 --size-mm 150   # prints/marker_00.png ...
python -m perception.calibrate board                             # prints/board.png
```

Print at actual size, on **matte** paper — glare from ceiling lights defeats
detection. Then **measure the printed black square with a ruler** and use that
number, not the one you asked for; each page carries a 100 mm scale bar to
catch a printer that rescaled it. Measured on rendered images, with several
markers whose centres are tape-measured separately: a 3% size error is absorbed
(objects still within 0.4 cm), and a 7% error makes every camera refuse to
calibrate. **Print each marker id exactly once** — a duplicate is refused.

The board's size does not matter (a lens calibrates the same at any scale), but
it must be flat: tape it to something rigid.

**2. Calibrate each camera's lens, once per physical camera.**

```bash
python -m perception.calibrate intrinsics --camera cam_sw --config config/room.json
```

This opens the camera's stream at the resolution the server will use and saves
a view each time you press space; `c` solves. Hold the board close, **tilted
well away from facing the camera**, and take it into every part of the picture,
corners included — the shaded cells show where it has been. Views are kept in
`captures/cam_sw/`, so `--frames captures/cam_sw` solves again without the
camera. The result goes to `config/intrinsics/cam_sw.json`.

Pose estimation assumes an undistorted image, and a pose solved against an
uncalibrated lens absorbs the distortion: it fits the calibration points well
and is wrong everywhere else. **A lens fit that looks good can also be wrong.**
Measured on rendered views of a 100° lens, OpenCV's `calibrateCamera` stopped
at focal lengths 23–30% too long — rays 9–11° wrong at the picture's edges — at
a reprojection error of 0.4–0.5 px, while the true lens fitted the same views
better. `solve_intrinsics` minimises the same error to convergence from several
starting fields of view and keeps the best (edge rays within 0.3–1.6° in every
case measured); it also warns about the view sets that caused trouble: nothing
tilted past 40°, picture corners the board never reached, single bad views.

**3. Place the markers flat, at measured positions,** several in each camera's
view. One marker yields a solution but a noise-sensitive one, and the code will
warn you about it.

**4. Designate one permanent marker as the canonical origin.** Record it as
`origin_marker_id` in the config. Every other position is measured relative to
it. Without this, re-calibrating the room silently invalidates every coordinate
already in the item database.

**5. Solve each camera's position, and save it.**

```bash
python -m perception.calibrate pose --camera cam_sw --config config/room.json
```

It averages the markers over ten frames, solves, and writes the camera into the
configuration, keeping the previous file as a dated `.bak`. `--dry-run` reports
without saving. A recalibration also reports how far the camera moved and
turned since the last one.

`solve_camera_pose` **raises rather than returning a bad pose**. Three gates:

- reprojection RMS within `budget_px`,
- at least 60% of the points kept by RANSAC,
- the solved camera is physically above its own markers.

The last two exist because **a good reprojection error does not certify a
pose**. With a roughly symmetric marker layout, pairing corners with world
points in reverse order yields a pose that fits a six-point subset at 0.64 px —
inside any sane budget — while placing the camera 2.7 m *below the floor*,
9 m from where it actually is. There is a test pinning that case down.

The command adds what an installer needs to fix a problem rather than just
hear about it: a camera solved outside the room is refused (a layout typed in
centimetres, or not measured from the origin marker); a marker whose measured
position disagrees with the rest is named (placed 30 cm wrong, RANSAC outvotes
it and the tool says "marker 3 is 19.8 px from where its measured position puts
it"); and when the whole solve fails, it tries leaving each marker out in turn
to find the one to re-measure. On rendered frames through the calibrated lens,
cameras land within 0.3–0.8 cm and 0.04–0.11° of where they really are.

**6. Take the markers up — except the permanent one.** Fiducials on the floor
of a patient's home are a trip hazard and visual clutter.

**7. Check for drift, every few minutes, forever.** This was the most serious
weakness found by testing on rendered images. A camera knocked by **one degree**
after calibration puts every triangulated position off by about **5 cm** — and
the cameras' rays then disagree by only 2.6 cm, inside the tracker's 5 cm merge
gate, so nothing downstream notices. The system keeps reporting confident,
wrong coordinates.

The permanent marker catches it. The same one-degree knock moves it by 9–10 px
in the image, against 0.4–0.55 px for an undisturbed camera:

```python
from perception.geometry.calibration import calibration_drift_px, DEFAULT_DRIFT_BUDGET_PX

drift = calibration_drift_px(camera, layout.corners_world(origin_id), detected_corners)
if drift > DEFAULT_DRIFT_BUDGET_PX:   # 3 px: catches knocks of half a degree or more
    ...  # stop trusting this camera and recalibrate
```

This only protects cameras that can see a permanent marker, so **give every
camera one**, not just the origin's. The server runs this check itself every
`drift_check_interval_s`; to run it by hand, after taking the temporary markers
up or whenever a camera may have been knocked:

```bash
python -m perception.calibrate check --config config/room.json
```

---

## Configuration

One JSON file per installation: room, surfaces, calibrated cameras, marker
layout, items. Worked example, fully populated, in
[`config/room.example.json`](config/room.example.json).

JSON rather than YAML deliberately — spec §2 caps phase 1 at three
dependencies, and this file is written by software (calibration persists poses
into it) as often as by hand.

The part that repays care is the **surface model**: every horizontal surface in
the room, with its height and extent.

```json
{ "name": "kitchen_counter", "height_m": 0.92,
  "x_bounds": [3.6, 5.0], "y_bounds": [0.0, 0.8] }
```

Extents are axis-aligned rectangles, which is a deliberate simplification: a
rectangle slightly *larger* than the real furniture is easy to measure with a
tape and safe, because an over-large extent shows up as reduced confidence
rather than as a confident wrong answer.

The loader is hostile to malformed input — a surface at `75.0` instead of
`0.75` is rejected as a units error rather than putting the dining table in
the loft.

Two optional sections describe the live system, both validated as strictly as
the rest. `detector`:

| Field | Default | Meaning |
|---|---|---|
| `model` | `google/owlv2-base-patch16-ensemble` | a local folder of weights, or a Hub id |
| `device` | `cpu` | `cpu`, `cuda` or `cuda:N` |
| `precision` | `float32` | `float16` on a GPU: 3.6× faster on a T4, recall within a point |
| `false_alarms_per_image` | `0.05` | which calibrated threshold per item: `0.01`, `0.05`, `0.2`, or `null` for none |
| `prompts` | `null` | phrase → label; `null` means the benchmark's own prompts |
| `score_threshold` | `0.08` | for any prompt without a calibrated threshold |
| `nms_iou` | `0.5` | overlap above which a second box of one label is dropped; `null` keeps every box |
| `local_files_only` | `true` | never contact the Hub, so the home needs no internet to start |
| `verify_on_load` | `true` | run the reference photograph and refuse to start if it is wrong |

`runtime`:

| Field | Default | Meaning |
|---|---|---|
| `streams` | — | camera name → device index, `rtsp://` URL, or video file |
| `sweep_interval_s` | `2.0` | seconds between sweeps; household objects sit still for hours |
| `database` | `data/items.sqlite` | the event log the interaction layer reads |
| `max_frame_age_s` | `1.5` | older frames are not used, and never combined with fresh ones |
| `drift_check_interval_s` | `300.0` | how often each camera checks its permanent markers |
| `drift_budget_px` | `3.0` | marker movement that means the camera has been knocked |
| `permanent_marker_ids` | `null` | markers left on the walls; `null` means just the origin marker |
| `aruco_dictionary` | `DICT_4X4_50` | must match what was printed |

The tracker's own thresholds (`TrackerConfig`: confirmation, absence
confidence, gates, identity margins) are code rather than configuration,
because every one of them is derived from a measurement in `results/` and
changing one without redoing that measurement is how a system starts lying.

The validation this file gets:

- **An item the detector has no prompt for is refused.** Registering a hearing
  aid with a detector that cannot look for one would otherwise produce "not
  seen" forever.
- **A permanent marker with no placement is refused.** A stream for a camera
  with no calibration yet is only a warning, because that is the normal state of
  a room being calibrated one camera at a time.
- **Half precision on a CPU is refused.** `"precision": "float16"` ran OWLv2
  3.6× faster on a T4 with recall unchanged to within a percentage point; on a
  CPU it would be slower. The reference check at start-up is what confirms it
  on the GPU actually in use.
- `RoomConfig.warnings()` — printed at start-up — names what will not stop the
  system but must not surprise anyone: items the benchmark says are barely
  findable (keys, 6%), prompts with no calibrated threshold, cameras without a
  stream, and cameras that cannot see any permanent marker, so a knock would
  go unnoticed.

Items can have two optional fields:

```json
{ "item_id": "remote_tv", "label": "remote", "display_name": "the TV remote",
  "unique_in_home": true }
```

It is the installer saying there is no other remote in the home, and it is the
only way the system can answer for *this* remote rather than for "a remote":
OWLv2 gives no appearance signal that could tell two apart. It is a statement,
not evidence — a visitor's remote would be reported as this one — so the
tracker refuses it the moment the evidence disagrees (two remotes in view at
once), and the loader refuses it on a label two items share.

For `size_m`, give the three outer dimensions in metres in any order, for
example `"size_m": [0.6, 0.4, 0.2]` for a suitcase. If every item of that
label has a size, the tracker sets aside a track whose largest view is below
70% of every item's diagonal. It keeps following the track without reporting
or binding it. A match by appearance takes precedence.

---

## Running it

```bash
python -m perception.run --config config/room.json               # until Ctrl+C
python -m perception.run --config config/room.json --sweeps 5 --verbose
```

On start-up the server loads and validates the configuration, prints its
warnings, and loads the detector, which checks itself against its reference
photograph and **refuses to start** if it gets it wrong. It then opens every
stream and sweeps: the newest frame from each camera, detection, tracking, and
a database row when something changes. Two things keep bad input out:

- **Stale frames are not used.** Each frame carries its capture time; a frozen
  stream still returning its last picture must not pass for a still room.
  Network streams are read on their own threads, newest frame only, and
  reconnect with backoff when they drop.
- **A knocked camera is left out.** Every `drift_check_interval_s` each camera
  finds its permanent markers and compares them with where calibration says
  they are. If all of them have moved beyond the budget, the camera is excluded
  until it checks out again; if only some have, a marker was probably moved
  instead, and that is logged as a warning.
- **A frame at the wrong resolution is left out.** A stream switched to its
  low-resolution sub-stream, or a camera swapped for another model, would put
  every pixel coordinate in the wrong place; the camera is skipped with the
  reason instead.

**A camera that did not look is not evidence.** The tracker is told which
cameras each sweep actually used, and an object counts as missed only when one
of them had its position in view. If every camera that could see it is out — a
frozen stream, a failed drift check, the detector throwing on that camera's
frame — the object is neither reported gone nor re-confirmed: after
`visible_timeout_s` it reads as *seen earlier* ("I last saw the TV remote on the
coffee table, about 10 minutes ago"), and when the cameras return it is either
still there, with no new event, or looked for for `lost_after_s` and then
recorded as gone. Each camera dropping out and coming back is logged once.
"In view" means field of view only: furniture in the way is not modelled.

The server logs each exception that escapes a sweep. A successful sweep resets
the failure count, even when every camera is skipped. After 10 consecutive
failures by default, the server closes the streams and database and exits with
code 3 so a service manager can restart it. Set `runtime.max_consecutive_failures`
to a positive integer to change the limit. On the development laptop's CPU one
sweep of four cameras takes about 45 s with OWLv2, so the live loop belongs on
the RTX 4060/4070; `--sweeps` with video files is the way to try a
configuration out anywhere.

Three more things the loop does because a home is not a laboratory:

- **It sizes "visible" to its own pace.** The window an object stays *visible*
  for after its last confirmation is published to the database, at three sweep
  periods or ten seconds, whichever is larger. On a machine taking 45 s a sweep
  a fixed ten seconds would flip every answer between "I can see it" and "I
  last saw it" between sweeps — and the interaction layer, reading the same
  file, answers by the same rule.
- **A hung stream is given up on after 10 s**, not OpenCV's thirty, so the
  reader thread can reconnect instead of holding a camera that has stopped
  talking. Camera passwords are redacted from anything logged.
- **Track ids carry the run's start time.** They outlive the process in the
  sightings table, and a restart numbering from one again would merge a new
  object with yesterday's.

### Things it keeps mistaking for an item

The tracker's defence against false alarms — a detection only one camera
reports must agree with itself ten times — works because random false alarms
land somewhere new each frame: at OWLv2's operating point, a quarter of one per
camera per frame never produced a claim in the simulation. An open-vocabulary
detector's worst false alarms are not random. A picture frame that reads as a
phone from one camera reads as one every frame, and it is confirmed like a real
phone. Measured with the phone in the person's pocket for twenty minutes
(`experiments/confusers.py`):

| picture frame taken for a phone by | first claim | claiming |
|---|---|---|
| one camera, in 60% of frames | 26–56 s | 97% of the time |
| two cameras, in 10% of frames | 6–394 s | 82% |
| two cameras, in 30% of frames | 4 s | 100% |

With the phone marked `unique_in_home`, the claim is *"I can see your phone
now, probably on the sideboard"* — the confident wrong answer spec §1 is written to
prevent. Nothing in the tracker can tell the frame from a phone, because the
only evidence is the detector's. So a person says so:

```bash
python -m perception.sightings --config config/room.json                   # what it cannot name
python -m perception.sightings --config config/room.json dismiss track_0007 --note "picture frame"
python -m perception.sightings --config config/room.json dismissals        # and restore <id>
```

A dismissal records that the thing of that kind within 0.3 m of that spot is not
one. The server picks it up within a sweep: the track is still followed, so its
false alarms do not spawn new ones, but it is never reported, never bound to an
item, and no longer stops the real phone being bound when both are in view. In
the same runs, every dismissed claim stopped for good. The cost is deliberate
and measured: a real phone later put down *at the dismissed spot* is never
reported — the answer is "I don't know", not a wrong place — while one put down
on the dining table was found in 4 s. An identity resting on appearance
outweighs a dismissal.

**At installation**, put every item away, run the server for ten minutes, and
list the sightings: everything listed is something the detector mistakes for an
item. `dismiss --all-visible` dismisses them all.

---

## How the rest of the system consumes this

The boundary is deliberately narrow, so the robot and interaction layers can be
developed against it independently.

### The interaction layer asks where things are

```python
from perception.storage import ItemStore

# The server's database; read_only so this process can never write to it or
# hold the server up.
store = ItemStore("data/items.sqlite", read_only=True)
status = store.where_is("glasses_reading")

status.status            # "visible" | "seen_earlier" | "unknown"
status.position_world    # (3,) metres in the map frame, or None
status.age_seconds       # how old the information is
status.confidence
status.surface_name      # "kitchen_counter", or None
status.describe()        # "I last saw your reading glasses on the kitchen
                         #  counter, about 10 minutes ago."
```

The interaction layer is a separate process reading the file the server is
writing. The server keeps the database in SQLite's write-ahead-log mode, so
neither waits for the other: with a busy writer, looking up twenty items took
2 ms, against 1.7 s in SQLite's default mode. Keep the database on a local disk.

Three guarantees this interface makes, all of them from spec §6:

- **It never returns `None` and never raises for an unknown item.** The
  unknown case arrives as an ordinary `ItemStatus`, so a caller that forgets to
  special-case it still behaves correctly. "I don't know where it is" is a
  first-class answer.
- **A position never arrives without its age.** Constructing an `ItemStatus`
  with a position and no age raises. That is what stops a stale record being
  presented as a current fact.
- **It never fabricates a position.**

`to_dict()` gives a JSON-safe form for crossing the process boundary to the
interaction layer, and the age travels with it.

**Objects nobody can vouch for.** Most sightings from the real detector cannot
be tied to a registered item — spec §7 forbids guessing, and OWLv2 gives no
appearance signal to go on. They are stored as sightings of a *kind*, and
offered when the item itself is not in view:

```python
store.where_is("keys_front_door").describe()
# "I don't know where to find your door keys. I haven't seen it recently.
#  I can see some keys on the kitchen counter right now, but I can't tell whose."

status.unidentified_sightings   # the sightings, newest first, each with its own age
status.identity_basis           # "appearance" | "unique_in_home" | None
```

When the person says "that's not my phone", the interaction layer can pass it
on with a store opened for writing — the one exception to reading only:

```python
ItemStore("data/items.sqlite").dismiss("phone", status.position_world, note="said by Mum")
```

**Visible means confirmed, not merely recorded.** Rows are written only when
something changes, so a pair of glasses left on a table writes one row and then
nothing. The store also keeps, per item, the last time the tracker confirmed it
still there (one row per item, overwritten, not an event), which is what keeps
an object in plain view reading as *visible* an hour later. It is confirmed only
by a sweep in which a working camera had it in view, so an object hidden by a
camera outage goes from *visible* to *seen earlier*, never to gone.

### What the database holds

Six tables, in [`perception/storage/store.py`](perception/storage/store.py).
The first three are the record of what was observed, `dismissals` is what a
person has said, and the last two are state the server keeps so that its answers
and a reader's stay the same.

| Table | Rows | Why |
|---|---|---|
| `items` | one per registered item: label, display name, when it was first registered | the label cannot change later — the old positions were sightings of a different kind of thing |
| `events` | append-only `appeared` / `moved` / `disappeared`, with position, confidence, method, cameras, surface, track | the record. Never updated, never deleted, so it is always what was observed |
| `sightings` | the same event grammar per *unidentified* track, plus `identified` | objects of a known kind that cannot be tied to an item |
| `dismissals` | "no object of this kind within `radius_m` of this spot", with a note | a person's word, the only thing that can overrule a repeated false alarm |
| `last_confirmed` | one row per item or track, overwritten: when the tracker last confirmed it | a stationary object writes one event and then nothing; this is what keeps it *visible* |
| `settings` | the server's `visible_timeout_s` | so a reader in another process answers by the same rule as the server, whatever pace it sweeps at |

### The robot controller wants a pose to drive to

It does not talk to this component. It receives a world-frame coordinate from
the interaction layer and plans its own approach — computing where the robot
should stand is explicitly out of scope here (spec §10).

The only contract is the **world frame**: `Z` up, metres, origin at the
canonical marker. As long as the robot's map shares that origin, a coordinate
from this component is directly usable.

### Anything that wants a position from observations

```python
from perception.config import RoomConfig

estimator = RoomConfig.load("config/room.json").estimator()
fix = estimator.estimate([("cam_sw", (640, 380)), ("cam_ne", (410, 295))])

fix.point_world      # (3,) metres
fix.confidence       # 0..1
fix.method           # "multi_view" | "single_view"
fix.surface_assumed  # does the answer DEPEND on the surface being right?
```

`surface_assumed` is the field to check. In the multi-view path the surface is
just a label on an independently triangulated height. In the single-view path
the position *depends* on it, and inherits the 0.58 m median error above.

Degenerate geometry raises `DegenerateGeometryError` rather than returning a
plausible number — grazing rays, intersections behind the camera, near-parallel
views. Callers should treat that as "I don't know", which is a correct and
useful answer here.

---

## Layout

```
perception/
  geometry/      pixel ↔ world and back
    frames.py        conventions: the world frame, poses, the naming rule
    camera.py        intrinsics, projection, pixel → ray
    surfaces.py      the support-plane problem: surfaces, and one camera's ray against them
    triangulation.py two or more rays → a point, with its conditioning
    estimator.py     the one entry point: observations → a PositionFix
    calibration.py   lens and pose solving, the drift measure, the marker layout
    board.py         the ChArUco board lens calibration uses
    markers.py       reading printed ArUco markers off a frame
    uncertainty.py   how error propagates from pixels to metres
  tracking/      detections → stable identities
    association.py   which detection belongs to which track; clustering; duplicates
    track.py         one object: lifecycle, smoothed position, its own detection rate
    tracker.py       the frame loop, joining views, identity, dismissals
  storage/       store.py — the SQLite event log and the where_is query interface
  detection/     the detector interface and its implementations
    base.py          Detection, the Detector protocol, NMS
    mock.py          ground-truth detector with measured failure modes, and confusers
    huggingface.py   OWLv2 / OWL-ViT and COCO models, with the reference self-check
    tiling.py        native-resolution windows over a large frame
    export.py        ONNX export; openvino_detector.py — the iGPU runtime
  evaluation/    labelled photographs of the real room: labels.py, labeller.py, scoring.py
  runtime/       the live loop's parts: sources.py, pipeline.py, drift.py
  simulation/    the synthetic room and its renderer, shared by tests and experiments
  config.py      an installation: room, surfaces, cameras, markers, items, detector, runtime
  clock.py       injectable time source, so information age is testable
  run.py         python -m perception.run: the server itself
  calibrate.py   python -m perception.calibrate: print, calibrate lenses and poses, check drift
  sightings.py   python -m perception.sightings: unidentified sightings, and dismissing false alarms
tests/           715 tests; test_acceptance_geometry.py is spec §9 verbatim,
                 test_loopholes.py is the review's findings
experiments/     one module per measured figure, all regenerated by run_all:
                 detectability, recall_curve, accuracy, coverage, tracking, confusers,
                 review_loopholes, inference_cost, tiling_benefit, accelerator,
                 open_vocab_benchmark (reads the Colab run), room_photos (the real room),
                 colab/open_vocab_lvis.py (the GPU benchmark itself)
results/         RESULTS.md — the tables for the report; measurements.json — every number
config/          room.example.json, fully populated; intrinsics/<camera>.json per lens
docs/            DETECTOR_SELECTION.md: the model shortlist and the licence analysis
models/          downloaded weights, verified by checksum; data/ — database and room photos
demo.py          the whole pipeline, runnable, no model required
ARCHITECTURE.md  what the parts are and how a sweep flows through them
```

Run just the acceptance criteria:

```bash
pytest tests/test_acceptance_geometry.py -v
```

---

## Tracking

Detections become objects in [`perception/tracking/`](perception/tracking/).
Four decisions there are specific to watching a home rather than to tracking
in general, and each is argued in the module it lives in:

**No velocity model.** Every general-purpose tracker predicts the next position
with a constant-velocity filter, because they were built for pedestrians and
vehicles. Household objects sit still for six hours and then teleport — picked
up, occluded by the person carrying them, and set down in another room. The
model here is "stationary until proven otherwise", and repeated fixes of a
static object are simply averaged.

**Cross-camera association is a geometry question, not an appearance one — with
a measured limit.** Two cameras seeing the same object produce rays that meet
within 1 cm; two seeing different objects usually miss by tens of centimetres.
*Usually*: rays to two different objects from two cameras met within 5 cm at a
plausible point 5.2% of the time. Two views cannot resolve that without an
appearance signal, and at 17 px per object there is almost none, so joining the
views of an object already tracked takes three cameras whenever another object
of the kind is about.

**Absence thresholds follow from each object's own detection rate.** If a sweep
finds the object with probability `r`, believing it gone at 99% confidence takes
`log(0.01)/log(1-r)` consecutive misses — 1.6 sweeps at 0.95, but 21 at 0.2. A
fixed wait tuned on well-detected glasses declared a dull wallet sitting in plain
view gone 60 times an hour. Each track now estimates `r` from its own recent
sweeps (before the run of misses being judged, at the cautious end of a Wilson
interval), with `lost_after_s` as a floor in time. The arithmetic assumes
independent sweeps, which a real detector staring at an unchanged scene does
not give; see the tracker's module docstring.

**One object must be one track**, or an item marked unique in the home cannot
be named at all — two confirmed "phones" are, to the tracker, two phones. Four
mechanisms keep that true against a real detector, each measured in the
[review](#critical-review-loopholes-found-and-fixed) below:

- **Views are joined.** Detections from different cameras whose rays meet are
  one object: tracks are merged, and a leftover detection that agrees joins the
  track. Two views suffice only when no other object of the kind is about;
  otherwise it takes three, because two rays to two different objects meet by
  chance 5.2% of the time.
- **Duplicates are dropped twice** — at the detector, and in the tracker by
  overlap and, for small boxes, by centre distance.
- **Tracks of one label within 10 cm are merged.**
- **A label seen far less often than another in the same place is set aside**,
  and where two labels are seen comparably often neither is bound to an item.

```python
from perception.tracking import ObjectTracker

tracker = ObjectTracker(estimator=room.estimator())
tracker.register_item("glasses_reading", "glasses", reference_embedding)

for track in tracker.update(detector.detect_all(now), now):
    if track.item_id:                       # None when it cannot tell whose
        store.record_fix(track.item_id, track.current_fix(), timestamp=now)
```

`track.item_id` is `None` whenever the appearance evidence does not decisively
pick one registered item, and `identity_margin` / `identity_margin_required`
record why. That is the spec §7 requirement, and it is the behaviour the
measurements above are reporting.

---

## Detection

Real models live behind the same interface the mock implements, which is the
test of spec §11's substitution claim:

```python
from perception.detection.huggingface import ClosedVocabularyDetector
from perception.detection.tiling import TiledDetector

detector = TiledDetector(inner=ClosedVocabularyDetector("hustvl/yolos-tiny").load())
detections = detector.detect(frame_bgr, "cam_sw", timestamp)
```

`ClosedVocabularyDetector` wraps any COCO model; `OpenVocabularyDetector` wraps
OWL-ViT or OWLv2 and takes text prompts, which is the only route to glasses, keys and
wallets since **COCO has no class for any of them**.

Constructed with no arguments, `OpenVocabularyDetector` is OWLv2 B/16 looking
for glasses, keys, wallet, remote and phone, each with the threshold measured
to give one false alarm per twenty images — the same operating point the
mock detector's per-item curves assume. It then checks itself: at load it runs
a reference photograph and **refuses to start** (`ReferenceCheckError`) unless
it finds the glasses in the right place at the right score.

```python
from perception.detection.huggingface import OpenVocabularyDetector

detector = OpenVocabularyDetector(model_name="models/owlv2-base-patch16-ensemble",
                                  local_files_only=True, device="cuda").load()
detector.reference_check      # ReferenceCheck(passed=True, iou=0.99..., ...)
```

Reword a prompt or change the model and that prompt falls back to
`score_threshold`, with `metadata["calibrated"] = False` on its detections: a
threshold measured for "eyeglasses" says nothing about "a pair of eyeglasses".

Two knobs beyond the prompts. `precision="float16"` on a GPU runs OWLv2 3.6×
faster for recall within a percentage point, and the reference check is what
confirms that on the GPU in use. `nms_iou` (0.5 by default) drops a second,
lower-scoring box of one label: OWLv2's post-processing keeps every box above
threshold, and each duplicate the tracker cannot place would otherwise start a
track of its own. Set it to `None` to reproduce the raw output the benchmark
calibrated against — which is what `experiments/room_photos.py` does, so its
false-alarm counts stay comparable with the benchmark's.

One caution from the reference photograph itself: its plainly visible, worn
glasses score 0.27, just under the 0.295 glasses threshold, so at the default
operating point they are not reported. The tracker's multi-frame evidence and
`false_alarms_per_image=0.2` are the two remedies; the photographs of the real
room will say which is needed.

### Which open-vocabulary model

Eight Apache-2.0 open-vocabulary detectors, measured on a Colab T4 against
LVIS's human labels at equal false-alarm cost (one per twenty images), with
every object shrunk to the sizes a corner camera produces
(`experiments/colab/open_vocab_lvis.py`; full tables in
[`results/RESULTS.md`](results/RESULTS.md)):

| Model | Glasses: 50% recall at | Glasses at 4.5 m (17 px) | Keys, all sizes | T4, FP32, per pass |
|---|---|---|---|---|
| **OWLv2 B/16** | **16 px** | **51%** | 6% | 0.40 s |
| MM-Grounding DINO T | 18 px | 43% | 2% | 0.70 s |
| OWLv2 L/14 | 23 px | 29% | 7% | 1.97 s |
| Grounding DINO T | 24 px | 19% | 1% | 0.54 s |
| OWL-ViT B/32 | never | 1% | 0% | 0.06 s |

The full table has eight models. What it settled, and what it found on the way:

- **OWLv2 B/16 is the working choice for glasses.** The bigger OWLv2 L/14 is
  worse on small glasses and five times slower.
- **Keys are out of reach zero-shot.** They need fine-tuning, a closer camera,
  or a non-visual answer.
- **transformers 5.16.1 breaks MM-Grounding DINO and LLMDet** — plausible
  scores, wrong boxes, 0% recall. They were measured under 4.57.1 instead.
- The benchmark itself first spent most of each GPU pass padding 6400 px
  canvases on the CPU; profiling the worker thread found it, and framing each
  image as a 1280×720 camera would record it made timings describe a camera.

These curves, one per item, now drive the mock detector, the detectability
tables and the tracker's absence figures (`DetectorProfile.measured_per_item`).
OWLv2 B/16 also ran in FP16 on the T4: 3.6× faster, and recall within one
percentage point on every item at the well-sampled false-alarm rates.

LVIS photographs are not ceiling-camera views of a living room: these numbers
rank the models, and photographs from the real cameras are what will measure
the room.

### Measuring it in the real room

Photograph the room from each camera position into
`data/room_photos/<camera>/`: the items in their usual places, and plenty of
shots with none of them in view. Then:

```bash
python -m experiments.room_photos label     # draw boxes in an OpenCV window; nothing leaves the machine
python -m experiments.room_photos detect    # OWLv2 B/16, with the benchmark's prompts; cached
python -m experiments.room_photos report    # also part of run_all
python -m experiments.room_photos review    # photos with hits, misses and false alarms drawn on
```

The report gives recall per item with a confidence interval, recall by size,
and false alarms per photograph. It also answers the question the whole
simulation now rests on: **is the benchmark's prediction holding?** Each
labelled object's size is run through its item's measured curve, which says
how many the LVIS results expect to be found; if the room yields fewer than
chance would explain, the report says so, because the tracker's absence
timings for that item are then optimistic.

Two details keep it honest. Every photograph is scaled to the camera's
1280 px width before detection, so sizes mean what they mean everywhere else
in this project. And labels carry the photograph's checksum, so a photo
retaken under the same name is refused rather than scored against boxes drawn
on a different picture.

### Tiling, and what it is actually worth

`TiledDetector` runs the model over overlapping native-resolution windows, so
a large frame is not shrunk before inference. This was built on the premise
that resizing "halves every object" — and that premise was wrong for the model
actually chosen. Measured:

| Camera | Median object | Whole frame | Tiled | Gain | Cost |
|---|---|---|---|---|---|
| 1280 px wide | 57 px | 59% | 66% | 1.11× | 7 passes |
| 1920 px wide | 86 px | 62% | 74% | 1.18× | 9 passes |
| 2560 px wide | 115 px | 62% | **81%** | 1.30× | 19 passes |

At 720p, tiling buys 11% more recall for seven times the compute — because
DETR resizes a 1280×720 frame to 1333×750, a slight *upscale*, leaving no
surplus detail to recover.

The middle column is the more useful finding: **whole-frame recall barely moves
with camera resolution** (59% → 62%), because the model downscales the extra
pixels straight back off. Only tiling reaches them. So tiling and camera
resolution are one decision, not two — a better camera without tiling is close
to wasted, and tiling on a 720p camera is compute spent for almost nothing.

Two details make the implementation correct rather than merely plausible. The
overlap must
exceed the largest object being hunted, because that is exactly the condition
under which an object is guaranteed to fall wholly inside *some* tile. And
boxes flush against an interior tile edge are discarded as truncated — without
that, a half-sized fragment can evict the correct box during merging, which is
a bug this repo had until a test caught it.

Measured on this machine's CPU, no GPU:

| | YOLOS-tiny | DETR-R50 | OWL-ViT B/32 |
|---|---|---|---|
| Tiled, native resolution, 1280×720 | 5.7 s | 11.7 s | 11.8 s |
| Four cameras, full sweep | 23 s | 47 s | 47 s |
| Can find glasses, keys, a wallet | no | no | **yes** |

(±30% run to run; take them as "seconds per frame, tens of seconds per sweep".)

Half a minute to sweep a four-camera room on the CPU. That is affordable only
because of what this system watches: glasses left on a table are still there a
minute later. The same budget would be hopeless for tracking a person.

### On the Iris Xe iGPU

Those figures are all PyTorch on the CPU. Exporting to ONNX and running through
Intel's OpenVINO on the integrated GPU changes them substantially. DETR-R50, 16
real tiles:

| Runtime | Per pass | Speed-up | Four-camera sweep | Objects found | Exact boxes |
|---|---|---|---|---|---|
| PyTorch, CPU | 1.89 s | 1.0× | 53 s | 145/145 | — |
| OpenVINO, CPU | 0.72 s | 2.6× | 20 s | 145/145 | 100% |
| **OpenVINO, Iris Xe, FP32** | **0.43 s** | **4.4×** | **12 s** | **145/145** | **100%** |
| OpenVINO, Iris Xe, FP16 | 0.20 s | 9.4× | 6 s | 145/145 | 97% |

Across three runs the agreement columns were identical and the GPU rows stable
(FP32 4.2–4.4×, FP16 9.4–11.1×); the CPU runtimes swapped order between runs.

```python
from perception.detection.openvino_detector import OpenVINODetector

detector = OpenVINODetector(onnx_path="detr-r50-640.onnx", cache_dir=".ov_cache").load()
```

`OpenVINODetector` defaults to **FP32**, which is identical to the original model.
FP16 is about twice as fast again and found every object, but moved 3% of
boxes — every one on a large object with no crisp edge (keyboards, chairs,
dining tables). The tiles tested held very few small, well-defined items like
glasses, which is exactly where a few pixels of drift would matter, so FP16
stays opt-in on the iGPU until it has been measured on those. On CUDA the
question has been answered for OWLv2 B/16 against LVIS's small glasses (see
above): FP16 lost nothing measurable.

Set `cache_dir`. The GPU compiles the model for roughly 20–50 s on a cold
start and under 2 s from the cache — the difference between a power cut costing a minute
of not watching the room, or nothing.

Three bugs surfaced building this, and all three produced **plausible output
rather than errors**, which is the case for testing detections rather than
trusting that something ran:

- **YOLOS embeddings were image patches, not objects.** Its hidden state is
  1701 rows for 100 queries — the queries come *last* — and the lookup indexed
  from the front. The existing tests checked an embedding was present and
  normalised, which a patch token satisfies perfectly.
- **Exporting left the model in training mode.** The ONNX wrapper was built in
  training mode, and restoring it afterwards recursed `.train()` into the
  detector: dropout went live and the logits moved by 8.6. The export itself
  was correct and passed the ONNX checker.
- **Judging agreement by IoU 0.9 alone condemned FP16** at "97%" when it had in
  fact lost nothing — every "missed" detection was still there with its box
  nudged. Found-or-lost and box precision are now reported separately.

---

## Critical review: loopholes found and fixed

A review of the whole system, looking for situations a real home produces that
the tests never staged. Each loophole below gave a wrong or misleading answer; each
is now pinned by a test in [`tests/test_loopholes.py`](tests/test_loopholes.py) that
fails with its fix switched off, and measured with the fix off and on by
[`experiments/review_loopholes.py`](experiments/review_loopholes.py):

| situation | measure | without the fix | with it |
|---|---|---|---|
| wallet sitting still for 40 min | declared gone, per hour | 60 | 0 |
| wallet then taken | reported gone after | 14 s | 66 s |
| glasses then taken | reported gone after | 14 s | 14 s |
| phone on the counter, 1 box in 5 called a remote, remote in a drawer | "I can see the remote" | 98% of the time | 0% |
| phone on a seat the surface model lacks | confirmed phone tracks | 3 | 1 |
| | answer over 0.5 m out | 100% | 0% |
| | median error | 0.91 m | 3 mm |
| 3 in 10 boxes duplicated | sweeps with a second track of one object | 82% | 0% |

What changed, and what each fix costs:

- **Absence is judged per object** (above). Cost: a poorly detected object that
  really is taken is reported later — 66 s for the wallet rather than 14. (These
  figures assume independent misses; with OWLv2's measured correlation the live
  tracker waits longer still — see limit 2 below.)
- **Views of one object are joined.** A track placed by one camera on an assumed
  surface projects elsewhere in the other cameras, whose views of the same object
  then founded tracks of their own. Views whose rays meet are merged; a triangulated
  fix replaces a surface-assumed position at once; and one camera whose ray passes
  within 5 cm of an already triangulated position confirms it instead of dragging
  it back to the floor. Cost: an object moved exactly along one camera's line of
  sight can keep confirming its old place from that camera for a while.
- **One object, one track.** Duplicate boxes are dropped at the detector (NMS)
  and again in the tracker — by overlap, and for small boxes by centre distance,
  since a 12 px box shifted 4 px overlaps its twin by less than half — and two
  tracks of one label within 10 cm are merged. Cost: two identical objects
  touching are reported as one.
- **A label seen far less often than another in the same place is set aside**,
  counted in detections rather than frames, and where two labels are seen
  comparably often neither is bound to an item by `unique_in_home`. Cost: a
  poorly detected object lying on a well-detected one is not reported.
- **Impossible triangulations are refused** — rays meeting under the floor or
  outside every modelled surface are two objects or a stale calibration, not a
  position.
- **Answers say when a position is a guess:** "probably on the floor" for a
  position resting on one camera's assumed surface, and the log records the
  moment a measured position replaces it.
- **Operational holes:** track ids are unique per run (a restart used to merge
  yesterday's `track_0003` with today's); an item's label cannot change under its
  recorded positions; frames older than 1.5 s are not combined with fresh ones;
  the server publishes its "visible" window to the database, widened to three
  sweep periods on a slow machine, so the interaction layer answers by the same
  rule; network streams give up after 10 s instead of OpenCV's 30; and camera
  passwords are redacted from errors.

**Not fixed — the honest limits of this design:**

1. **Two views of two objects can look like one.** 5.2% of random two-camera
   pairings of different objects triangulate plausibly. New objects are still
   founded on two views, so with two objects of a kind in view a phantom is
   possible. The remedy is an appearance signal, which OWLv2 does not give.
2. **A real detector's misses are not independent — now measured, and paid for
   in time.** OWLv2 B/16 shown the same LVIS photograph six times with
   camera-like noise, compression, flicker and shake
   (`experiments/colab/miss_persistence.py`): two looks at one item agree with a
   latent correlation of 0.96, a correlation time of 49–71 s per item; 44% of
   12–16 px glasses were missed in all six looks where independence predicts 3%.
   Assuming independence, the simulation (`experiments/correlated_misses.py`)
   calls a still phone gone 14–15 times an hour at that correlation, the remote
   4–8 and the wallet 17–20. So the live tracker now counts absence in the
   detector's own correlation time (60 s for OWLv2): each miss the confidence
   arithmetic asks for must also be 60 s of looking. False "gone" falls to 0 for
   phone, remote and glasses and at most 0.7/h for the wallet, across true
   correlations from 0 to 300 s. **The cost, and most of it won back:** on its
   own, that rule reports a real removal after about 2 min for glasses and
   remote, 2–10 min for the phone and up to half an hour for the wallet. So the
   pipeline also checks the pixels (`perception/runtime/change.py`): the patch
   where an object was last seen is compared, brightness and contrast allowed
   for, with how it looked then, at a threshold each camera learns from its own
   sightings. A run of misses that all came with a changed patch is believed on
   the old schedule. In rendered frames (`experiments/view_change.py`) removals
   were reported after 14 s for glasses and remote, 6–14 s for the phone and
   12–118 s for the wallet, with no rise in false "gone" and no spot called
   changed while its item was there, even with the light dropping to 75%.
   Still unmeasured: how the correlation decays over hours, and how the pixel
   check copes with a real camera's compression, shadows and things set down on
   top of an object — only recorded video of the real room will say.
3. **Anonymous person boxes are optional.** If the
   detector reports anonymous `person` boxes, a camera whose view of an object
   is covered by one does not count as having looked, and people never become
   tracks. Measured in the simulation (`experiments/people.py`): with four
   corner cameras one person rarely hides an item from all of them, so a person
   moving about the room caused no false "gone" either way. Someone seated with
   the glasses right in front of them did: 8 false reports in three 10-minute
   runs before, 1 after (2 cameras: 5 → 0), and the real removal is reported
   8–20 s after they get up. The person is a cylinder, the person-detection
   rate is assumed. The optional YOLOS path has separate [public measurements](results/PILOTS.md).
4. **Everything above is simulated.** Detector behaviour comes from LVIS and from
   staged failure modes; nothing has run end to end against a real camera, a real
   room, or infrared at night.
5. **Keys remain undetectable** at these distances with any zero-shot model.
6. **The database is a location history of a vulnerable person**, and camera
   passwords sit in `room.json` in plain text. Keep both on an encrypted disk
   readable only by the service account.

---

## Next

1. **Photograph the real items from the real camera positions** and measure
   OWLv2 B/16 on them with `experiments/room_photos.py` ("Measuring it in the
   real room", above). The LVIS benchmark ranks the models; only the room's own
   pictures measure the room.
2. **Measure OWLv2 B/16 in FP16 on the RTX 4060/4070, on those photographs.**
   It is already the example configuration's setting, and the reference check
   refuses to start if half precision misplaces boxes on that GPU; what is left
   is its speed there, and recall on the room's own pictures against FP32.
3. **Decide what to do about keys.** No zero-shot model finds them: fine-tune on
   this household's keys, cover the place they are put down with a closer
   camera, or answer the question without vision.
4. **Record video in the real room and replay it through the tracker** — the
   only way to measure correlated misses and occlusion by people, which every
   absence figure here assumes away.
5. **Validate the optional anonymous person detector** on room footage before enabling it. The public pilot missed 32 of 68 people.
6. **Derive the surface model from an RGB-D map** rather than a tape measure.
   Surface height feeds the largest error term in the system (0.58 m median when
   wrong), and it is still the one number a human types in by hand.

See [`docs/DETECTOR_SELECTION.md`](docs/DETECTOR_SELECTION.md) for the licence
analysis and the full shortlist.

