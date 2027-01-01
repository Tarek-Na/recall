# Architecture

How the perception server is put together: what the parts are, how one sweep
flows through them, which contracts hold at each seam, and what happens when
something breaks. [`README.md`](README.md) is the operator's guide — setup,
calibration, configuration, running it. This document is for someone changing
the code.

The shape of the whole thing follows from one sentence in
[`PERCEPTION_SPEC.md`](PERCEPTION_SPEC.md) §1: *a confident wrong location sends
a confused person searching, failing, and getting distressed, which is worse
than no answer at all.* Every layer below is arranged so that uncertainty
travels with the answer and refusal is always available.

---

## 1. Where this component sits

Three processes, two machines. This repository is the first one only.

```
        ┌──────────────────────────── the home ────────────────────────────┐
        │                                                                  │
   4 fixed cameras                                                    the person
        │ RTSP (wired or Wi-Fi, local network only)                        │ speech
        ▼                                                                  ▼
┌───────────────────────┐   data/items.sqlite    ┌───────────────────────────────┐
│  PERCEPTION SERVER    │ ─────────────────────► │  INTERACTION LAYER            │
│  (this repository)    │   WAL; one writer,     │  speech, intent, LLM          │
│  desktop with a GPU   │   many readers         │  reads read-only; may dismiss │
└───────────────────────┘ ◄───────────────────── └───────────────────────────────┘
                            dismissals                        │ world-frame pose
                            ("that is not a phone")            ▼
                                                    ┌────────────────────────┐
                                                    │  ROBOT CONTROLLER      │
                                                    │  Raspberry Pi, ROS 2   │
                                                    │  plans its own approach│
                                                    └────────────────────────┘
```

- **The only outward interface is the database file.** No sockets, no HTTP, no
  message bus. A reader opens it with `ItemStore(path, read_only=True)` and gets
  the same answers the server would give, by the same rules (§5).
- **The only shared convention with the robot is the world frame** — metres,
  `Z` up, origin at the permanent marker. A coordinate from here is directly
  usable by a robot whose map shares that origin.
- **Out of scope, deliberately** (spec §10): ROS, navigation, speech, LLM
  intent, face recognition, a web UI. Nothing in this repository imports any of
  them.

---

## 2. Layers, and the dependency rule

```
                        ┌───────────────────────────────────────────┐
  entry points          │ run.py      calibrate.py   sightings.py   │
                        └───────────────┬───────────────────────────┘
                                        │
                        ┌───────────────▼───────────────────────────┐
  runtime/              │ sources → pipeline → drift                │
                        └───────┬───────────┬───────────┬───────────┘
                                │           │           │
              ┌─────────────────▼──┐  ┌─────▼──────┐  ┌─▼────────────────┐
  the layers  │ detection/         │  │ tracking/  │  │ storage/         │
              │ frame → Detections │  │ → Tracks   │  │ → events, answers│
              └─────────────────┬──┘  └─────┬──────┘  └─┬────────────────┘
                                │           │           │
                        ┌───────▼───────────▼───────────▼───────────┐
  geometry/             │ pixels ↔ world: cameras, surfaces,        │
                        │ triangulation, calibration, uncertainty   │
                        └───────────────────────────────────────────┘

  cross-cutting         config.py (what an installation is) · clock.py (time)
  test doubles          simulation/ (a synthetic room) · detection/mock.py
```

**The rule: dependencies point down, never up.** Geometry knows nothing of
tracking; tracking knows nothing of storage or of where frames come from;
storage knows nothing of cameras. Two consequences worth keeping:

- Every layer is testable without the one above it, and all of them without
  hardware — which is why 715 tests run with no camera, no model and no GPU.
- A real detector can replace the mock without touching tracking or storage
  (spec §11). The seam is one protocol, §4.1.

**What each layer owes the others**

| Layer | Owns | Must never |
|---|---|---|
| `geometry/` | the world frame, projection, triangulation, surface intersection, calibration, drift | return a plausible number for degenerate geometry — it raises |
| `detection/` | frame → boxes, with scores and (rarely) appearance | know about the world frame, tracking, or identity |
| `tracking/` | which detections are one object over time, and which object is whose item | invent a position, or bind an identity on weak evidence |
| `storage/` | the append-only record, and answers with age and confidence | return a position without its age, or a bare coordinate |
| `runtime/` | frames, timing, drift, and writing what changed | decide geometry or identity itself |
| `config.py` | what an installation *is*, validated | accept a malformed room quietly |

---

## 3. One sweep, end to end

`Runtime.sweep()` in [`perception/run.py`](perception/run.py), every
`sweep_interval_s` (2 s by default). Each numbered step names what it refuses.

```
 1. frames        Runtime.frames(now)
                  newest frame per camera; None if older than max_frame_age_s
                      ↓
 2. drift         every drift_check_interval_s: markers vs calibration
                  all markers moved → distrust camera; some → warn only
                      ↓
 3. skip          PerceptionPipeline.step: leave a camera out if it is
                  distrusted, frameless, the wrong resolution, or its
                  detection threw — recording the reason
                      ↓
 4. detect        Detector.detect(frame, camera, timestamp) per used camera
                  duplicate boxes of one label suppressed here
                      ↓
 5. dismissals    reload from the database if it changed (a person may have
                  written one from another process since the last sweep)
                      ↓
 6. track         ObjectTracker.update(detections, timestamp, looked=used)
                  6a match detections to tracks (per camera, assignment)
                  6b join views of one object; drop duplicate leftovers
                  6c confirm / update / miss / unwatched, per track
                  6d cluster unclaimed detections into new tracks
                  6e lifecycle: confirm, lose, forget
                  6f merge coincident tracks; label conflicts; dismissals;
                     identity (appearance, then unique_in_home)
                      ↓
 7. record        per registered item: a fix, a disappearance, or nothing at
                  all if no camera that looked could see it;
                  per unidentified confirmed track: a sighting
                      ↓
 8. report        SweepReport: cameras used and skipped, detections per
                  camera, events written, unidentified and unwatched counts
```

Three properties of this loop are load-bearing:

- **Frames are taken, not fetched.** Reader threads keep the newest frame per
  camera (§6); the sweep never blocks on a camera. A stalled one is simply not
  in this sweep.
- **The tracker is told which cameras looked.** Step 3's skip list is passed to
  step 6. A frame nobody examined is not evidence of absence — without this, an
  outage declares everything in that camera's view gone.
- **Step 7 writes only changes.** A pair of glasses on a table writes one row,
  then nothing; `last_confirmed` carries "still there" instead.

---

## 4. The seams

Five types are the whole interface between layers. Each carries the honesty its
layer is responsible for.

### 4.1 `Detector` — frame in, boxes out

```python
class Detector(Protocol):
    def detect(self, frame, camera_name: str, timestamp: float) -> list[Detection]: ...
```

`Detection` is pixels only: box, score, label, timestamp, optional appearance
embedding. It never knows where the camera is. Implementations:
`MockDetector` (ground truth plus measured failure modes),
`OpenVocabularyDetector` (OWLv2/OWL-ViT with text prompts),
`ClosedVocabularyDetector` (COCO models), `TiledDetector` (wraps any of them),
`OpenVINODetector` (the iGPU).

Two properties the tracker relies on: `centroid_px` for triangulation,
`support_px` (bottom-centre) for surface intersection. Using the wrong one is a
silent, systematic offset, which is why they are separate named properties.

### 4.2 `PositionFix` — the geometry layer's answer

Carries the position *and how it was obtained*: `method`
(`multi_view`/`single_view`), `camera_names`, `confidence`, `surface_name`, and
the field every caller should check — **`surface_assumed`**. True means the
position depends on a surface being the right one, and inherits the 0.58 m
median error that costs. `PositionEstimator.estimate()` is the only way to get
one, and it raises `GeometryError` when nothing usable can be produced.

### 4.3 `Track` — one object over time

Position (smoothed, inverse-variance weighted by fix precision), lifecycle
(`TENTATIVE → CONFIRMED → LOST`), and its own evidence: `observation_count`,
`absent_s`, `last_watched`, its measured detection rate, and why its identity
is what it is (`identity_basis`: `appearance`, `unique_in_home`, or `None`).
`item_id` is `None` whenever the evidence does not decide — the spec §7
requirement, and the reason this type records margins rather than just answers.
Before `unique_in_home` binding, the tracker sets aside tracks too small for every measured item of their label.

### 4.4 `ItemStatus` / `Sighting` — what a question gets back

`ItemStore.where_is(item_id)` always returns an `ItemStatus`: never `None`,
never raising for an unknown item, never a position without an age. Status is
`visible`, `seen_earlier` or `unknown`; `describe()` renders the sentence the
spec asks for, hedged ("probably on the floor") when the position rests on an
assumed surface. `unidentified_sightings` carries objects of the right kind that
could not be tied to the item.

### 4.5 `RoomConfig` — what an installation is

Room, surfaces, calibrated cameras, marker layout, items, and optionally
`detector` and `runtime`. It refuses what cannot work (an item the detector has
no prompt for, a marker with no placement, half precision on a CPU) and
*warns* about what merely needs saying (a barely findable item, a camera with no
permanent marker in view). `warnings()` is printed at start-up; the server
starts anyway.

`Clock` is the sixth seam and the smallest: every layer takes one, so
information age is testable without sleeping.

---

## 5. The record

One SQLite file, six tables, in
[`perception/storage/store.py`](perception/storage/store.py).

```
items ──┬── events        appeared / moved / disappeared   (append-only)
        └── last_confirmed  "still there, as of…"          (overwritten)

sightings   appeared / moved / disappeared / identified, per unidentified track
dismissals  "no object of this kind within radius_m of this point"
settings    the server's visible_timeout_s, for readers in other processes
```

- **Append-only events.** A row is an observation, not a state. Current state is
  derived from the log, which is why "gone" can be an event and history is never
  rewritten. The one nuance: a *measured* position replacing one that rested on
  an assumed surface is written even when it barely moved, because what is known
  has changed.
- **`last_confirmed` exists because the log is event-driven.** Without it a
  stationary object would read as unseen seconds after its one `appeared` row.
- **Writing is the server's alone.** Readers open read-only; the file is in WAL
  mode so neither side waits (measured: 2 ms against 1.7 s for a twenty-item
  lookup under a busy writer). The one thing a reader may write is a dismissal,
  through a writable store, because only a person can say what is not an item.
- **Track ids carry the run's start time**, since sightings outlive the process.

---

## 6. Time and concurrency

```
  main thread          ┌────── sweep ──────┐        ┌────── sweep ──────┐
                       │ read → detect →   │  sleep │ …                 │
                       │ track → write     │        │                   │
                       └───────────────────┘        └───────────────────┘

  one thread per       cam_sw ─ read ─ read ─ read ─ read ─ read ─ read ─►
  live camera          cam_ne ─ read ─ read ─ … keeping only the newest frame,
  (sources.LiveSource) cam_se ─ …       reconnecting with backoff when it drops
```

- **One writer, one loop.** Everything except frame capture happens on the main
  thread, in order. There is no lock to get wrong, and a sweep is a transaction
  in the ordinary sense: it either records what it saw or logs why it could not.
- **Frames carry their capture time**, and a sweep uses only frames younger than
  `max_frame_age_s` (1.5 s). Rays from different moments must not be crossed as
  if they were simultaneous.
- **Timing is not real-time.** Household objects sit still for hours; one sweep
  every two seconds is generous. A sweep that takes longer than its interval
  simply runs less often, and the "visible" window follows the actual pace.
- **Time is injected** (`Clock`), so every age, timeout and absence figure is
  tested with a manual clock rather than by sleeping.

---

## 7. Failure behaviour

The table a reviewer should read first: each row is something that will happen
in a home, and what the system does about it. None of these produces a wrong
position.

| What happens | What the system does |
|---|---|
| A camera stalls or drops off Wi-Fi | its frames go stale → left out of the sweep, logged once; objects only it could see are kept as *last seen*, never reported gone |
| A camera is knocked | permanent markers move → camera distrusted until it checks out; if only *some* markers moved, a marker was probably moved instead: warn, keep the camera |
| A camera switches to its sub-stream | resolution mismatch → camera skipped with that reason, because every pixel coordinate would be wrong |
| The detector throws on one frame | that camera is skipped for that sweep; the others are unaffected |
| The GPU runs out of memory | every camera skips; nothing is reported gone; answers age into *seen earlier* |
| Any other error in a sweep | logged with a traceback, loop continues; after `runtime.max_consecutive_failures` (default 10) failures in a row the server exits with code 3 so a service manager restarts it |
| The model's weights are missing or the library moved its boxes | the reference-photograph check fails at start-up and the server **refuses to start** |
| The configuration is malformed | refused at load with the reason; exit code 2 |
| No camera is calibrated yet | refused, pointing at `python -m perception.calibrate` |
| The server crashes | the log stays truthful; on restart, sightings left open are closed at the time they were last *seen*, not at the restart |
| Two objects of one kind, seen by two cameras only | a phantom is possible (5.2% per pairing); this is the known limit of two-view association without appearance |
| A person stands in front of a table | if the detector reports `person` boxes, a camera whose view of a track falls inside one (held 6 s) did not look, so the track ages into *last seen* instead of being reported gone; a real removal is reported once they move away. Default OWLv2 lacks person boxes. The optional YOLOS pass supplies them |

---

## 8. Sizing and budget

| | Measured |
|---|---|
| Sweep, 4 cameras, OWLv2 B/16, dev laptop CPU | ~45 s — enough to try a configuration, not to run a home |
| One OWLv2 pass, T4, FP32 / FP16 | 0.40 s / 0.11 s → a 4-camera sweep well inside 2 s on the deployment GPU |
| Weights on disk | 620 MB (OWLv2 B/16), verified by checksum, loaded with `local_files_only` |
| Database growth | events only on change; a household's day is thousands of rows, not millions |
| Camera resolution | anything ≥ 1280 px wide; the model downscales to 960 px, so extra pixels only help with tiling |

The deployment target is an RTX 4060/4070 desktop. The development laptop
(Iris Xe) is a correctness environment, not a performance one — every timing in
`results/` says which machine produced it.

---

## 9. Testing architecture

Four kinds of test, deliberately separate:

| Kind | Where | What it establishes |
|---|---|---|
| Acceptance | `tests/test_acceptance_geometry.py` | spec §9, verbatim, in the spec's order |
| Unit and layer | `tests/test_*.py` | each layer against its own contract, no hardware |
| Loophole | `tests/test_loopholes.py` | every wrong answer found in review; each fails with its fix switched off |
| Measurement | `experiments/` → `results/` | figures with no pass/fail, regenerated by `run_all` |

Two test doubles carry the whole suite: `simulation/` (a 5×4 m room with four
corner cameras, rendered when a test needs real pixels) and `MockDetector`
(ground truth plus *measured* failure modes — recall by object size, appearance
noise, false alarms, repeated confusers). The mock's numbers come from the LVIS
benchmark, so a tracking test is run against the detector the robot will
actually have, not an ideal one.

---

## 10. Extending it

| To add | Touch | Leave alone |
|---|---|---|
| A different detector | one class satisfying `Detector`; register it in `DetectorConfig.build` | tracking, storage, geometry |
| An appearance signal (embeddings) | the optional SIFT crop adapter supplies visual evidence for detailed items | everything else — this is the missing piece for two-view ambiguity |
| Person detection, to discount blocked views | `EvidenceDetector` can add anonymous YOLOS boxes for `ObjectTracker._watched` | the record |
| Surfaces from an RGB-D map | a `SurfaceModel` builder; the format is already the seam | geometry's users |
| A fifth camera | configuration and a calibration run | no code |
| A new item | configuration — but check the detector has a prompt for it; the loader enforces that |
| Another consumer (a phone app, a dashboard) | open the database read-only | never write to it |

**Where not to go.** No velocity model (household objects teleport); no cloud
anything (frames never leave the machine); no face recognition (spec §10, and an
ethics boundary); no real-time ambitions (they would buy nothing here).

---

## 11. Known architectural limits

Stated in full, with measurements, in the README's
[critical review](README.md#critical-review-loopholes-found-and-fixed). In
short: two views cannot always tell one object from two without appearance;
absence is counted in the detector's measured miss correlation time (60 s for
OWLv2), a lower bound whose decay over hours is unmeasured, and a real removal
is only reported quickly when the pixels where the object lay have visibly
changed (`runtime/change.py`), which is tested on rendered frames, not a real
camera's; people are modelled as cylinders, and the optional YOLOS path misses many people; keys are not detectable at these distances; and
nothing here has yet run against a real camera, a real room, or infrared at
night. The database is a location history of a vulnerable person and the camera
passwords sit in the configuration file — both belong on an encrypted disk
readable only by the service account.
