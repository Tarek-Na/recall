# Item Tracking & Coordinate Mapping — Build Spec

A component spec for a final-year engineering project. This document states
**requirements and constraints**, not an implementation. Design the modules,
interfaces, data model and algorithms yourself.

---

## 1. Project context

An assistive robot for a person with Alzheimer's living at home. Fixed cameras in the
room continuously track where everyday objects are. When the person asks "where are my
glasses", the system resolves the request, looks up the object's last known position,
and the robot drives to a spot near it and leads the person there.

Three processes, on two machines:

| Process | Runs on | Job |
|---|---|---|
| **Perception server** | Desktop with GPU | Cameras in, item positions out. **← this spec** |
| Interaction layer | Desktop | Speech, intent resolution, LLM |
| Robot controller | Raspberry Pi 5 on the robot | ROS 2, Nav2, drives to a pose |

**This spec covers the perception server only.**

### The one idea that shapes everything

The objects a person with dementia loses — glasses, keys, remote, phone — are exactly
the objects that move constantly. A static coordinate list is stale within minutes.

So this is a **tracking** problem, not a mapping problem. Every stored position must
carry a timestamp and a confidence. The correct answer is "your glasses were on the
kitchen counter about ten minutes ago", never a bare coordinate. **"I don't know where
it is" must be a first-class, easy answer** — a confident wrong location sends a
confused person searching, failing, and getting distressed, which is worse than no
answer at all.

---

## 2. Environment and constraints

- Python 3.10+
- Phase 1 must run with `numpy`, `opencv-python` and `scipy` alone. No GPU, no torch.
- Deep-learning dependencies arrive only in the final phase.
- Tests with `pytest`.

**Licence constraint — this is coursework that may be published.** Ultralytics YOLO is
AGPL-3.0 and YOLO-World is GPL-3.0; linking against either would force the entire
project to be released under the same terms. Prefer Apache-2.0 or BSD alternatives
(RF-DETR is the obvious candidate) and state the licence of anything you introduce.

---

## 3. Build order

Each stage must have passing tests before the next begins.

1. **Geometry** — converting a pixel in a fixed camera to a position in the room
2. **Storage** — a timestamped, confidence-carrying record of where things are
3. **Tracking** — turning per-frame detections into stable object identities
4. **Detection interface + a mock** — so everything above is testable without a model
5. **Real detector** — only once 1–4 pass

Stages 1–4 require no camera, no GPU and no trained model. They are fully testable on
synthetic data. **Do not start with the detector.** The geometry is where projects like
this fail, and it is the part that can be built and validated today.

---

## 4. Conventions — these are fixed, not design choices

Other components depend on these. Getting them wrong silently corrupts everything.

**World frame (the map frame)** — right-handed, metres, `Z` up, `Z = 0` at the floor.
`X` and `Y` lie in the floor plane. The origin is arbitrary but fixed, anchored to a
permanent physical marker (see §8).

**Camera geometry** — use the OpenCV convention throughout: camera `x` right, `y`
**down**, `z` forward along the optical axis. Be explicit in the code about which
direction every stored transform goes; this is the most common source of silent errors
in this kind of system.

**Time** — UTC epoch seconds as a float. Never local time, never naive datetimes.

**Units** — metres and seconds everywhere. No centimetres, no milliseconds, ever.

---

## 5. Geometry requirements

The system must be able to:

- Recover a fixed camera's pose in the world frame from observations of markers at
  known world positions, and reject a calibration that doesn't meet a reprojection
  error budget rather than returning a bad pose silently.
- Convert a pixel to a position in the world frame.
- Combine observations of the same object from two or more cameras into a single
  position estimate, with a quality figure indicating how well the views agree.
- Refuse to produce an answer when the geometry is degenerate — a ray nearly parallel
  to the surface it's being intersected with, an intersection behind the camera, or
  near-parallel rays that make a multi-camera estimate numerically meaningless. These
  must raise, not return a plausible-looking number.
- Report the positional uncertainty in metres that results from a given pixel-level
  measurement error. **This produces the accuracy figures for the project report.**

### The support-plane problem — the most important thing in this document

One camera cannot recover depth. To get a 3D position from a single view you must
assume the object rests on a known horizontal surface and intersect the viewing ray
with that surface.

**If the assumed height is wrong, the horizontal error is large and systematic.** An
object on a 0.75 m table, assumed to be on the floor, lands roughly `0.75 / tan(θ)`
metres from its true position, where `θ` is the ray's elevation angle. For an obliquely
mounted corner camera that is easily over a metre — the difference between the right
table and the wrong room.

The design must address this in two ways:

1. **Prefer multi-camera estimation.** When two or more cameras see the same object, no
   height assumption is needed. This is the entire argument for overlapping coverage,
   and the design should make the multi-camera path the default rather than a fallback.
2. **Model the room's horizontal surfaces.** Configuration should describe the real
   surfaces in the room — floor, tables, counters — with their heights and extents, so
   a single-camera observation can be resolved against the most plausible one. When
   more than one surface plausibly explains an observation, that ambiguity must be
   visible in the output confidence, not hidden.

---

## 6. Storage requirements

Persist item positions so other components can query them. Use SQLite; design the
schema yourself.

**What must be recorded:** which item, where, when, how confident, which cameras
contributed, and which surface the estimate relied on (if any).

**Writes must be event-driven, not per-frame.** Continuous polling produces a useless
volume of near-identical rows. Record when something meaningfully changes:

- An object **moved** beyond a threshold that ignores estimation jitter
- An object **appeared** after being absent
- An object **disappeared** — a tracked object is no longer visible anywhere

**Disappearance is the most valuable event in the system.** "Last seen on the counter at
14:32, not visible since" is precisely what the person needs to hear, and it is only
possible if absence is recorded as an event rather than inferred from silence.

**The query interface must make honesty easy.** A caller asking where an item is must
receive the age of the information and a status distinguishing *currently visible*,
*seen earlier*, and *unknown* — without needing special-case handling for the unknown
case. Never fabricate a position. Never return a last-known value stripped of its age;
that is what turns a stale record into a confident lie.

---

## 7. Tracking requirements

Turn noisy per-frame, per-camera detections into stable object identities over time.

The system must:

- Maintain object identity across frames, including through brief occlusions, rather
  than treating every frame independently.
- Avoid promoting a single spurious detection into a tracked object, and avoid
  declaring an object gone the first time a frame misses it.
- Fuse observations of the same physical object seen simultaneously by several cameras
  into one track, not several.
- Smooth position estimates rather than exposing raw per-frame jitter downstream.

**Instance identity is a hard requirement, not a nice-to-have.** The person wants *their*
glasses, not any glasses. A detector's class label cannot distinguish two similar
objects, so matching a track to a specific registered item needs an appearance-based
signal. When that signal is weak, the track must remain unidentified rather than being
bound to the wrong item — a wrong binding is worse than no binding, because it produces
a confident answer about the wrong object.

---

## 8. Calibration procedure

The software half of this is §5. The physical procedure it has to support:

1. Printed fiducial markers of a precisely measured size — a size error scales every
   distance in the system. Matte paper; glare from ceiling lights defeats detection.
2. **Camera intrinsics are calibrated first.** Pose estimation assumes an undistorted
   image, so skipping this silently corrupts everything downstream.
3. Markers placed flat at measured world positions, with several in each camera's view.
   One marker yields a solution, but a noise-sensitive one.
4. Per-camera poses solved and persisted to configuration.
5. **One permanent marker designated as the canonical origin**, so the item database
   survives a rebuild of the room map. Without this, re-mapping invalidates every stored
   coordinate.
6. Markers removed after calibration — fiducials on the floor of a patient's home are a
   trip hazard and visual clutter.

The design should let calibration be re-run in minutes when a camera is bumped.

---

## 9. Acceptance criteria

Tests are as much the deliverable as the code. Build a synthetic room — roughly
5 m × 4 m, 2.8 m ceiling, several cameras in corners looking obliquely down — project
known 3D points into it, and verify they can be recovered.

**Must hold:**
- A noise-free round trip (world → pixel → world) recovers the point to sub-millimetre
  accuracy.
- Pose recovery from synthetic marker observations matches the known pose closely in
  both position and angle.
- Degenerate geometry raises rather than returning a plausible wrong answer.
- Reported uncertainty grows with assumed measurement noise.
- A multi-camera estimate beats a single-camera one on the same noisy input.
- Sub-threshold movement produces no stored record; supra-threshold movement does.
- Querying an item that was never observed returns *unknown* cleanly.
- Information age is computed against an injectable clock, so it is testable.
- Objects crossing paths retain their identities; an object occluded briefly and
  reappearing is re-associated rather than issued a new identity; an object that leaves
  is declared gone exactly once.
- An end-to-end synthetic run — mock detections through tracking into storage and back
  out of a query — returns the right position, age and status.

**Must be measured and reported, with no pass/fail threshold** — these are the results
section of the report, not assertions:
- Positional error distribution under realistic pixel noise (median and 95th percentile)
- The error produced when an object's supporting surface is misidentified. Expect this
  to be large. **This number is the justification for overlapping camera coverage** and
  is one of the more defensible findings the project can produce.
- Detection recall as a function of apparent object size. Small-object performance is
  the known weak point of current detectors, and folded glasses seen from a 3 m ceiling
  occupy only 15–20 pixels. Measure this early — it may dictate camera placement.

---

## 10. Explicitly out of scope

- ROS 2, `rclpy`, launch files, URDF, TF
- Nav2, path planning, computing where the robot should stand
- Anything running on the robot or the Raspberry Pi
- Speech recognition, text-to-speech, wake word
- LLM intent resolution
- Face recognition. Anonymous person detection is sufficient for this system, and face
  identification in the home of someone who may be unable to give informed consent
  triggers an ethics-approval process this project is deliberately avoiding.
- Web UI or dashboard

Keep the boundary between this component and the rest of the system narrow and explicit,
so the robot and interaction layers can be developed against it independently.

---

## 11. Definition of done

- [ ] All acceptance criteria in §9 pass
- [ ] Measured figures from §9 are recorded somewhere durable for the report
- [ ] A real detector can be substituted without changes to tracking or storage
- [ ] Configuration files are documented with worked examples
- [ ] A README covering setup, the calibration procedure, and how the rest of the
      system is expected to consume this component
