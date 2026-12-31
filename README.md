# Recall

Recall helps someone find a misplaced object in one room. Cameras estimate where an object was last seen. The assistant describes the evidence and can give the simulated rover a search area. It can also decline to send the rover.

## Try it

Open [Recall.html](Recall.html) directly in a browser. Select a request, then press **Play trip** or scrub the timeline. The page contains seven recorded simulations. It needs no server, network or camera.

Choose **Moved remote** to see the rover stop when the remote moves from the coffee table to the kitchen counter two seconds into the trip. The amber circle shows the original search area.

### Fresh checkout

Use Python 3.13 or newer (development uses 3.14).
Run these commands from the repository root in PowerShell.
The simulator, SQLite storage and quick checks run locally with synthetic inputs.
The perception package requires OpenCV 4 for iterative lens undistortion.

```powershell
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".\Project-Alzheimer[test]" -e ".\Project-Alzheimer-assistant[test]" -e ".\Project-Alzheimer-rover[test]" Pillow
& $py verify_recall.py --quick
& $py recall_demo.py --interactive
```

On Linux or macOS, use Python 3.13 or newer (development uses 3.14).
From the repository root, run the following commands.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e "./Project-Alzheimer[test]" -e "./Project-Alzheimer-assistant[test]" -e "./Project-Alzheimer-rover[test]" Pillow
.venv/bin/python verify_recall.py --quick
.venv/bin/python recall_demo.py --interactive
```

Run `python verify_recall.py` in the activated
environment for the full suite. The three projects share this environment,
but their tests run in separate processes to isolate the `experiments` modules.
The full suite skips model tests unless you install the perception package's
`models` extra. To include them, use `Project-Alzheimer[test,models]` in the
install command above, as CI does.

### Local demos

For the optional model and speech commands, follow the setup below.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py recall_demo.py
& $py recall_demo.py --interactive
& $py recall_demo.py --interactive --semantic
& $py speech_demo.py
```

Try “Where are my glasses?”, “Find the remote”, “Where is my phone?” and “Where are my keys?”. Type `/observe` to take ten fresh simulated sweeps, `/wait` to advance ten minutes without cameras or a blank line to exit. The simulation clock also advances when the rover drives. The demo uses a disposable database, with separate writer and read-only connections. Nothing opens a real camera or robot.

The glasses have a synthetic appearance vector. The remote is declared unique. The phone has no owner evidence. The keys are absent. A simulated person blocking the route is tested in [test_recall_demo.py](test_recall_demo.py). The replay uses the simulator output, including actual trajectory samples, projected into a plan view. Regenerate it with `& $py export_replay.py` after changing the example room or simulator.

## Checking the destination during a trip

The simulator checks the target before departure, once per simulated second during motion and again at arrival. When evidence is missing, the rover pauses and retries every half second for up to two seconds. A fresh pair can come from a single sweep or two distinct working cameras that saw the same confirmed track within one second. The second sighting must be current. The rays must agree geometrically and place the item on the original surface inside the original search area.

One matching single-camera sighting can bridge one intermediate sweep. At arrival the simulator discards any pending views from the drive and collects fresh evidence while stationary. A conflicting position, lost identity or fewer than two working cameras stops the trip without an arrival announcement. A brief miss by one of two confirmed lookalikes leaves the identity unresolved.

Run `& $py evaluate_guidance.py` to compare phone and remote scenarios on four furniture surfaces. An arrival counts only if the true item lies inside the requested area and the rover's simulated end pose is within 1 m of the item and faces it within 30 degrees. The rover turns in place toward the item before the arrival check, so that time is included in the trip. Localization is perfect in the simulator, so the heading criterion checks the planner and turn logic, not a real pose estimate. An arrival for an indistinguishable pair counts as wrong. The report's `injected` count records how often the trip reached the two-second mark when a move or camera failure was introduced.

| Scenario | Correct arrivals | Stopped during mission | No destination |
|---|---:|---:|---:|
| Ideal detections, stationary phone or remote | 8 | 0 | 0 |
| Ideal detections, one camera blocked | 32 | 0 | 0 |
| Ideal detections, item moved across room | 0 | 8 | 0 |
| Ideal detections, all cameras offline | 0 | 8 | 0 |
| Ideal detections, two identical phones | 0 | 0 | 4 |
| Noisy detections, stationary phone | 15 | 3 | 2 |
| Noisy detections, stationary remote | 15 | 5 | 0 |
| Noisy detections, one camera blocked, phone | 8 | 10 | 2 |
| Noisy detections, one camera blocked, remote | 10 | 10 | 0 |
| Noisy detections, item moved across room | 0 | 38 | 2 |
| Noisy detections, all cameras offline | 0 | 38 | 2 |
| Noisy detections, two identical phones | 0 | 3 | 17 |

The noisy tests use five seeds per surface, OWLv2 size curves, simulated appearance vectors and independent misses. Correct trips increased from 13 to 48 of 80 stationary and blocked-camera requests; the figure was 50 before the final turn was simulated, which adds one more confirmation sweep before arrival. The simulator stopped on all 34 noisy moves and all 34 noisy outages that actually occurred. The remaining six requests in each group ended before the event. The counts behind every table in this section are in [results/](results/), written with `--json`.

### Persistent misses and phone identity

Run `& $py evaluate_guidance.py --correlated` to model persistent camera misses using the [repeat-image measurements](Project-Alzheimer/results/RESULTS.md). The assumed correlation times are 51 seconds for phones and 64 seconds for remotes. The stationary and blocked-camera tests yielded 2 and 0 correct phone trips and 9 and 6 correct remote trips, respectively, out of 20 each. The appearance-only test also produced two wrong arrivals in 20 lookalike trials. The cameras saw only the other phone, whose appearance matched the owner's reference.

Run `& $py evaluate_guidance.py --tag-mm 55 --scale 2` to test an optional printed identifier. The simulator projects a 55 mm ArUco square with a white border onto a flat, face-up phone and uses the actual OpenCV reader. The second phone contributes no marker pixels. The rendered images use a plain background, mild blur and synthetic noise. They test code readability and geometry under controlled conditions.

The item reader now preserves the 1280 px stream's minimum contour perimeter in pixels on wider streams. Calibration markers keep the original OpenCV setting. At 2560 × 1440, the same 20 initial scenes produced 3 usable two-camera detections before the change and 20 afterward. At 1280 × 720, only 3 of 20 stationary trips succeeded.

If the first pass misses the registered marker, the reader tries a sharpened grayscale image. With 1.2 px blur and seeds 5–9, this recovered two-camera sightings in 14 of 20 initial scenes, up from 5. With 0.55 px blur both methods succeeded in all 20. The extra pass costs processing time when an enrolled marker is absent.

At 2560 × 1440 with 0.55 px blur, the rover completed 20 of 20 stationary trips, 17 of 20 with one camera blocked and 20 of 20 with an unmarked lookalike. It stopped on all 20 moves and all 20 outages. These figures assume a visible, face-up marker and clean surroundings. A stricter Gazebo test, with rendered furniture and random spots instead of surface centres, found the phone in only 8 of 24 cases at 2560 × 1440 and 17 of 24 at 3840 × 2160, never in a wrong place ([details](Project-Alzheimer-rover/sim/README.md#ceiling-cameras)).

Open [Recall.html](Recall.html) and select **Marked phone** to see a trip with a marked phone on the dining table and an unmarked phone on the kitchen counter. The live detector accepts `--item-tag phone_mobile=49` when that marker ID is reserved for the phone. The visible marker and calibrated camera geometry are essential to this mode.

## Speech

[speech_demo.py](speech_demo.py) uses Windows speech synthesis for the example requests, Faster Whisper base for transcription, and MiniLM for the indirect remote request. It checks silence, confirmation, everyday conversation and cancellation. The assistant reply and rover arrival line are rendered to separate WAVs. Use `--tts piper` for the local Piper Lessac voice and `--output folder-name` to keep the WAVs in a new directory. The demo takes synthetic audio from files.

The optional interactive command below records only when prompted and reads the replies aloud on Windows. Each turn lasts four seconds. No wake word or always-on capture is implemented. Only use this mode if a microphone is present.

```powershell
& $py recall_demo.py --mic --speak --semantic
& $py recall_demo.py --semantic --speak --tts piper --wav Recall-voice-lines/01-user.wav Recall-voice-lines/02-user.wav
```

To replay a stop command during the remote trip, pass the recorded command
with its simulated playback time. The rover stops at its current position
and suppresses the arrival line.

```powershell
& $py recall_demo.py --semantic --wav Recall-voice-lines/01-user.wav Recall-voice-lines/02-user.wav --interrupt-wav Recall-voice-lines/06-stop.wav --interrupt-at 2
```

In a Windows terminal with `--mic`, press Enter during a trip to pause and
record a four-second stop command. Say “stop” or “cancel the trip” to end that
trip. Other speech resumes the simulation. Recorded playback exercises the
same command recognition and rover cancellation without a microphone.

In the voice session, a single item request prompts for confirmation. “Yes” or “yes please” authorizes one lookup of current evidence within 30 seconds. “No”, “stop”, “cancel”, silence or expiry discards the pending choice. Typing an unambiguous direct question in text mode can immediately start a simulated trip.

For the separate assistant CLI, use a database produced by the perception server. It opens the database read-only and prints any proposed destination. It never starts a physical mission.

```powershell
$env:PYTHONPATH = ".\Project-Alzheimer;.\Project-Alzheimer-assistant"
& $py -m assistant --db .\Project-Alzheimer\data\items.sqlite --wav request.wav yes.wav
```

### Optional models and speech setup

For `--semantic` and the speech demos, install PyTorch and Transformers in the
main environment and fetch the local MiniLM files. The first setup needs a
network connection. Inference uses the local files.

```powershell
& $py -m pip install torch transformers
& $py -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', local_dir='Project-Alzheimer-assistant/models/all-MiniLM-L6-v2', allow_patterns=['*.json','vocab.txt','model.safetensors'])"
py -3.13 -m venv .venv-speech
$speech = ".\.venv-speech\Scripts\python.exe"
& $speech -m pip install -r speech-requirements.txt
& $speech -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-base')"
& $py speech_demo.py --output Recall-voice-lines
```

The last command uses Windows speech synthesis to generate the example WAVs.
Use a new output folder. To generate the stop command for the interruption
example, run this after creating the folder.

```powershell
& $py -c "from recall_demo import speak; speak('Stop.', 'Recall-voice-lines/06-stop.wav')"
```

The recognizer uses a cached Faster Whisper base model or a local CTranslate2
directory passed with `--whisper`. Use `--speech-python` to select a different
speech interpreter. For Piper, download the voice once.

```powershell
& $speech -c "from huggingface_hub import snapshot_download; snapshot_download('csukuangfj/vits-piper-en_US-lessac-medium', local_dir='Project-Alzheimer-assistant/models/vits-piper-en_US-lessac-medium')"
```

Piper playback uses sherpa-onnx 1.13.8 and the local Lessac Medium model in
`Project-Alzheimer-assistant/models/vits-piper-en_US-lessac-medium`. The folder
contains the ONNX model, tokens, and eSpeak pronunciation data. The pins in
speech-requirements.txt preserve compatibility with that voice.

## Coordinate storage

Keep SQLite on the desktop with perception. It is included in Python and the
assistant reads it through a read-only connection. The assistant resolves an
utterance to a registered item ID. The model sees the utterance and returns a
category. Program code checks registered names and aliases and performs the
parameterized lookup. The rover receives the resulting search area and sighting
time.

The indexed history records meaningful changes and preserves their age,
confidence and surface. SQLite commits the confirmation and the position update
together, so a reader sees them in the same snapshot. A simple coordinate file
would require custom locking and history handling. A database server would add
a service to run for a single local writer.

Run `& $py measure_item_store.py` to reproduce the local measurement. With
20 synthetic items and 10,000 position events, the closed database used
1,085,440 bytes. Across 1,000 local reads, median lookup was 0.232 ms and p95
was 0.483 ms. These figures are for the development PC.

## Verification

```powershell
& $py verify_recall.py --quick
& $py verify_recall.py --speech
```

The second command runs each project in a fresh process and then runs the synthetic Windows speech demo. Heavy model tests require local weights. Separate processes avoid collisions between the projects' same-named experiments packages.

## Engineering notes

- [Household detector comparison](Project-Alzheimer/results/HOUSEHOLD_ITEMS.md) and [reproducible GPU notebook](Project-Alzheimer/experiments/colab/Recall_household_items.ipynb) cover the current prototype shortlist. OWLv2 Base is the preferred general detector. The benchmark measures 2D detection on public photos.
- [Four upper-corner cameras](Project-Alzheimer/results/CORNER_CAMERA_AIM.md) evaluates lens width and aim in the simulated room. Start with a 90° horizontal field of view and aim at the floor center. Real camera calibration and two-view object association remain open.
- [Supplier quote request](Recall_Supplier_Quote_Request.pdf) lists the parts to source. The [planning budget](Recall_Hardware_Budget_Advanced_8GB.pdf) includes the MentorPi M1 Advanced with an 8 GB Pi 5 and assumes an existing RTX 4080 desktop. The quote sheet is the purchasing list.
- [Detector setup](Project-Alzheimer/README.md#setup) covers the optional real detector. Place the [OWLv2 checkpoint](https://huggingface.co/google/owlv2-base-patch16-ensemble) in `Project-Alzheimer/models/owlv2-base-patch16-ensemble` before using a local model configuration.
- [Perception specification](Project-Alzheimer/PERCEPTION_SPEC.md) and [architecture](Project-Alzheimer/ARCHITECTURE.md) define the evidence, geometry and storage rules. The two new optional runtime flags for local appearance references and anonymous people are documented in [CPU detector pilots](Project-Alzheimer/results/PILOTS.md).
- The [Colab notebook](Project-Alzheimer/experiments/colab/Recall_keys.ipynb) reproduces the [Tesla T4 key detection pilot](Project-Alzheimer/results/KEYS_GPU.md). Only public data enters Colab.
- [Assistant](Project-Alzheimer-assistant/README.md) turns an item request into an answer and an optional search area. It carries both the age and the original UTC sighting timestamp so the rover can check for delayed messages.
- [Rover](Project-Alzheimer-rover/README.md) plans a free stand-off pose, rejects stale or invalid destinations and simulates motion. Its map alignment utility converts a planned pose using matched landmarks. The map and the person's position are synthetic.
- [Speech measurements](Project-Alzheimer-assistant/results/WHISPER.md) include the earlier Colab trials. The new local benchmark uses two synthetic voices. These are software checks with no evidence about actual users.
- No real camera, microphone, motor or SLAM map was tested. The open issues include reliable small-object detection, personal identity across viewpoints, real voice and echo handling, localization, continuous replanning, live voice interruption during motion, ROS 2 integration and physical safety testing.
