# Gazebo + Nav2 simulation of the rover

A higher-fidelity check on the kinematic simulator in `rover/mission.py`. The
same room file drives both, and both use the same stand-off planner
(`Mission.plan`). This simulation adds what the kinematic one assumes away:

| | Kinematic (`rover/mission.py`) | Gazebo + Nav2 (this folder) |
|---|---|---|
| Robot position | known exactly | estimated by AMCL from a simulated lidar and drifting wheel odometry |
| Robot shape | point (grid inflated by the radius) | 0.21 × 0.17 m box with mass |
| Motion | constant speed, instant start and stop | Nav2 MPPI controller, acceleration limits, 10 Hz control |
| Obstacles | furniture rectangles | rendered furniture: table legs and tops, solid sideboard and counter |
| Path | A* on a 2.5 cm grid | Nav2 planner and costmaps, keepout mask for furniture |
| Arrival | when the planned point is reached | when Nav2's goal checker accepts its *own estimate* of the pose |

Scoring always uses Gazebo's ground-truth pose, which the robot never sees.
That is the point: a robot that believes it arrived somewhere it did not is
exactly the "confident wrong location" the project must avoid.

## Stack

ROS 2 Jazzy, Gazebo Harmonic (8.x) through `ros_gz`, Nav2 and rosbridge, on
Ubuntu 24.04 (native or WSL2).

```bash
# once, as root (WSL: wsl -d Ubuntu -u root -- bash ...)
bash Project-Alzheimer-rover/sim/install_wsl.sh

# start (headless; add gui:=true for the Gazebo window)
bash Project-Alzheimer-rover/sim/run_sim.sh
# wait for "Managed nodes are active" three times in the log, then:
source /opt/ros/jazzy/setup.bash
python3 Project-Alzheimer-rover/sim/recall_trip.py --centre 1.2 3.1 --surface coffee_table --item remote_tv

# stop everything, including a Gazebo server that outlived its launch
bash Project-Alzheimer-rover/sim/stop_sim.sh
```

`recall_trip.py` prints one JSON object: status, whether the arrival counts as
correct (same rule as `evaluate_guidance.py`: within 1 m of the item and
facing it within 30°), simulated duration, path length, goal, true and
estimated end poses, and the localization error at the end.

By default, if Nav2's global costmap shows the goal blocked for at least three
simulated seconds across three or more fresh updates, the rover looks for another
reachable stand-off spot with 5 cm of extra clearance. It also checks for a
replacement if Nav2 fails while the goal is blocked. Each trip allows up to
three changes within the original timeout. The report lists every attempted
pose in `goals`, the count in `goal_changes` and the final pose in `goal`.
Use `--change-goal off` to keep the original goal. Simulation results are pending.

## Files

| File | Role |
|---|---|
| `generate_world.py` | Room file → `build/room.sdf` (Gazebo world), `build/room_scan_map` (what a 12 cm lidar sees: walls, solid furniture, table legs; used by AMCL and the planner) and `build/room_map` (every furniture footprint; the Nav2 keepout mask) |
| `models/mentorpi/model.sdf` | Simplified MentorPi M1: chassis, 360° 12 m lidar at 0.12 m, depth camera facing the floor ahead, holonomic velocity control, exact odometry (`/odom_exact`), ground-truth pose publisher |
| `drifting_odom.py` | Adds systematic scale and yaw error plus random slip to `/odom_exact`, giving the `/odom` the robot uses. Launch argument `seed:=N` changes the slip |
| `cmd_watchdog.py` | Halts the robot when Nav2's commands stop arriving; with `guard:=true` also slows or stops it near what the lidar sees |
| `floor_scan.py` | Turns the floor camera's depth images into a scan of remembered low obstacles, `/floor_scan`. Launch argument `floor_camera:=false` switches it off |
| `route_room.json` | One stop per furniture surface, for `recall_trip.py --route` |
| `make_nav2_params.py` | Nav2 parameters from the installed release's defaults, with this robot's limits (0.2 m/s, 1 rad/s, radius 0.14 m) and AMCL's omnidirectional motion model |
| `recall_sim.launch.py` | Gazebo, robot spawn, ROS–Gazebo bridge, Nav2, keepout filter, rosbridge (port 9090) |
| `camera_world.py`, `run_cameras.sh`, `capture_cameras.py`, `locate_phone.py` | The ceiling-camera test with a marked phone |
| `demo_world.py`, `demo.py`, `fast_owl.py`, `big_world.py` | The full demo, its world, OWLv2 on the CPU through OpenVINO, and random layouts of large items |
| `benchmark_world.py`, `benchmark.py` | Success rate over random tidy and cluttered layouts |
| `benchmark_drives.py`, `run_drives.sh` | Drives to a sample of those answers, among solid objects the robot does not know about |
| `item_world.py`, `locate_items.py` | The same cameras with OWLv2 and unmarked items |
| `run_sim.sh`, `stop_sim.sh` | Generate and launch; stop everything |
| `recall_trip.py` | One trip to a search area, scored against ground truth |

## The full demo: question to rover

First-time setup, besides `install_wsl.sh` above (the demo expects a WSL
distribution named `Ubuntu`). From the repository root, in the project
environment on Windows:

```powershell
python -m pip install -e ".\Project-Alzheimer[test,models]" -e ".\Project-Alzheimer-assistant[test]" -e ".\Project-Alzheimer-rover[test]" openvino Pillow
python -c "from huggingface_hub import snapshot_download; snapshot_download('google/owlv2-base-patch16-ensemble', local_dir='Project-Alzheimer/models/owlv2-base-patch16-ensemble')"
```

Then:

```bash
python Project-Alzheimer-rover/sim/demo_world.py                                  # project environment, once
SIM_WORLD=big/demo.sdf bash Project-Alzheimer-rover/sim/run_sim.sh gui:=true      # ROS 2 / WSL
python Project-Alzheimer-rover/sim/demo.py "Where is my backpack?"                # project environment
```

Four simulated ceiling cameras photograph the room, OWLv2 finds the enrolled
items, the production pipeline triangulates them, the production assistant
answers, and Nav2 drives the rover there. No position is typed in. Items:
backpack, suitcase, chair, hat, laptop. `build/big/demo_seen.png` shows what
the detector saw. The first run exports the model, which takes a few minutes.

The cameras match the ones on the purchase list (Dahua IPC-HDW2441T-S, 2.8 mm:
2688 x 1520, about 95 degrees), without their lens distortion.

Three questions in one fixed layout, each asked once:

| Question | Position error | Stopped from the item |
|---|---:|---:|
| Where is my backpack? | 5 cm | 0.63 m |
| Where is my hat? | 1 cm | 0.58 m |
| Where is my laptop? | 1 cm | 0.77 m |

![What OWLv2 sees through the four cameras](../results/demo_seen.jpg)

Known gaps: perception names no surface for tall items, because it measures
their middle; the demo looks up what is underneath. Shoes are left out of the
demo: they sit below the 12 cm lidar, so the robot would not see them.

If the window makes the simulation crawl, start it without `gui:=true` and with
`GALLIUM_DRIVER=llvmpipe` in front (the processor draws instead of the graphics
chip), then open the viewer separately with `gz sim -g`. On the development
laptop that took it from about 0.13 to 0.9 of real time.

## Benchmark: 20 random layouts

```bash
python Project-Alzheimer-rover/sim/benchmark_world.py                              # project environment
CAMERA_SCENE=benchmark bash Project-Alzheimer-rover/sim/run_cameras.sh             # ROS 2 / WSL
python Project-Alzheimer-rover/sim/benchmark.py --json Project-Alzheimer-rover/results/benchmark.json
```

Each layout is photographed tidy and with ten extra objects and a standing
person, then scored as clear, dim and blurry photos. One of the five items is
always missing. This scores where the rover would be sent, not the drive.
"Right" is within 20 cm. Recognition takes about an hour on the laptop CPU.

| Room | Photos | Right, no size check | Right, with it | Sent for a missing item, before | After |
|---|---|---:|---:|---:|---:|
| Tidy | clear | 72/80 | 74/80 | 0/20 | 0/20 |
| Tidy | dim | 72/80 | 73/80 | 0/20 | 0/20 |
| Tidy | blurry | 65/80 | 66/80 | 0/20 | 0/20 |
| Cluttered | clear | 57/80 | 73/80 | 4/20 | 0/20 |
| Cluttered | dim | 61/80 | 69/80 | 1/20 | 0/20 |
| Cluttered | blurry | 57/80 | 71/80 | 3/20 | 0/20 |

An item that was present was never put in the wrong place; the rest were
declined. The size check (`size_m` in the room file) sets aside objects far too
small to be the item: a lunch box and a toy box had been taken for the suitcase.
Its 70% limit was chosen on these same scenes, so the "with" columns are
optimistic; the next section tries it on new ones. The three photo qualities
reuse the same 20 layouts, so they are not independent.

### New rooms

Twenty layouts that played no part in choosing the limit, clear photos only
(`results/benchmark_new_rooms.json`; `benchmark_world.py --seed 200 --out
build/newrooms`, `CAMERA_SCENE=newrooms`, `benchmark.py --scene newrooms
--quality clear`):

| Room | Right, no size check | Right, with it | Sent for a missing item, before | After |
|---|---:|---:|---:|---:|
| Tidy | 74/80 | 76/80 | 0/20 | 0/20 |
| Cluttered | 65/80 | 77/80 | 2/20 | 0/20 |

No item was put in the wrong place. Same five items and same clutter objects as
before, so this says nothing about other belongings.

### Driving to the answers

```bash
python benchmark_drives.py prepare --scene newrooms --json ../results/benchmark_new_rooms.json
bash run_drives.sh newrooms                       # ROS 2 / WSL; --guard off, --camera off
python benchmark_drives.py score --scene newrooms --out build/drives_on_camera_on.json
```

Every answer in 16 cluttered new rooms, 61 trips, each in a fresh simulation.
Add `--first 8` to `prepare` for the last eight rooms. The items, the clutter
and a standing person are solid, with their real shape, and unknown to the robot.

Three settings, same trips:

- **Lidar, old margin:** inflation radius 0.24 m, no guard.
- **Lidar, guard:** inflation radius 0.35 m, and a guard that slows or stops the
  robot when its lidar sees something close in its path (`rover/proximity.py`).
- **Floor camera:** the same, plus a depth camera that looks at the floor ahead.
  The robot remembers low obstacles for up to 120 s after last seeing them
  (`rover/floor_obstacles.py`) and clears each cell as soon as it sees bare
  floor there. It keeps 8 cm from obstacles and turns to face where it
  drives, because the camera sees nothing beside or behind it.

Settings were chosen on rooms 0-7. Rooms 8-15 were not used for that.

| Outcome | Lidar, old margin | Lidar, guard | Floor camera | Rooms 8-15 only: guard | camera |
|---|---:|---:|---:|---:|---:|
| Arrived within 1 m of the item, facing it | 39 of 61 | 40 of 61 | 53 of 61 | 18 of 30 | 25 of 30 |
| Touched something | 18 | 17 | 1 | 10 | 0 |
| Gave up, ran out of time or got lost | 4 | 4 | 6 | 2 | 4 |
| Arrived, but not facing the item | 0 | 0 | 1 | 0 | 1 |
| Average time of a successful trip | 14 s | 13 s | 25 s | 10 s | 25 s |

- Every contact without the camera was with something below the 12 cm lidar: with
  the guard, a glove (8), a shoe (5) and the standing person's feet (4). The lidar
  sees legs but not feet, which reach about 15 cm further. The guard alone did
  not help.
- The one contact left is with a chair (room 3). The closest pass to the person
  was 5 cm, on a trip where the robot got lost. **That is still too close.** The
  person stands still in all of these trips.
- One trip stopped 0.47 m from the chair, turned 30.5 degrees from it. The limit
  is 30, so it counts as a miss.
- The camera's range and view are published figures, not checked for our kit, and
  its height (13 cm) and tilt (30 degrees down) are assumptions. Depth is clean
  apart from 1 cm of noise: no shiny, black or sunlit floors.

Trips stopped by a fault in the test were run again: one lost Nav2 reply (guard),
six where the simulation or Nav2 did not start or answer (camera), and eight
stopped by a rule that treated the edge of a tabletop as solid (three old, five
camera). That rule was corrected after seeing rooms 8-15; the robot's settings
were not changed. Results are in `results/benchmark_drives.json`.

`--camera off` switches the camera off. The old margin is not a switch: set
`inflation_radius` to 0.24 in `make_nav2_params.py`. An earlier version of this
section had 15 of 31 arriving. It chained trips, so ten were never driven, and
used oversized boxes as the objects' solid shapes.

### A person walking across the route

The lidar guard treats everything as standing still, so the robot drove into a
simulated person who walked across its path. The command watchdog now holds the
robot still when the lidar sees something arrive in open space within 1 m, until
2 s after the last such movement (`rover/movement.py`; `yield:=false` turns it
off). It uses only the lidar and odometry.

```bash
bash run_drives.sh newrooms --walk on              # --yield off to compare
python benchmark_drives.py score --scene newrooms --walk on
```

`prepare` also writes the walks. The person crosses the route four times at
0.6 m/s (`--walk-speed`) and never reacts to the robot. They keep 30 cm from
furniture and from loose objects taller than the lidar; trips with no room for
that are left out. Contact while the robot moves counts as the robot's contact.
A person walking into a robot that is standing still is counted separately.

**Simulation results** (`results/walking_person.json`). One run per trip with
each setting, at one walking speed (0.6 m/s). We discarded the first runs because
the person walked through suitcases and chairs. Those runs already covered
rooms 8-15.

| Same 33 walks | Reached the item | Robot hit the person while moving | Person walked into the waiting robot |
|---|---:|---:|---:|
| yield off | 10 (7/18, 3/15) | 23 (11, 12) | 0 |
| yield on | 29 (16/18, 13/15) | 0 | 9 (5, 4) |

The figures in brackets are for rooms 0-7 and 8-15, in that order. A trip ends
when the moving robot hits the person, so the 23 runs with yield off stopped
there. With yield on, the smallest gap to the person while the robot moved
was 12.6 cm. No trip ended with an arrival at the wrong place.

With yield on, the robot got stuck long after the last hold ended on four
trips (room 1 laptop, room 3 suitcase, room 13 backpack, room 15 suitcase).
The cause is unknown. Two walks tested little: the person completed no crossing
with either setting (room 7 backpack and suitcase).

With the person standing still, 54 of 61 trips were correct with the change,
53 before. There was one contact each time: a shoe in room 1 with the change,
a chair in room 3 before.

Known limits:

- Someone hidden behind an object is noticed only once they step out.
- Standing still does not stop a person from walking into the robot.
- A person already standing still is not recognised as a person.
- The simulated person glides: their legs do not swing.

## Results so far (simulation only)

**Driving** (`results/sim_route.json`): three laps of four stops from a cold
start, 12 of 12 correct, no contact, true position error 5-12 cm at arrival,
centre never closer than 18 cm to furniture or a wall. One seed, one room.

**Being lost.** `recall_trip.py` checks the lidar against the map at the robot's
own estimate before moving, while driving and on arrival
(`rover/localization.py`, `results/LOCALIZATION_CHECK.md`). It refuses when the
scan fits badly, or fits clearly better somewhere else. `--mislead DX DY DEG`
shifts the robot's belief to test it. One Gazebo run each, from beside the
dining table:

| False belief | Fit at belief | Best fit elsewhere | Result |
|---|---:|---:|---|
| 1 m along the wall | 65% | 100% | refused to move |
| 0.6 m across the room | 31% | 100% | refused to move |
| half turn on the spot | 7% | 100% | refused to move |
| half turn about the room centre | 66% | 100% | refused to move |

Six trips with an honest belief all arrived. With the first check alone the 1 m
case passed and the robot drove into a no-go area. The synthetic study still
lets 38% of half-turn errors through, so this is not a complete defence.

## Ceiling cameras

Does the real perception pipeline find a phone it is only shown in pictures?

```bash
python Project-Alzheimer-rover/sim/camera_world.py --width 3840   # project environment
bash Project-Alzheimer-rover/sim/run_cameras.sh                   # ROS 2 / WSL
python Project-Alzheimer-rover/sim/locate_phone.py                # project environment
```

Four cameras at the calibrated poses photograph a phone with a printed 55 mm
marker, plus an unmarked lookalike, at 24 random spots. Images go through the
production marker reader, triangulation, tracker and item store. The true
position is used only for scoring.

| Images | Found | Coffee table | Dining table | Sideboard | Counter | Median / worst error | Wrong place |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2560 x 1440 | 8 of 24 | 1/6 | 1/6 | 6/6 | 0/6 | 0.5 / 0.8 mm | 0 |
| 3840 x 2160 | 17 of 24 | 6/6 | 4/6 | 6/6 | 1/6 | 0.4 / 0.7 mm | 0 |

At 1440p the marker was read in 21 of 22 views where it spanned 18 px or more,
and in 8 of 70 smaller ones, so image resolution decides whether the phone is
found. The counter stays a blind spot. With fewer than two readings the system
answered that it did not know.

The error figures are **not** real-world accuracy: calibration is perfect, the
lens has no distortion or blur, and the phone always lies face up.

## Ceiling cameras with the AI detector

```bash
python Project-Alzheimer-rover/sim/item_world.py                              # project environment
CAMERA_SCENE=items bash Project-Alzheimer-rover/sim/run_cameras.sh            # ROS 2 / WSL
python Project-Alzheimer-rover/sim/locate_items.py                            # project environment
```

No markers: OWLv2 Base has to recognise modelled glasses, keys, a remote and a
phone in 48 photos (12 random layouts, 3840 x 2160), next to two scanned decoys
from Google Scanned Objects (CC BY 4.0). Results are in
`results/camera_items.json`.

| Item | Recognised, camera views | Located within 20 cm, layouts | Median error, cm |
|---|---:|---:|---:|
| TV remote | 27 of 46 | 9 of 12 | 0.1 |
| Phone | 12 of 46 | 3 of 12 | 0.2 |
| Glasses | 7 of 48 | 1 of 12 | 0.7 |
| Keys | 0 of 47 | 0 of 12 | - |

These are **not** recognition rates for real belongings: the items are simple 3D
models. What the test shows is the chain behind the detector:

- Two correct boxes give an accurate position. Recognition is the weak link.
- The detector called the phone a remote in 19 views and the mouse a phone in
  10. Asked for the TV remote in each layout, the assistant sent the rover 5
  times, always to the remote, and declined 7 times.
- When it declines it may still add "I can see a remote control on the ...",
  which was sometimes the phone. A person could act on that.
- OWLv2 shrinks every photo to 960 px. A 960 px tile at full resolution
  recovered 2 of 5 missed glasses and 0 of 5 missed keys (a spot check), so
  tiling alone will not make keys findable.

## Connecting Claude (MCP)

rosbridge listens on `ws://localhost:9090`; WSL2 forwards it to Windows.
`ros-mcp-server` (robotmcp, Apache-2.0, reviewed at commit `476591a`) is
installed in its own environment at `C:\Users\User\tools\ros-mcp-server` and
registered in the repository's `.mcp.json` (ignored by git) as server `ros`.
It loads when a Claude Code session starts; approve it when asked. Its tools
can list and echo topics, call services and send actions such as Nav2
`NavigateToPose` goals. It can also publish velocity commands, which is
harmless here but must be used with care on the real robot.

## Lessons from bringing it up

Each of these failed silently or misleadingly first:

- **One map for localization and keepout is wrong.** The lidar at 12 cm sees
  table legs, not tops. With table footprints drawn solid in AMCL's map, the
  scans never matched, and one trip "arrived" 2 m from where the robot
  believed it was. Two maps fix it.
- **Gazebo's odometry noise setting does not make odometry drift.** It only
  touches the reported velocity; the position stays exact. `drifting_odom.py`
  supplies the drift.
- **AMCL's defaults suit a bigger room.** They correct every 25 cm, assume a
  20 cm lidar error and treat half of all beams as random. See
  `make_nav2_params.py` for the values used and what they changed.
- **Compare poses at the same instant.** An early version of `recall_trip.py`
  compared a stale estimate with a fresh true pose and reported errors of up
  to 46 cm that were not there.
- **A stalled computer must not leave the robot driving.** Gazebo holds the
  last velocity command forever. Nav2 stalled under load and the robot drove
  into a wall. `cmd_watchdog.py` now stops it after 0.5 s of silence. The real
  motor controller needs the same guard.
- **A real stop is never exactly on target.** Nav2 parked 1 cm inside the
  planner's safety margin, and the planner then refused every later trip. It
  may now start from inside the margin (`Grid.nearest_free`).
- **Nav2's default velocity smoother allows no lateral acceleration**, which
  silently turns a mecanum robot into a differential drive.
- **Jazzy's default controller is MPPI**, which refuses a control period
  longer than its model step.
- **Lifecycle bonds use wall-clock time.** When the simulation falls behind
  real time, the default 4 s bond timeout shuts the whole stack down mid-trip.
  The launch sets 20 s.
- **Two services were fighting over the clock.** WSL follows Windows time while
  `systemd-timesyncd` sets internet time. With Windows 30 s off, the clock
  jumped by 30 s every few seconds, and Nav2 stalled in ways that looked like
  overload. `install_wsl.sh` now turns timesyncd off inside WSL.
- **WSL2 renders on the CPU unless told otherwise.** `run_sim.sh` sets
  `GALLIUM_DRIVER=d3d12` so the Gazebo window uses the Windows GPU. The
  user must be in the `render` group.

## Limits

- Drive is holonomic velocity control on the chassis, not simulated mecanum
  rollers (whose contact is notoriously hard to tune in Gazebo).
- The development laptop runs the simulation at roughly 0.4× real time
  headless. All timing in results is simulated time.
- The MentorPi M1 ships with ROS 2 Humble; this simulation uses Jazzy (the
  release paired with Ubuntu 24.04 and Gazebo Harmonic). The Nav2 interfaces
  used here (`NavigateToPose`, AMCL, costmap filters) exist in both, but
  parameters should be re-checked against Humble before running on the robot.
- The odometry drift sizes are assumptions, not MentorPi measurements.
- The robot does not recognise people. It reacts to movement near it, and a
  person who stands still is an obstacle like any other. The kinematic
  simulator's rule of waiting for a person within 0.5 m is not built in here.
