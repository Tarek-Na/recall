# Rover: drive near the item, say "around here"

Work-plan item 5 of the Project-Alzheimer system, the robot side. It is a
**simulation only**: there is no real robot yet. The `rover` package itself is
a dependency-light kinematic simulator. A higher-fidelity Gazebo + Nav2
simulation of the same robot and room, with lidar localization scored against
ground truth, is in [sim/](sim/README.md). The target robot is
a Hiwonder MentorPi M1 (mecanum wheels, about 0.21 × 0.17 × 0.15 m,
Raspberry Pi 5, ROS 2 Humble, lidar).

**One room** (prototype). The room comes from the perception project's
`config/room.example.json`, so robot and cameras share one world frame: metres,
Z up, origin at the floor marker. Every surface except the floor is furniture
the robot cannot enter.

```
search area from the assistant      rover
{centre_xy, radius_m, age, ...}  ->  refuse? (no age, area too wide, nowhere reachable near it)
                                 ->  stand-off goal: free floor, >= max(radius, 0.25 m), <= 1.0 m from the item,
                                     closest such spot, facing the item
                                 ->  A* path on a 2.5 cm grid, obstacles grown by 0.14 m robot radius + 0.05 m margin
                                 ->  drive at <= 0.2 m/s; stop while a person is within 0.5 m
                                 ->  "Your reading glasses should be around here, on the coffee table."
```

## Contract

The input is the assistant's `SearchArea` (`assistant/area.py`) or a plain
dict with the same fields: `item_id`, `centre_xy`, `radius_m`, `surface_name`,
`age_seconds`, and optionally `display_name`. The assistant also supplies `last_seen_at` (UTC seconds) and `surface_assumed`. This package does not import the
assistant.

- **No age, no motion.** A position without its age is refused, as everywhere
  in this system.
- The default age limit at planning is 10 seconds. A supplied `last_seen_at` is checked against the rover clock. Old messages carrying only relative age cannot account for transit delay. Invalid coordinates, negative ages and assumed surfaces are refused.
- **Never onto the item.** The reported spot plus the stand-off disc is off
  limits while driving, so a floor item is not driven over.
- **Refuses rather than guesses.** It refuses if the area is wider than
  `max_standoff_m`, if no free reachable spot is within reach of it, or if the
  start is not free floor.
- **Waits for people.** If a person stays in the way for `max_wait_s` (120 s),
  the result is `BLOCKED`, with no phrase and no squeezing past.
  Person and target waits have separate timers. A successful move or turn
  resets the person timer. A callback result other than `WAIT_FOR_TARGET`
  resets the target timer. Reaching `max_wait_s` for target confirmation
  ends the trip with `TARGET_LOST`.
- **Trip limit.** `MissionConfig.max_duration_s` defaults to 600 seconds of
  simulated time, including waits and turns. At the limit the rover stops
  at its current pose with `BLOCKED` and reason "trip took too long".
  It skips the arrival phrase.
- **Final turn.** `Mission.run` accepts `start_yaw_rad` (default 0.0). The rover
  faces each translation step's direction. At the last waypoint it turns in
  place along the shortest arc toward `goal.yaw_rad`. The turn takes `dt_s`
  steps at up to `MissionConfig.max_yaw_rate_rps` (default 1.0 rad/s).
  Both limits must be finite and positive. Cancellation, target checks and
  person stops apply throughout the turn. The arrival check starts once the
  rover faces the item.
  `result.headings` records one yaw in radians per `(t, x, y)` trajectory
  entry. `result.yaw_rad` gives the last heading, or `None` on refusal.
- Invalid person coordinates also produce `BLOCKED`. An optional
  `Mission.run(..., keep_going=callback)` checks the elapsed simulation time
  before each step, including waiting. Returning false stops the trip with
  `CANCELLED` and suppresses the arrival phrase. The synchronous voice demo
  cannot listen for interruptions while the mission is running.
- **No pronouns in the phrase.** "Glasses" is plural and "phone" is singular,
  so the phrase never uses "it" or "they".
- **Recheck the destination.** The integrated demo passes a
  `check_target(elapsed, arriving)` callback before each control step and
  before announcing arrival. `WAIT_FOR_TARGET` holds position for another
  check. Returning a reason ends the trip with `TARGET_LOST` and retains
  the actual trajectory. A standalone mission with no callback uses its
  original search area throughout.

All distances are settings: `MissionConfig`, `StandoffPolicy`, and `Grid`
(inflation and cell size).

## Run

Use the perception project's venv. The only dependency is numpy.

```bash
python -m pytest
python -m experiments.position_error      # results/POSITION_ERROR.md (several minutes)
```

```python
from rover import Mission, load_room
result = Mission(load_room()).run(search_area, start_xy=(3.2, 2.4))
result.status, result.goal, result.phrase
```

## Playing with the error (simulated)

See `results/POSITION_ERROR.md`. Item spots are placed on every surface, the
reported position is perturbed by Gaussian error, and the experiment counts
how often the rover stops within 1 m of the true item and faces it within
30°.

Pointed right / missed / refused, 125 spots over all surfaces:

| error sigma | r = 0.15 m | r = 0.20 m | r = 0.30 m | r = 0.50 m |
|---|---|---|---|---|
| 0-5 cm | 99 / 0 / 1% | 99 / 0 / 1% | 99 / 0 / 1% | 98 / 0 / 2% |
| 10 cm | 92 / 6 / 2% | 92 / 6 / 2% | 93 / 4 / 3% | 97 / 0 / 3% |
| 20 cm | 69 / 29 / 2% | 69 / 29 / 2% | 72 / 26 / 2% | 80 / 17 / 3% |

- **Up to 5 cm of error changes nothing.** The 1% refused is one
  coffee-table spot, at (0.74, 3.40). The only free floor within 1 m of it is a
  pocket between the coffee table, the sideboard and the west wall, which the
  robot cannot reach (checked). Refusing is the right answer there.
- **At 10–20 cm, a wider radius helps.** The robot stands further back, so the
  same error is a smaller angle. At 20 cm of error, the miss rate falls from
  29% (r = 0.20 m) to 17% (r = 0.50 m).
- **Floor items suffer most at large error** (44% at 20 cm, r = 0.20 m). The
  robot stops only 0.25 m from the reported spot, so 20 cm of error is a wide
  angle. The 30° facing test is strict at that range.
- **Not measured:** the real camera error. If it is about 1–3 cm, as in the
  perception simulation, the 0.20 m start is fine. If it is 10 cm or more,
  widen the radius toward 0.5 m.

## What remains for the real robot

- **ROS 2 bridge.** Send the goal as a Nav2 `NavigateToPose` (map frame, x, y,
  yaw), and let Nav2 and the robot's lidar do real planning and obstacle
  avoidance. This simulator's planner is a stand-in for checking the logic.
- **Map alignment.** `rover.alignment.MapAlignment.fit(world_xy, map_xy, tolerance_m=...)` fits a rigid transform from at least three non-collinear landmarks. Its `pose(goal)` returns map XY and quaternion components for a planned stand-off goal. Actual landmark measurements and a Nav2 bridge remain open.
- **People.** Real person detection comes from the robot's lidar or depth
  camera. Here a person is just a circle with a known position.
- **Safety.** At about 15 cm tall, the robot is a trip hazard for an elderly
  person. Slow speeds, stopping near people, and a light or sound while it
  moves all need testing in a real home.
- **Not modelled:** battery life (7.4 V, 2200 mAh), wheel slip on rugs,
  thresholds, real lidar noise, and furniture the room file does not list
  (chairs, the sofa).
