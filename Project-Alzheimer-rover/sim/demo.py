"""The whole chain, from a question to the rover standing by the item.

    python demo_world.py                              # once
    SIM_WORLD=big/demo.sdf bash run_sim.sh gui:=true  # ROS 2 / WSL
    python demo.py "Where is my backpack?"

1. Gazebo's four ceiling cameras take one photo each.
2. OWLv2 looks for the enrolled items in every photo.
3. The production perception pipeline triangulates, tracks and stores them.
4. The production assistant answers, and gives a search area or declines.
5. Nav2 drives the rover to that area. No position is typed in anywhere.

The items' true positions are read only at the end, to score the result.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

SIM = Path(__file__).resolve().parent
ROOT = SIM.parents[1]
sys.path[:0] = [str(SIM), str(ROOT / "Project-Alzheimer"), str(ROOT / "Project-Alzheimer-assistant")]

from assistant.assistant import Assistant  # noqa: E402
from fast_owl import FastOwl  # noqa: E402
from locate_items import Replay  # noqa: E402
from perception.clock import ManualClock  # noqa: E402
from perception.config import ItemConfig, RoomConfig  # noqa: E402
from perception.run import build_runtime  # noqa: E402
from perception.storage import ItemStore  # noqa: E402

BUILD = SIM / "build" / "big"
WORDS = {"backpack": ("a blue backpack", 0.3), "suitcase": ("suitcase", 0.3), "chair": ("chair", 0.3),
         "hat": ("hat", 0.3), "laptop": ("laptop", 0.3)}
SIZES = {"backpack": (0.36, 0.37, 0.44), "suitcase": (0.29, 0.49, 0.77), "chair": (0.71, 0.70, 1.14),
         "hat": (0.38, 0.40, 0.17), "laptop": (0.33, 0.38, 0.19)}
"""Outer dimensions in metres, as a tape measure would give them (the laptop is open)."""
FLOOR_STANDOFF_M = 0.55
"""From the middle of a large floor item: half its width, half the robot, and a margin."""


def wsl(command, timeout):
    """Run a ROS 2 command inside WSL and return its output."""
    drive, rest = SIM.drive[0].lower(), SIM.as_posix()[2:]
    script = f"source /opt/ros/jazzy/setup.bash && cd '/mnt/{drive}{rest}' && {command}"
    done = subprocess.run(["wsl", "-d", "Ubuntu", "--", "bash", "-c", script], capture_output=True, timeout=timeout)
    return (done.stdout + done.stderr).decode("utf-8", "replace").replace("\0", "")


def understand(question, config, by_camera, frames):
    clock = ManualClock(time.time())
    with ItemStore(clock=clock) as store:
        runtime = build_runtime(config, detector=Replay(tuple(WORDS), by_camera), sources={}, store=store, clock=clock)
        for _ in range(8):  # the scene is still, so every sweep sees the same photos
            runtime.pipeline.step(frames, clock.now())
            clock.advance(1.0)
        return Assistant(store).handle(question)


def resting_on(room_file, x, y, z):
    """The surface under a measured point.

    Perception names a surface only when the point lies on it. A tall item's
    measured point is its middle, well above whatever it stands on.
    """
    surfaces = json.loads(room_file.read_text(encoding="utf-8"))["surfaces"]
    under = [s for s in surfaces if s["x_bounds"][0] <= x <= s["x_bounds"][1]
             and s["y_bounds"][0] <= y <= s["y_bounds"][1] and s["height_m"] <= z + 0.03]
    return max(under, key=lambda s: s["height_m"])["name"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question", nargs="?", default="Where is my backpack?")
    parser.add_argument("--no-drive", action="store_true", help="stop after the answer")
    args = parser.parse_args()
    say = lambda *words: print(*words, flush=True)  # noqa: E731

    say(f"\nYou:    {args.question}")
    shot = BUILD / "shot"
    started = time.time()
    output = wsl("python3 capture_cameras.py --once build/big/shot", 150)
    frames = {name: cv2.imread(str(shot / f"{name}.png")) for name in ("cam_sw", "cam_ne", "cam_se", "cam_nw")}
    if any(f is None for f in frames.values()) or any(
            (shot / f"{n}.png").stat().st_mtime < started - 2 for n in frames):
        raise SystemExit("no fresh photos: is run_sim.sh running with SIM_WORLD=big/demo.sdf?\n" + output[-600:])
    say(f"        4 cameras took a photo ({time.time() - started:.0f} s)")

    started = time.time()
    owl = FastOwl(ROOT / "Project-Alzheimer" / "models" / "owlv2-base-patch16-ensemble", WORDS, SIM / "build" / "owl")
    by_camera = {}
    for name, frame in frames.items():
        by_camera[name] = owl.look(frame)
        say(f"        {name}: " + (", ".join(f"{d['label']} {d['score']:.0%}" for d in by_camera[name]) or "nothing"))
        for d in by_camera[name]:
            x0, y0, x1, y1 = map(int, d["box"])
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 0, 255), 5)
            cv2.putText(frame, f"{d['label']} {d['score']:.0%}", (x0, max(45, y0 - 12)), 0, 1.6, (0, 0, 255), 4)
    half = [cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for f in frames.values()]
    cv2.imwrite(str(BUILD / "demo_seen.png"), np.vstack([np.hstack(half[:2]), np.hstack(half[2:])]))
    say(f"        OWLv2 looked at them ({time.time() - started:.0f} s)")

    config = RoomConfig.load(BUILD / "room.json")
    config = replace(config, detector=None, items=[
        ItemConfig(item_id=n, label=n, display_name=f"your {n}", unique_in_home=True, size_m=SIZES[n])
        for n in WORDS])
    response = understand(args.question, config, by_camera, frames)
    if response.area is None:
        say(f"Recall: {response.text}")
        say("        The rover stays where it is.")
        return 0
    area = response.area
    x, y = area.centre_xy
    surface = area.surface_name or resting_on(BUILD / "room.json", x, y, area.height_m)
    place = surface.replace("_", " ")
    say("Recall: " + response.text.replace("somewhere I could see", f"on the {place}"))
    say(f"        calculated position: x={x:.2f} m, y={y:.2f} m, height {area.height_m:.2f} m, on the {place}")
    truth = json.loads((BUILD / "demo_truth.json").read_text(encoding="utf-8"))[area.item_id]
    say(f"        (check: truly at x={truth[0]:.2f}, y={truth[1]:.2f}; off by {math.dist((x, y), truth[:2]) * 100:.0f} cm)")
    if args.no_drive:
        return 0

    standoff = f"--standoff {FLOOR_STANDOFF_M}" if surface == "floor" else ""
    say("        The rover is on its way...")
    output = wsl(f"python3 recall_trip.py --centre {x} {y} --surface {surface} --item {area.item_id} "
                 f"--radius {area.radius_m} {standoff} --timeout 500", 700)
    lines = [line for line in output.splitlines() if line.startswith("{")]
    if not lines:
        raise SystemExit("the trip gave no result:\n" + output[-800:])
    trip = json.loads(lines[-1])
    if trip["status"] == "arrived":
        end = trip["end_truth"]
        gap = math.dist(end[:2], truth[:2])
        turn = abs(math.degrees(math.remainder(math.atan2(truth[1] - end[1], truth[0] - end[0]) - end[2], math.tau)))
        say(f"Rover:  Your {area.item_id} should be around here.")
        say(f"        (check: {gap:.2f} m from the real {area.item_id}, facing it within {turn:.0f} degrees, "
            f"drove {trip['path_length_m']:.1f} m in {trip['sim_duration_s']:.0f} s, "
            f"never closer than {trip['closest_approach_m']:.2f} m to furniture or walls)")
        good = gap <= 1.0 and turn <= 30
    else:
        say(f"Rover:  I stopped before getting there ({trip['status']}: {trip.get('reason', 'see the log')}).")
        good = False
    (BUILD / "demo_result.json").write_text(json.dumps(
        {"question": args.question, "answer": response.text, "position": [x, y], "true_position": truth, "trip": trip,
         "correct": good}, indent=2), encoding="utf-8")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
