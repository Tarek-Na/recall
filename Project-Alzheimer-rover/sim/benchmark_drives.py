"""Drive a sample of the benchmark's answers in Gazebo.

    python benchmark_drives.py prepare --scene newrooms --json ../results/benchmark_new_rooms.json
    bash run_drives.sh newrooms                       # ROS 2 / WSL
    python benchmark_drives.py score --scene newrooms --out ../results/benchmark_drives.json

Takes the first cluttered rooms and every item the system gave a place for.
The items, clutter and person are solid and are not on the robot's map. The
robot starts at a random free spot and drives the answers one after another.
Scored against the items' true positions, not the calculated ones.
"""
import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM.parent))
from rover.drive_checks import box_clearance, item_error, near_item  # noqa: E402

PERSON = ((-0.25, -0.25, 0.0), (0.25, 0.25, 1.8))
START_CLEARANCE = 0.25
TRIP_TIMEOUT_S = 150


def bounds(folder, name):
    import numpy as np

    if name == "person":
        return tuple(map(np.array, PERSON))
    mesh = next(p for p in (folder / name).rglob("*.obj") if "_Col" not in p.name)
    with open(mesh, errors="ignore") as lines:
        points = np.array([parts[1:4] for line in lines if (parts := line.split()) and parts[0] == "v"], float)
    return points.min(0), points.max(0)


def prepare(args):
    import numpy as np
    from demo import FLOOR_STANDOFF_M
    from benchmark_world import CLUTTER, QUESTIONS, spot
    from big_world import ITEMS
    from camera_world import text

    need = {**{n: ITEMS[n][4] for n in QUESTIONS}, **{n: CLUTTER[n][4] for n in CLUTTER}}
    folder = SIM / "build" / args.scene
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    raw = json.loads((folder / "room.json").read_text(encoding="utf-8"))
    furniture = [s for s in raw["surfaces"] if s["name"] != "floor"]
    benchmark = json.loads(args.json.read_text(encoding="utf-8"))
    if benchmark.get("seed", plan["seed"]) != plan["seed"]:
        raise ValueError("benchmark and plan have different seeds")
    answers = benchmark["questions"]
    rng = np.random.default_rng(plan["seed"])
    scenes = [s for s in plan["placements"] if s["room"] == "cluttered"][:args.rooms]
    for old in folder.glob("drive_*"):
        if re.fullmatch(r"drive_\d+(?:\.sdf|\.log|_start\.txt|_(?:stops|obstacles|result)\.json|_result\.tmp)",
                        old.name) and old.is_file():
            old.unlink()
    for scene in scenes:
        layout = scene["layout"]
        stops = [{"item": a["item"], "surface": a.get("surface"), "centre": a["sent_to"],
                  **({"standoff": FLOOR_STANDOFF_M} if a.get("surface") == "floor" else {})}
                 for a in answers if a["layout"] == layout and a["room"] == "cluttered"
                 and a["quality"] == "clear" and a["sent_to"] is not None]
        tree = ET.parse(folder / "cameras.sdf")
        world = tree.getroot().find("world")
        obstacles, footprints, taken = [], [], []
        for model in list(world.findall("model")):
            name = model.get("name")
            if name.startswith("cam_"):
                world.remove(model)  # nothing photographs these drives
            if name not in scene["move"]:
                continue
            x, y, z, yaw = scene["move"][name]
            if z < -1:
                world.remove(model)
                continue
            model.find("pose").text = f"{x} {y} {z} 0 0 {yaw}"
            low, high = bounds(folder, name)
            middle, size = (low + high) / 2, high - low
            collision = ET.SubElement(model.find("link"), "collision", name="collision")
            text(collision, "pose", (*middle, 0, 0, 0))
            text(ET.SubElement(ET.SubElement(collision, "geometry"), "box"), "size", tuple(size))
            c, s = math.cos(yaw), math.sin(yaw)
            box = [x + c * middle[0] - s * middle[1], y + s * middle[0] + c * middle[1],
                   size[0] / 2, size[1] / 2, yaw]
            footprints.append(box)
            if z == 0:
                obstacles.append(box)
                taken.append((x, y, need[name]))
        for _ in range(20000):
            start = spot(rng, raw["room"], furniture, "floor", START_CLEARANCE, taken.copy())
            if box_clearance(*start[:2], footprints) >= START_CLEARANCE:
                break
        else:
            raise RuntimeError(f"no free start in layout {layout}")
        stem = folder / f"drive_{layout:02d}"
        ET.indent(tree)
        tree.write(f"{stem}.sdf", encoding="utf-8", xml_declaration=True)
        Path(f"{stem}_stops.json").write_text(json.dumps(stops, indent=1), encoding="utf-8")
        Path(f"{stem}_obstacles.json").write_text(json.dumps(obstacles), encoding="utf-8")
        Path(f"{stem}_start.txt").write_bytes(f"x:={start[0]} y:={start[1]} yaw:={start[3]}\n".encode())
        print(stem.name, "start", [round(v, 2) for v in start[:2]], [s["item"] for s in stops])


def read_reports(stops, result):
    """Only a matching prefix can be attributed to the requested stops."""
    try:
        rows = json.loads(result.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return []
    if not isinstance(rows, list) or len(rows) > len(stops):
        return []
    reports = []
    for stop, row in zip(stops, rows):
        if not isinstance(row, dict) or row.get("item") != stop["item"]:
            break
        if row.get("status") not in ("arrived", "collided", "lost", "refused", "rejected", "failed", "cancelled"):
            break
        if "centre" in row and row["centre"] != stop["centre"]:
            break
        if row["status"] == "arrived" or "end_truth" in row:
            pose = row.get("end_truth")
            if not isinstance(pose, list) or len(pose) != 3 or not all(
                    type(v) in (float, int) and math.isfinite(v) for v in pose):
                break
        reports.append(row)
    return reports


def complete(stops, result):
    return result.exists() and len(read_reports(stops, result)) == len(stops)


def stop_group(process):
    """The launch process can exit before its children. Signal its whole session's group."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        time.sleep(2)
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def drive_room(stops_file, output, count):
    stem = stops_file.name.removesuffix("_stops.json")
    folder = stops_file.parent
    start = (folder / f"{stem}_start.txt").read_text().split()
    env = dict(os.environ, SIM_WORLD=f"{folder.name}/{stem}.sdf")
    log = folder / f"{stem}.log"
    with log.open("wb") as stream:
        sim = subprocess.Popen(["bash", "run_sim.sh", *start], cwd=SIM, env=env,
                               stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            for _ in range(60):
                if sim.poll() is not None:
                    raise RuntimeError("simulation exited during startup")
                if log.read_bytes().count(b"Managed nodes are active") >= 3:
                    break
                time.sleep(1)
            else:
                raise RuntimeError("simulation did not become ready in 60 seconds")
            driver = subprocess.Popen(
                [sys.executable, "recall_trip.py", "--route", stops_file,
                 "--obstacles", folder / f"{stem}_obstacles.json", "--timeout", str(TRIP_TIMEOUT_S),
                 "--json", output, "--started", output.with_suffix(".started")],
                cwd=SIM, start_new_session=True)
            try:
                # 60 s to connect, then the trip budgets plus time for cancellation, settling and shutdown.
                return driver.wait(timeout=60 + count * TRIP_TIMEOUT_S + 30)
            finally:
                stop_group(driver)
        finally:
            stop_group(sim)


def run(args):
    folder = SIM / "build" / args.scene
    failed = False
    routes = sorted(folder.glob("drive_*_stops.json"))
    if not routes:
        print(f"No prepared rooms in {folder}", file=sys.stderr)
        return 2
    for stops_file in routes:
        stops = json.loads(stops_file.read_text(encoding="utf-8"))
        result = stops_file.with_name(stops_file.name.replace("_stops.json", "_result.json"))
        if not stops or complete(stops, result):
            continue
        pending = result.with_suffix(".tmp")
        started = pending.with_suffix(".started")
        print(f"== {stops_file.name}", flush=True)
        for attempt in range(2):
            try:
                pending.unlink(missing_ok=True)
                started.unlink(missing_ok=True)
                code = drive_room(stops_file, pending, len(stops))
                # Exit 1 means a completed route with at least one unsuccessful trip.
                if code not in (0, 1):
                    raise RuntimeError(f"trip process exited {code}")
                if not complete(stops, pending):
                    raise RuntimeError("incomplete trip reports")
                pending.replace(result)
                break
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                if attempt == 0 and not started.exists() and not read_reports(stops, pending):
                    print(f"{stops_file.name}: {error}, retrying with a fresh simulation", file=sys.stderr, flush=True)
                    continue
                print(f"{stops_file.name}: room failed to run: {error}", file=sys.stderr, flush=True)
                failed = True
                break
            finally:
                pending.unlink(missing_ok=True)
                started.unlink(missing_ok=True)
    return 2 if failed else 0


def score(args):
    folder = SIM / "build" / args.scene
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    trips = []
    for stops_file in sorted(folder.glob("drive_*_stops.json")):
        layout = int(stops_file.name.removeprefix("drive_").removesuffix("_stops.json"))
        true = next(s for s in plan["placements"] if s["layout"] == layout and s["room"] == "cluttered")["true"]
        result = folder / f"drive_{layout:02d}_result.json"
        stops = json.loads(stops_file.read_text(encoding="utf-8"))
        done = read_reports(stops, result)
        for index, stop in enumerate(stops):
            trip = done[index] if index < len(done) else {"item": stop["item"], "status": "no result"}
            good = False
            if "end_truth" in trip and stop["item"] in true:
                distance, bearing = item_error(trip["end_truth"], true[stop["item"]][:2])
                good = trip["status"] == "arrived" and near_item(distance, bearing)
                trip["true_distance_m"] = round(distance, 2)
                trip["true_bearing_deg"] = round(bearing, 1)
            trip["correct"] = good
            trips.append({**trip, "layout": layout})
            print(f"room {layout:2} {stop['item']:9} {trip['status']:10} {'ok ' if good else 'NO '} "
                  f"{trip.get('true_distance_m', '-')} m from it, closest {trip.get('closest_approach_m', '-')} m {trip.get('reason', '')}")
    print(f"{sum(t['correct'] for t in trips)}/{len(trips)} correct; "
          f"arrived in the wrong place: {sum(t['status'] == 'arrived' and not t['correct'] for t in trips)}; "
          f"contact: {sum(t['status'] == 'collided' for t in trips)}; "
          f"no result: {sum(t['status'] == 'no result' for t in trips)}")
    if args.out:
        args.out.write_text(json.dumps(trips, indent=1) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("prepare", "run", "score"))
    parser.add_argument("--scene", default="newrooms")
    parser.add_argument("--json", type=Path, help="prepare: the benchmark's answers")
    parser.add_argument("--rooms", type=int, default=8)
    parser.add_argument("--out", type=Path, help="score: write the trips here")
    args = parser.parse_args()
    if args.step == "prepare" and (args.json is None or args.rooms < 1):
        parser.error("prepare requires --json and a positive room count")
    if args.step == "run":
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.default_int_handler)
        return run(args)
    return {"prepare": prepare, "score": score}[args.step](args)


if __name__ == "__main__":
    sys.exit(main())
