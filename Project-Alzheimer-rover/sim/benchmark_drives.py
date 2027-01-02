"""Drive a sample of the benchmark's answers in Gazebo.

    python benchmark_drives.py prepare --scene newrooms --json ../results/benchmark_new_rooms.json
    bash run_drives.sh newrooms                       # ROS 2 / WSL
    python benchmark_drives.py score --scene newrooms --guard on --camera on --out build/drives_on_camera_on.json

Takes the first cluttered rooms and every item the system gave a place for.
The items, clutter and person are solid and are not on the robot's map.
Each answer gets a fresh simulation from the same random free spot in its room.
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
from copy import deepcopy
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM.parent))
from rover import Mission, MissionConfig, Room, StandoffPolicy  # noqa: E402
from rover.world import Furniture  # noqa: E402
from rover.drive_checks import ObjectGaps, body_gap, box_clearance, item_error, near_item, person_points  # noqa: E402

START_CLEARANCE = 0.25
TRIP_TIMEOUT_S = 150
BODY_HEIGHT_M = 0.15
GRID_M = 0.01


def sample_floor(triangles):
    """Clip at the roof, then bisect the longest projected edge until all are under 1 cm."""
    low = triangles[:, :, 2] <= BODY_HEIGHT_M
    pieces = [triangles[low.all(axis=1), :, :2]]
    for triangle in triangles[low.any(axis=1) & ~low.all(axis=1)]:
        a, b, c = triangle[np.argsort(triangle[:, 2])]
        ac = a + (c - a) * ((BODY_HEIGHT_M - a[2]) / (c[2] - a[2]))
        if b[2] > BODY_HEIGHT_M:
            ab = a + (b - a) * ((BODY_HEIGHT_M - a[2]) / (b[2] - a[2]))
            pieces.append(np.array([[a, ab, ac]])[:, :, :2])
        else:
            bc = b + (c - b) * ((BODY_HEIGHT_M - b[2]) / (c[2] - b[2]))
            pieces.append(np.array([[a, b, ac], [b, bc, ac]])[:, :, :2])

    triangles = np.concatenate(pieces)
    samples = []
    while len(triangles):
        edges = triangles - np.roll(triangles, -1, axis=1)
        lengths = np.linalg.norm(edges, axis=2)
        split = lengths.max(axis=1) >= GRID_M
        samples.append(triangles[~split].reshape(-1, 2))
        first = lengths[split].argmax(axis=1)
        order = (first[:, None] + np.arange(3)) % 3
        a, b, c = triangles[split][np.arange(len(first))[:, None], order].transpose(1, 0, 2)
        middle = (a + b) / 2
        triangles = np.stack((a, middle, c, middle, b, c), axis=1).reshape(-1, 3, 2)
    return np.concatenate(samples) if samples else np.empty((0, 2))


def world_points(samples, x, y, yaw):
    """Keep the surface sample nearest each world grid point."""
    c, s = math.cos(yaw), math.sin(yaw)
    xy = samples @ [[c, s], [-s, c]] + [x, y]
    grid = np.rint(xy / GRID_M)
    order = np.argsort(np.sum((xy - grid * GRID_M) ** 2, axis=1))
    _, first = np.unique(grid[order], axis=0, return_index=True)
    return xy[order[first]]


def mesh_geometry(folder, visual):
    """Read the actual visual OBJ in link coordinates, including its scale and pose."""
    mesh = visual.find("geometry/mesh")
    path = folder / mesh.findtext("uri")
    if "_Col" in path.name:
        raise ValueError(f"expected visual mesh, got {path}")
    vertices, faces = [], []
    with path.open(errors="ignore") as lines:
        for line in lines:
            parts = line.partition("#")[0].split()
            if parts and parts[0] == "v":
                vertices.append(parts[1:4])
            elif parts and parts[0] == "f":
                indices = [int(v.split("/")[0]) for v in parts[1:]]
                indices = [i - 1 if i > 0 else len(vertices) + i for i in indices]
                faces.extend((indices[0], a, b) for a, b in zip(indices[1:], indices[2:]))
    points = np.array(vertices, dtype=float) * np.fromstring(mesh.findtext("scale", "1 1 1"), sep=" ")
    pose = np.fromstring(visual.findtext("pose", "0 0 0 0 0 0"), sep=" ")
    for axis, angle in enumerate(pose[3:]):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        c, s = math.cos(angle), math.sin(angle)
        points[:, [i, j]] = points[:, [i, j]] @ [[c, s], [-s, c]]
    points += pose[:3]
    return points.min(0), points.max(0), points[np.asarray(faces, dtype=int).reshape(-1, 3)]


def sample_edge(start, end):
    # Include the midpoint and leave room for rounding at exact centimetre multiples.
    steps = 2 * math.ceil(math.dist(start, end) / (2 * GRID_M)) + 2
    return np.linspace(start, end, steps + 1).tolist()


def room_obstacles(room, furniture):
    from generate_world import furniture_boxes, wall_boxes

    for name, (x, y, _), (dx, dy, height) in wall_boxes(room):
        # Clip to the room to keep only the inner face, including its endpoints.
        start = (max(0, x - dx / 2), max(0, y - dy / 2))
        end = (min(room["width_m"], x + dx / 2), min(room["depth_m"], y + dy / 2))
        yield dict(name=name, kind="wall", height_m=height, points=sample_edge(start, end))
    for surface in furniture:
        for _, (x, y, z), (dx, dy, dz) in furniture_boxes(surface):
            if z - dz / 2 > BODY_HEIGHT_M:
                continue
            x0, x1 = x - dx / 2, x + dx / 2
            y0, y1 = y - dy / 2, y + dy / 2
            corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            points = []
            for i, corner in enumerate(corners):
                points.extend(sample_edge(corners[i - 1], corner)[:-1])
            yield dict(name=surface["name"], kind="furniture", height_m=surface["height_m"], points=points)


def walk_line(grid, path, start, goal, outlines=()):
    """Try the path midpoint first, then nearby points and oblique crossings."""
    if len(path) < 2:
        return None
    points = np.array([grid.centre(cell) for cell in path])
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distances = np.r_[0, lengths.cumsum()]
    total = distances[-1]
    candidates = [total / 2, *distances[(distances >= total / 4) & (distances <= 3 * total / 4)]]
    candidates.sort(key=lambda d: abs(d - total / 2))
    room = grid.room
    samples = np.asarray(outlines).reshape(-1, 2)
    offsets = np.arange(121) / 100
    turns = [0] + [sign * degrees for degrees in range(5, 46, 5) for sign in (1, -1)]
    for distance in candidates:
        i = np.searchsorted(distances, distance) - 1
        direction = (points[i + 1] - points[i]) / lengths[i]
        crossing = points[i] + (distance - distances[i]) * direction
        nearby = samples - crossing
        nearby = nearby[np.linalg.norm(nearby, axis=1) < offsets[-1] + 0.30]
        dx, dy = nearby.T
        heading = math.atan2(direction[1], direction[0]) + math.pi / 2
        for turn in turns:
            angle = heading + math.radians(turn)
            c, s = math.cos(angle), math.sin(angle)
            ray = offsets[:, None] * [c, s]
            # Find where the line enters each sample's clearance disc, even
            # when the entire intersection lies between two 1 cm steps.
            half_width_sq = 0.30 ** 2 - (dx * s - dy * c) ** 2
            hits = half_width_sq > 0
            along = (dx * c + dy * s)[hits]
            half_width = np.sqrt(half_width_sq[hits])
            ends = []
            for side in (-1, 1):
                line = crossing + side * ray
                x, y = line.T
                clear = np.minimum.reduce([x, y, room.width_m - x, room.depth_m - y]) >= 0.30
                ahead = side * along + half_width > 0
                if ahead.any():
                    clear &= offsets < (side * along - half_width)[ahead].min()
                for piece in room.furniture:
                    # At 1 cm spacing the squared distance to a rectangle can dip
                    # by at most (0.005 m)^2 below the smaller adjacent sample.
                    clear &= piece.distance(x, y) ** 2 >= 0.30 ** 2 + 0.005 ** 2
                valid = np.logical_and.accumulate(clear) & (offsets >= 0.5)
                for point in (start, goal):
                    valid &= np.linalg.norm(line - point, axis=1) >= 0.7
                if not valid.any():
                    break
                ends.append(line[np.flatnonzero(valid)[-1]].tolist())
            if len(ends) == 2:
                return *ends, crossing.tolist()
    return None


def write_walk(tree, prefix, walk):
    world = deepcopy(tree)
    person = world.find("world/model[@name='person']")
    a, b = walk["a"], walk["b"]
    yaw = math.atan2(b[1] - a[1], b[0] - a[0])
    person.find("pose").text = f"{a[0]} {a[1]} 0 0 0 {yaw}"
    static = person.find("static")
    if static is None:
        static = ET.SubElement(person, "static")
    static.text = "false"
    link = person.find("link")
    link.remove(link.find("collision"))
    ET.SubElement(link, "gravity").text = "false"
    # Approximate a 70 kg upright body about the link origin.
    link.append(ET.fromstring("""<inertial><mass>70</mass><inertia>
        <ixx>20</ixx><iyy>20</iyy><izz>3</izz>
    </inertia></inertial>"""))
    person.append(ET.fromstring("""<plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">
        <topic>/person/cmd_vel</topic>
    </plugin>"""))
    person.append(ET.fromstring("""<plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
        <odom_frame>world</odom_frame><robot_base_frame>person</robot_base_frame>
        <odom_topic>/person/odom</odom_topic><tf_topic>/person/odom_tf</tf_topic>
        <odom_publish_frequency>30</odom_publish_frequency><dimensions>2</dimensions>
    </plugin>"""))
    ET.indent(world)
    world.write(f"{prefix}_walk.sdf", encoding="utf-8", xml_declaration=True)
    Path(f"{prefix}_walk.json").write_text(json.dumps(walk, indent=1), encoding="utf-8")


def prepare_walk(tree, prefix, room, stop, start, person, speed, outlines):
    if person is None:
        print(prefix.name, "walk skipped: no standing person")
        return
    policy = StandoffPolicy(min_standoff_m=stop["standoff"]) if "standoff" in stop else StandoffPolicy()
    area = dict(item_id=stop["item"], centre_xy=stop["centre"], radius_m=0.20,
                surface_name=stop["surface"], age_seconds=0.0, surface_assumed=False)
    planned = Mission(room, MissionConfig(standoff=policy)).plan(area, start, with_path=True)
    if not isinstance(planned, tuple):
        print(prefix.name, "walk skipped:", planned.reason)
        return
    goal, path, grid = planned
    line = walk_line(grid, path, start, goal.xy, outlines)
    if line is None:
        print(prefix.name, "walk skipped: no clear crossing along the middle half of the path")
        return
    a, b, crossing = line
    write_walk(tree, prefix, dict(a=a, b=b, crossing=crossing, speed_mps=speed, crossings=4,
                                  pause_s=1.0, trigger_m=0.8, start=start, goal=goal.xy,
                                  person_origin=person))


def prepare(args):
    from demo import FLOOR_STANDOFF_M
    from benchmark_world import CLUTTER, QUESTIONS, spot
    from big_world import ITEMS
    from generate_world import LIDAR_HEIGHT_M

    need = {**{n: ITEMS[n][4] for n in QUESTIONS}, **{n: CLUTTER[n][4] for n in CLUTTER}}
    folder = SIM / "build" / args.scene
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    raw = json.loads((folder / "room.json").read_text(encoding="utf-8"))
    furniture = [s for s in raw["surfaces"] if s["name"] != "floor"]
    fixed = list(room_obstacles(raw["room"], furniture))
    dimensions = raw["room"]
    room = Room(dimensions.get("name", args.scene), dimensions["width_m"], dimensions["depth_m"],
                tuple(Furniture(s["name"], tuple(s["x_bounds"]), tuple(s["y_bounds"])) for s in furniture))
    benchmark = json.loads(args.json.read_text(encoding="utf-8"))
    if benchmark.get("seed", plan["seed"]) != plan["seed"]:
        raise ValueError("benchmark and plan have different seeds")
    answers = benchmark["questions"]
    rng = np.random.default_rng(plan["seed"])
    meshes, samples = {}, {}
    scenes = [s for s in plan["placements"] if s["room"] == "cluttered"][:args.first + args.rooms]
    for old in folder.glob("drive_*"):
        if re.fullmatch(r"drive_\d+(?:_\d+)?(?:_(?:on|off)(?:_camera_(?:on|off)(?:_noyield)?)?)?"
                        r"(?:\.sdf|\.log|_start\.txt|_(?:stops|obstacles|contacts)\.json"
                        r"|_walk\.(?:json|sdf)|(?:_walk)?_result\.(?:json|log|tmp|started))", old.name) and old.is_file():
            old.unlink()
    # Draw skipped starts too, so a split run uses the same seeded starts.
    for index, scene in enumerate(scenes):
        layout = scene["layout"]
        stops = [{"item": a["item"], "surface": a.get("surface"), "centre": a["sent_to"],
                  **({"standoff": FLOOR_STANDOFF_M} if a.get("surface") == "floor" else {})}
                 for a in answers if a["layout"] == layout and a["room"] == "cluttered"
                 and a["quality"] == "clear" and a["sent_to"] is not None]
        tree = ET.parse(folder / "cameras.sdf")
        world = tree.getroot().find("world")
        obstacles, footprints, taken = [], [], []
        person = None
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
            link = model.find("link")
            visual = link.find("visual")
            collision = ET.SubElement(link, "collision", name="collision")
            for tag in ("pose", "geometry"):
                if visual.find(tag) is not None:
                    collision.append(deepcopy(visual.find(tag)))
            if name not in meshes:
                meshes[name] = mesh_geometry(folder, visual)
            low, high, triangles = meshes[name]
            middle, size = (low + high) / 2, high - low
            c, s = math.cos(yaw), math.sin(yaw)
            # Preserve the original rejection draws. These bounds are only for
            # choosing starts, with the reachable mesh checked separately below.
            if name == "person":
                footprints.append([x, y, 0.25, 0.25, yaw])
            else:
                footprints.append([x + c * middle[0] - s * middle[1], y + s * middle[0] + c * middle[1],
                                   size[0] / 2, size[1] / 2, yaw])
            if z == 0:
                if name == "person":
                    person = [x, y, yaw]
                if name not in samples:
                    samples[name] = sample_floor(triangles)
                xy = world_points(samples[name], x, y, yaw)
                obstacles.append(dict(name=name, height_m=float(size[2]), points=xy.tolist()))
                taken.append((x, y, need[name]))
        gaps = ObjectGaps(obstacles)
        for _ in range(20000):
            start = spot(rng, raw["room"], furniture, "floor", START_CLEARANCE, taken.copy())
            gaps.reset((start[0], start[1], start[3]))
            if gaps.centre >= START_CLEARANCE and box_clearance(*start[:2], footprints) >= START_CLEARANCE:
                break
        else:
            raise RuntimeError(f"no free start in layout {layout}")
        if index < args.first:
            continue
        outlines = [point for obj in obstacles if obj["name"] != "person" and obj["height_m"] > LIDAR_HEIGHT_M
                    for point in obj["points"]]
        obstacles.extend(fixed)
        stem = folder / f"drive_{layout:02d}"
        ET.indent(tree)
        tree.write(f"{stem}.sdf", encoding="utf-8", xml_declaration=True)
        for number, stop in enumerate(stops, 1):
            prefix = Path(f"{stem}_{number:02d}")
            Path(f"{prefix}_stops.json").write_text(json.dumps([stop], indent=1), encoding="utf-8")
            prepare_walk(tree, prefix, room, stop, start[:2], person, getattr(args, "walk_speed", 0.6), outlines)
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


def walk_prefix(route):
    return route.with_name(route.name.replace("_stops.json", "_walk"))


def trip_files(folder, guard, camera="on", walk="off", yield_mode="on"):
    for route in sorted(folder.glob("drive_*_stops.json")):
        match = re.fullmatch(r"(drive_\d+)_\d+_stops\.json", route.name)
        if match:
            if walk == "on" and not all(walk_prefix(route).with_suffix(ext).is_file() for ext in (".json", ".sdf")):
                continue
            suffix = "_noyield" if yield_mode == "off" else ""
            if walk == "on":
                suffix += "_walk"
            result = route.with_name(route.name.replace("_stops.json", f"_{guard}_camera_{camera}{suffix}_result.json"))
            yield route, match[1], result


def drive_room(stops_file, output, guard, camera, walk="off", yield_mode="on"):
    stem = stops_file.name.rsplit("_", 2)[0]
    folder = stops_file.parent
    start = (folder / f"{stem}_start.txt").read_text().split()
    world = walk_prefix(stops_file).name if walk == "on" else stem
    env = dict(os.environ, SIM_WORLD=f"{folder.name}/{world}.sdf")
    walk_args = ["walk:=true"] if walk == "on" else []
    driver_args = ["--walk", walk_prefix(stops_file).with_suffix(".json")] if walk == "on" else []
    log = output.with_suffix(".log")
    setting = "guard:=true" if guard == "on" else "guard:=false"
    camera_setting = "floor_camera:=true" if camera == "on" else "floor_camera:=false"
    yield_setting = "yield:=true" if yield_mode == "on" else "yield:=false"
    with log.open("wb") as stream:
        sim = subprocess.Popen(["bash", "run_sim.sh", *start, setting, camera_setting, yield_setting, *walk_args],
                               cwd=SIM, env=env,
                               stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            for _ in range(120):
                if sim.poll() is not None:
                    raise RuntimeError("simulation exited during startup")
                if log.read_bytes().count(b"Managed nodes are active") >= 3:
                    break
                time.sleep(1)
            else:
                raise RuntimeError("simulation did not become ready in 120 seconds")
            driver = subprocess.Popen(
                [sys.executable, "recall_trip.py", "--route", stops_file,
                 "--camera", camera, *driver_args,
                 "--obstacles", folder / f"{stem}_obstacles.json", "--timeout", str(TRIP_TIMEOUT_S),
                 "--json", output, "--started", output.with_suffix(".started")],
                cwd=SIM, start_new_session=True)
            try:
                # 60 s to connect, 30 s for steady TF and lidar, then the trip and cleanup.
                return driver.wait(timeout=60 + 30 + TRIP_TIMEOUT_S + 30)
            finally:
                stop_group(driver)
        finally:
            stop_group(sim)


def run(args):
    folder = SIM / "build" / args.scene
    failed = False
    walk = getattr(args, "walk", "off")
    yield_mode = getattr(args, "yield_mode", "on")
    routes = list(trip_files(folder, args.guard, args.camera, walk, yield_mode))
    if not routes:
        if walk == "on":
            print(f"No walking trips in {folder}")
            return 0
        print(f"No prepared trips in {folder}", file=sys.stderr)
        return 2
    for stops_file, _, result in routes:
        stops = json.loads(stops_file.read_text(encoding="utf-8"))
        if len(stops) != 1:
            print(f"{stops_file.name}: expected one stop", file=sys.stderr)
            failed = True
            continue
        if complete(stops, result):
            continue
        pending = result.with_suffix(".tmp")
        started = pending.with_suffix(".started")
        print(f"== {stops_file.name}", flush=True)
        for attempt in range(2):
            try:
                pending.unlink(missing_ok=True)
                started.unlink(missing_ok=True)
                code = drive_room(stops_file, pending, args.guard, args.camera, walk, yield_mode)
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
                print(f"{stops_file.name}: trip failed to run: {error}", file=sys.stderr, flush=True)
                failed = True
                break
            finally:
                pending.unlink(missing_ok=True)
                started.unlink(missing_ok=True)
    return 2 if failed else 0


def nearest_at_end(folder, stem, pose, person_origin=None, person_pose=None, *, person_contact=None):
    obstacles = json.loads((folder / f"{stem}_obstacles.json").read_text(encoding="utf-8"))

    def gap(obj):
        if person_contact is not None and (obj["name"] == "person") != person_contact:
            return math.inf
        if not obj["points"]:
            return math.inf
        points = np.asarray(obj["points"])
        if obj["name"] == "person" and person_origin is not None:
            points = person_points(points, person_origin, person_pose)
        dx, dy = (points - pose[:2]).T
        return body_gap(dx, dy, pose[2])

    return min(obstacles, key=gap)


def score(args):
    from generate_world import LIDAR_HEIGHT_M

    folder = SIM / "build" / args.scene
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    truth = {s["layout"]: s["true"] for s in plan["placements"] if s["room"] == "cluttered"}
    trips, low = [], []
    walk = getattr(args, "walk", "off")
    for stops_file, stem, result in trip_files(folder, args.guard, args.camera, walk, getattr(args, "yield_mode", "on")):
        layout = int(stem.removeprefix("drive_"))
        stops = json.loads(stops_file.read_text(encoding="utf-8"))
        stop, = stops
        done = read_reports(stops, result)
        trip = done[0] if done else {"item": stop["item"], "status": "no result"}
        good = False
        if "end_truth" in trip and stop["item"] in truth[layout]:
            distance, bearing = item_error(trip["end_truth"], truth[layout][stop["item"]][:2])
            good = trip["status"] == "arrived" and near_item(distance, bearing)
            trip["true_distance_m"] = round(distance, 2)
            trip["true_bearing_deg"] = round(bearing, 1)
        trip["correct"] = good
        contact = ""
        pose = trip.get("end_truth")
        if pose is None and trip.get("moved") is False:
            start = (folder / f"{stem}_start.txt").read_text().split()
            pose = [float(arg.split(":=")[1]) for arg in start]
        if pose is not None:
            origin = None
            if walk == "on":
                origin = json.loads(walk_prefix(stops_file).with_suffix(".json").read_text())["person_origin"]
            nearest = nearest_at_end(folder, stem, pose, origin, trip.get("person_end_truth"))
            name, height = nearest["name"], nearest["height_m"]
            trip["nearest_name"], trip["nearest_height_m"] = name, height
            contact = f" near {name} ({height:.3f} m high)"
            if trip["status"] == "collided":
                if walk == "on" and "person_collision" in trip and (name == "person") != trip["person_collision"]:
                    hit = nearest_at_end(folder, stem, pose, origin, trip["person_end_truth"],
                                         person_contact=trip["person_collision"])
                    name, height = hit["name"], hit["height_m"]
                    contact = f" hit {name} ({height:.3f} m high)"
                trip["contact_name"], trip["contact_height_m"] = name, height
                if height < LIDAR_HEIGHT_M:
                    low.append(f"room {layout:2} {stop['item']}{contact}")
        elif trip["status"] == "collided":
            contact = " (end pose unavailable)"
        trips.append({**trip, "layout": layout})
        print(f"room {layout:2} {stop['item']:9} {trip['status']:10} {'ok ' if good else 'NO '} "
              f"{trip.get('true_distance_m', '-')} m from it, closest {trip.get('closest_approach_m', '-')} m "
              f"{trip.get('reason', '')}{contact}")
    print(f"Below lidar ({LIDAR_HEIGHT_M} m): {len(low)} contacts")
    for line in low:
        print(line)
    person = min((t["closest_person_gap_m"] for t in trips if t.get("closest_person_gap_m") is not None),
                 default=None)
    print("Smallest gap to the person:", f"{person:.3g} m" if person is not None else "unavailable")
    if walk == "on":
        print("Person contacts with a moving robot:", sum(t.get("person_collision", False) for t in trips))
        print("Person walked into a waiting robot:", sum(t.get("person_walked_into_robot", False) for t in trips))
        moving = min((t["closest_person_gap_moving_m"] for t in trips
                      if t.get("closest_person_gap_moving_m") is not None), default=None)
        print("Smallest gap while moving:", f"{moving:.3g} m" if moving is not None else "unavailable")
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
    parser.add_argument("--first", type=int, default=0, help="prepare: skip this many cluttered rooms")
    parser.add_argument("--guard", choices=("on", "off"), default="on", help="run and score: proximity guard")
    parser.add_argument("--camera", choices=("on", "off"), default="on", help="run and score: floor camera")
    parser.add_argument("--walk", choices=("on", "off"), default="off", help="run and score: walking person")
    parser.add_argument("--yield", dest="yield_mode", choices=("on", "off"), default="on", help="run and score: yielding")
    parser.add_argument("--walk-speed", type=float, default=0.6, help="prepare: walking speed in m/s")
    parser.add_argument("--rooms", type=int, default=8)
    parser.add_argument("--out", type=Path, help="score: write the trips here")
    args = parser.parse_args()
    if not math.isfinite(args.walk_speed) or args.walk_speed <= 0:
        parser.error("--walk-speed must be finite and positive")
    if args.step == "prepare" and (args.json is None or args.rooms < 1 or args.first < 0):
        parser.error("prepare requires --json and a positive room count and nonnegative --first")
    if args.step == "run":
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.default_int_handler)
        return run(args)
    return {"prepare": prepare, "score": score}[args.step](args)


if __name__ == "__main__":
    sys.exit(main())
