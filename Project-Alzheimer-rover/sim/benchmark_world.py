"""Random layouts for benchmark.py: the same item positions in a tidy and a cluttered room.

    python benchmark_world.py [--layouts 20]
    CAMERA_SCENE=benchmark bash run_cameras.sh      # ROS 2 / WSL
    python benchmark.py

Every layout leaves one item out, so that "I don't know" is sometimes the right
answer. The cluttered room adds ten scanned objects and a standing person.
"""
import argparse
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np

import big_world
from big_world import FOV_DEG, HEIGHT, ITEMS, SIM, WIDTH, fetch
from camera_world import add_camera, furnish, text
from generate_world import DEFAULT_ROOM, build_world
from perception.config import RoomConfig
from perception.geometry.camera import CameraIntrinsics

QUESTIONS = ("backpack", "suitcase", "chair", "hat", "laptop")
GOOGLE = "GoogleResearch"
# None of these is one of the five items; the lunch box and speaker are there to confuse.
CLUTTER = {
    "lunchbox": (GOOGLE, "Olive_Kids_Birdie_Lunch_Box", "table", 0.1, 0.14),
    "clock": (GOOGLE, "Crosley_Alarm_Clock_Vintage_Metal", "table", 0.08, 0.10),
    "keyboard": (GOOGLE, "Kanex_MultiSync_Wireless_Keyboard", "table", 0.02, 0.20),
    "pencilcase": (GOOGLE, "Big_Dot_Aqua_Pencil_Case", "table", 0.04, 0.12),
    "speaker": (GOOGLE, "Logitech_Ultimate_Ears_Boom_Wireless_Speaker_Night_Black", "table", 0.09, 0.08),
    "mouse": (GOOGLE, "Razer_Abyssus_Ambidextrous_Gaming_Mouse", "table", 0.02, 0.10),
    "figure": (GOOGLE, "Android_Lego", "table", 0.05, 0.08),
    "toybox": (GOOGLE, "LEGO_Bricks_More_Creative_Suitcase", "floor", 0.15, 0.24),
    "shoe": (GOOGLE, "Timberland_Mens_Classic_2Eye_Boat_Shoe", "floor", 0.045, 0.16),
    "glove": (GOOGLE, "DPC_Thinsulate_Isolate_Gloves_Brown", "floor", 0.03, 0.16),
    "person": ("OpenRobotics", "MaleVisitorOnPhone", "floor", 0.9, 0.32),
}
AWAY = [0.0, 0.0, -4.0, 0.0]


def mesh_middle(folder, name):
    """Middle of a model's footprint in its own frame: some are not centred on their origin."""
    mesh = next(p for p in (folder / name).rglob("*.obj") if "_Col" not in p.name)
    with open(mesh, errors="ignore") as lines:
        points = np.array([line.split()[1:3] for line in lines if line.startswith("v ")], float)
    return (points.min(0) + points.max(0)) / 2


def spot(rng, room, furniture, kind, need, taken):
    for _ in range(20000):
        if kind == "floor":
            z, x, y = 0.0, rng.uniform(need, room["width_m"] - need), rng.uniform(need, room["depth_m"] - need)
            if any(math.hypot(max(s["x_bounds"][0] - x, 0, x - s["x_bounds"][1]),
                              max(s["y_bounds"][0] - y, 0, y - s["y_bounds"][1])) < need for s in furniture):
                continue
        else:
            s = furniture[rng.integers(len(furniture))]
            z, edge = s["height_m"], min(need, 0.22)
            x, y = (rng.uniform(lo + edge, hi - edge) for lo, hi in (s["x_bounds"], s["y_bounds"]))
        if all(math.hypot(x - a, y - b) >= need + other for a, b, other in taken):
            taken.append((x, y, need))
            return [float(x), float(y), float(z), float(rng.uniform(-math.pi, math.pi))]
    raise RuntimeError(f"no space left on the {kind}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layouts", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100, help="not one used while choosing search words")
    parser.add_argument("--out", type=Path, default=SIM / "build" / "benchmark")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    big_world.ITEMS.update(CLUTTER)  # so that fetch() knows them

    raw = json.loads(DEFAULT_ROOM.read_text(encoding="utf-8"))
    furniture = [s for s in raw["surfaces"] if s["name"] != "floor"]
    config = RoomConfig.load(DEFAULT_ROOM)
    for name, camera in config.cameras.items():
        config.cameras[name] = replace(camera, intrinsics=CameraIntrinsics.from_fov(WIDTH, HEIGHT, FOV_DEG))
    config.save(args.out / "room.json")

    tree = build_world(raw["room"], furniture)
    world = tree.getroot().find("world")
    text(world.find("scene"), "ambient", (0.6, 0.6, 0.6, 1))
    furnish(world, raw["room"])
    for name, camera in config.cameras.items():
        add_camera(world, name, camera)
    for name in [*QUESTIONS, *CLUTTER]:
        uri = fetch(args.out, name)
        model = ET.SubElement(world, "model", name=name)
        text(model, "static", "true")
        text(model, "pose", (0, 0, -4, 0, 0, 0))
        visual = ET.SubElement(ET.SubElement(model, "link", name="link"), "visual", name="visual")
        text(ET.SubElement(ET.SubElement(visual, "geometry"), "mesh"), "uri", uri)
    ET.indent(tree)
    tree.write(args.out / "cameras.sdf", encoding="utf-8", xml_declaration=True)

    middle = {name: mesh_middle(args.out, name) for name in QUESTIONS}
    rng, plan = np.random.default_rng(args.seed), []
    for layout in range(args.layouts):
        missing = QUESTIONS[layout % len(QUESTIONS)]
        taken, items, true = [], {}, {}
        for name in QUESTIONS:
            _, _, where, half, need = ITEMS[name]
            kind = where if where != "any" else ("floor" if layout % 2 else "table")
            pose = spot(rng, raw["room"], furniture, kind, need, taken)
            if name == missing:
                items[name] = AWAY
                continue
            items[name] = pose
            c, s, (mx, my) = math.cos(pose[3]), math.sin(pose[3]), middle[name]
            true[name] = [pose[0] + c * mx - s * my, pose[1] + s * mx + c * my, pose[2] + half]
        clutter = {n: spot(rng, raw["room"], furniture, where, need, taken)
                   for n, (_, _, where, _, need) in CLUTTER.items()}
        for room_kind, extra in (("tidy", {n: AWAY for n in CLUTTER}), ("cluttered", clutter)):
            plan.append({"layout": layout, "room": room_kind, "missing": missing, "true": true, "move": {**items, **extra}})
    (args.out / "plan.json").write_text(json.dumps(
        {"width": WIDTH, "seed": args.seed, "cameras": list(config.cameras), "placements": plan}, indent=2), encoding="utf-8")
    print(f"{len(plan)} scenes in {args.out}")


if __name__ == "__main__":
    main()
