"""The Recall room with large, easy items, seen by the cameras on the purchase list.

A chair, laptop, backpack, suitcase, hat and a pair of shoes: scans and models
from Gazebo Fuel (CC BY 4.0 and CC0), downloaded into build/big/ on first use.
The image matches the Dahua IPC-HDW2441T-S with its 2.8 mm lens: 2688 x 1520,
95 degrees across. (95 degrees is a retailer's figure; its lens distortion is
not modelled.)

    python big_world.py [--scenes 12]
    CAMERA_SCENE=big bash run_cameras.sh
"""
import argparse
import io
import json
import math
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM))

from camera_world import add_camera, furnish, text  # noqa: E402  (also puts perception on the path)
from generate_world import DEFAULT_ROOM, build_world  # noqa: E402
from perception.config import RoomConfig  # noqa: E402
from perception.geometry.camera import CameraIntrinsics  # noqa: E402

WIDTH, HEIGHT, FOV_DEG = 2688, 1520, 95.0
FUEL = "https://fuel.gazebosim.org/1.0/{}/models/{}/tip/{}.zip"
# name: (owner, model, where it goes, half its height, floor space it needs)
ITEMS = {
    "chair": ("codyh426", "OfficeChairGrey", "floor", 0.57, 0.42),
    "suitcase": ("OpenRobotics", "Suitcase1", "floor", 0.385, 0.30),
    "backpack": ("GoogleResearch", "Jansport_School_Backpack_Blue_Streak", "any", 0.22, 0.26),
    "shoes": ("GoogleResearch", "Timberland_Mens_Classic_2Eye_Boat_Shoe", "floor", 0.045, 0.20),
    "laptop": ("GoogleResearch", "Travel_Mate_P_series_Notebook", "table", 0.10, 0.25),
    "hat": ("GoogleResearch", "DPC_tropical_Trends_Hat", "table", 0.086, 0.24),
}


def fetch(folder, name):
    owner, model = ITEMS[name][:2]
    target = folder / name
    if not (target / "model.sdf").exists():
        quoted = urllib.parse.quote(model)
        request = urllib.request.Request(FUEL.format(owner, quoted, quoted), headers={"User-Agent": "sim-setup"})
        with urllib.request.urlopen(request, timeout=90) as response:
            bundle = zipfile.ZipFile(io.BytesIO(response.read()))
        for entry in bundle.namelist():  # never write outside the target folder
            if not (target / entry).resolve().is_relative_to(target.resolve()):
                raise ValueError(f"unsafe path in {name}: {entry}")
        bundle.extractall(target)
    mesh = next(p for p in target.rglob("*.obj") if "_Col" not in p.name)
    # Google's scans keep the texture apart from the mesh that names it.
    for picture in target.rglob("texture.png"):
        beside = mesh.parent / picture.name
        if not beside.exists():
            beside.write_bytes(picture.read_bytes())
    return mesh.relative_to(folder).as_posix()


def scenes(room, furniture, count, seed):
    rng = np.random.default_rng(seed)

    def spot(kind, need, taken):
        for _ in range(5000):
            if kind == "floor":
                z = 0.0
                x, y = rng.uniform(need, room["width_m"] - need), rng.uniform(need, room["depth_m"] - need)
                if any(math.hypot(max(s["x_bounds"][0] - x, 0, x - s["x_bounds"][1]),
                                  max(s["y_bounds"][0] - y, 0, y - s["y_bounds"][1])) < need for s in furniture):
                    continue
            else:
                s = furniture[rng.integers(len(furniture))]
                z, edge = s["height_m"], min(need, 0.22)
                x, y = (rng.uniform(lo + edge, hi - edge) for lo, hi in (s["x_bounds"], s["y_bounds"]))
            if all(math.hypot(x - a, y - b) >= need + other for a, b, other in taken):
                taken.append((x, y, need))
                return [float(x), float(y), z, float(rng.uniform(-math.pi, math.pi))]
        raise RuntimeError("no space left")

    result = []
    for index in range(count):
        taken, move, true = [], {}, {}
        for name, (_, _, where, middle, need) in ITEMS.items():
            kind = where if where != "any" else ("floor" if index % 2 else "table")
            pose = spot(kind, need, taken)
            true[name] = {"point": [pose[0], pose[1], pose[2] + middle], "on": kind}
            if name == "shoes":  # two shoes side by side, their middle at the true point
                dx, dy = 0.065 * math.cos(pose[3]), 0.065 * math.sin(pose[3])
                move["shoes"] = [pose[0] - dx, pose[1] - dy, *pose[2:]]
                move["shoes_other"] = [pose[0] + dx, pose[1] + dy, *pose[2:]]
            else:
                move[name] = pose
        result.append({"move": move, "true": true})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=SIM / "build" / "big")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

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
    for name in [*ITEMS, "shoes_other"]:
        uri = fetch(args.out, name.removesuffix("_other"))
        model = ET.SubElement(world, "model", name=name)
        text(model, "static", "true")
        text(model, "pose", (0, 0, -3, 0, 0, 0))
        visual = ET.SubElement(ET.SubElement(model, "link", name="link"), "visual", name="visual")
        text(ET.SubElement(ET.SubElement(visual, "geometry"), "mesh"), "uri", uri)
    ET.indent(tree)
    tree.write(args.out / "cameras.sdf", encoding="utf-8", xml_declaration=True)
    plan = {"width": WIDTH, "seed": args.seed, "cameras": list(config.cameras),
            "placements": scenes(raw["room"], furniture, args.scenes, args.seed)}
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
