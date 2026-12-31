"""The Recall room with its four ceiling cameras and a marked phone, for Gazebo.

Step 1 of 3 (see README, "Ceiling cameras"). Needs the perception package and
OpenCV, so it runs in the project's own environment, not in WSL's ROS:

    python camera_world.py [--width 2560] [--placements 24]

Writes into build/cameras/: the world, the marker texture, the room file the
cameras correspond to, and the list of phone placements.
"""
import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM.parents[1] / "Project-Alzheimer"))

from generate_world import DEFAULT_ROOM, build_world  # noqa: E402
from perception.config import RoomConfig  # noqa: E402
from perception.geometry.camera import CameraIntrinsics  # noqa: E402
from perception.simulation.marker_view import PATTERN, PHONE_MARKER_ID  # noqa: E402

PHONE_M = (0.150, 0.075, 0.008)
MARKER_M = 0.055  # black square; the pattern adds a white quiet zone around it
STICKER_M = MARKER_M * PATTERN.shape[0] / 180
EDGE_M = 0.12  # keep the phone's centre this far from a table edge


def rpy_of(rotation):
    """Fixed-axis roll, pitch, yaw of a rotation matrix, as SDF poses use."""
    return (math.atan2(rotation[2, 1], rotation[2, 2]),
            math.asin(max(-1.0, min(1.0, -rotation[2, 0]))),
            math.atan2(rotation[1, 0], rotation[0, 0]))


def sensor_pose(pose):
    """Gazebo cameras look along +X with Z up; OpenCV's along +Z with Y down."""
    right, down, forward = pose.R_world_from_cam.T
    return (*pose.camera_position_world, *rpy_of(np.column_stack([forward, -right, -down])))


def text(parent, tag, value, **attributes):
    element = ET.SubElement(parent, tag, **attributes)
    element.text = value if isinstance(value, str) else " ".join(f"{v:.9g}" for v in np.atleast_1d(value))
    return element


def add_camera(world, name, camera):
    model = ET.SubElement(world, "model", name=name)
    text(model, "static", "true")
    text(model, "pose", sensor_pose(camera.pose))
    sensor = ET.SubElement(ET.SubElement(model, "link", name="link"), "sensor", name="camera", type="camera")
    text(sensor, "topic", f"/{name}/image")
    text(sensor, "update_rate", 30.0)
    element = ET.SubElement(sensor, "camera")
    # Render only when asked: four idle cameras then cost nothing.
    text(element, "triggered", "true")
    text(element, "trigger_topic", "/cameras/trigger")
    text(element, "horizontal_fov", math.radians(camera.intrinsics.horizontal_fov_deg))
    image = ET.SubElement(element, "image")
    text(image, "width", str(camera.intrinsics.width))
    text(image, "height", str(camera.intrinsics.height))
    text(image, "format", "R8G8B8")
    text(image, "anti_aliasing", "4")
    clip = ET.SubElement(element, "clip")
    text(clip, "near", 0.05)
    text(clip, "far", 20.0)
    noise = ET.SubElement(element, "noise")
    text(noise, "type", "gaussian")
    text(noise, "mean", 0.0)
    text(noise, "stddev", 0.01)


def add_phone(world, name, texture=None):
    model = ET.SubElement(world, "model", name=name)
    text(model, "static", "true")
    text(model, "pose", (0, 0, -1, 0, 0, 0))  # out of sight until placed
    link = ET.SubElement(model, "link", name="link")
    body = ET.SubElement(link, "visual", name="body")
    text(body, "pose", (0, 0, PHONE_M[2] / 2, 0, 0, 0))
    text(ET.SubElement(ET.SubElement(body, "geometry"), "box"), "size", PHONE_M)
    material = ET.SubElement(body, "material")
    text(material, "ambient", (0.05, 0.05, 0.06, 1))
    text(material, "diffuse", (0.05, 0.05, 0.06, 1))
    if texture is None:
        return
    sticker = ET.SubElement(link, "visual", name="marker")
    text(sticker, "pose", (0, 0, PHONE_M[2] + 0.0005, 0, 0, 0))
    plane = ET.SubElement(ET.SubElement(sticker, "geometry"), "plane")
    text(plane, "normal", (0, 0, 1))
    text(plane, "size", (STICKER_M, STICKER_M))
    material = ET.SubElement(sticker, "material")
    text(material, "diffuse", (1, 1, 1, 1))
    metal = ET.SubElement(ET.SubElement(material, "pbr"), "metal")
    text(metal, "albedo_map", texture)
    text(metal, "roughness", 0.9)
    text(metal, "metalness", 0.0)


def furnish(world, room):
    """Matt colours and two ceiling lamps: the driving world's bare defaults render almost black."""
    colours = {"wall": (0.82, 0.80, 0.76), "ground": (0.45, 0.36, 0.28), "table": (0.55, 0.38, 0.24),
               "sideboard": (0.62, 0.52, 0.42), "counter": (0.70, 0.70, 0.68)}
    for model in world.findall("model"):
        rgb = next(c for key, c in colours.items() if key in model.get("name"))
        for visual in model.iter("visual"):
            material = ET.SubElement(visual, "material")
            for tag in ("ambient", "diffuse"):
                text(material, tag, (*rgb, 1))
            text(material, "specular", (0.02, 0.02, 0.02, 1))
    world.remove(world.find("light"))
    for index, share in enumerate((0.3, 0.7)):
        lamp = ET.SubElement(world, "light", name=f"lamp_{index}", type="point")
        text(lamp, "pose", (room["width_m"] * share, room["depth_m"] / 2, room["height_m"] - 0.1, 0, 0, 0))
        text(lamp, "diffuse", (0.9, 0.87, 0.8, 1))
        text(lamp, "specular", (0.05, 0.05, 0.05, 1))
        text(lamp, "intensity", 1.0)
        reach = ET.SubElement(lamp, "attenuation")
        for tag, value in (("range", 12.0), ("constant", 0.4), ("linear", 0.1), ("quadratic", 0.05)):
            text(reach, tag, value)
        text(lamp, "cast_shadows", "false")


def placements(surfaces, count, seed):
    """Random spots spread evenly over the furniture, with an unmarked phone elsewhere."""
    rng = np.random.default_rng(seed)

    def spot(surface):
        x, y = (float(rng.uniform(lo + EDGE_M, hi - EDGE_M)) for lo, hi in (surface["x_bounds"], surface["y_bounds"]))
        return [x, y, surface["height_m"], float(rng.uniform(-math.pi, math.pi))]

    result = []
    for index in range(count):
        surface, other = surfaces[index % len(surfaces)], surfaces[(index + 1) % len(surfaces)]
        phone = spot(surface)
        result.append({"surface": surface["name"], "move": {"phone": phone, "lookalike": spot(other)},
                       "true_point": [phone[0], phone[1], phone[2] + PHONE_M[2]]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--width", type=int, default=2560, help="image width; height is 9/16 of it")
    parser.add_argument("--placements", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=SIM / "build" / "cameras")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = json.loads(DEFAULT_ROOM.read_text(encoding="utf-8"))
    furniture = [s for s in raw["surfaces"] if s["name"] != "floor"]
    config = RoomConfig.load(DEFAULT_ROOM)
    # Gazebo renders an ideal pinhole, so this room file has no lens distortion.
    for name, camera in config.cameras.items():
        lens = CameraIntrinsics.from_fov(args.width, args.width * 9 // 16, camera.intrinsics.horizontal_fov_deg)
        config.cameras[name] = replace(camera, intrinsics=lens)
    config.save(args.out / "room.json")

    cv2.imwrite(str(args.out / "marker.png"), PATTERN)
    tree = build_world(raw["room"], furniture)
    world = tree.getroot().find("world")
    scene = world.find("scene")
    text(scene, "ambient", (0.6, 0.6, 0.6, 1))
    furnish(world, raw["room"])
    for name, camera in config.cameras.items():
        add_camera(world, name, camera)
    add_phone(world, "phone", "marker.png")
    add_phone(world, "lookalike")
    ET.indent(tree)
    tree.write(args.out / "cameras.sdf", encoding="utf-8", xml_declaration=True)
    plan = {"marker_id": PHONE_MARKER_ID, "marker_m": MARKER_M, "width": args.width, "seed": args.seed,
            "cameras": list(config.cameras), "placements": placements(furniture, args.placements, args.seed)}
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
