"""One world for the full demo: room, large items, ceiling cameras, space for the robot.

Writes build/big/demo.sdf and the true item positions, which are used only to
score the demo. Floor items are solid and are not on the robot's map: Nav2 has
to notice them with the lidar. No shoes: at 9 cm they sit below the 12 cm
lidar, so the robot would not see them.
"""
import json
import math
import xml.etree.ElementTree as ET

from big_world import FOV_DEG, HEIGHT, ITEMS, SIM, WIDTH, fetch
from camera_world import add_camera, furnish, text
from generate_world import DEFAULT_ROOM, build_world
from perception.config import RoomConfig
from perception.geometry.camera import CameraIntrinsics
from dataclasses import replace

OUT = SIM / "build" / "big"
# x, y, height of the surface, heading; and the size of the solid box.
LAYOUT = {
    "backpack": ((4.40, 3.30, 0.0, -2.4), (0.36, 0.37, 0.44)),
    "suitcase": ((2.40, 3.62, 0.0, 1.5), (0.29, 0.47, 0.75)),
    "chair": ((4.35, 1.55, 0.0, 2.2), (0.60, 0.60, 1.10)),
    "hat": ((0.25, 2.50, 0.80, 0.4), None),
    "laptop": ((2.00, 1.30, 0.75, -0.6), None),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = json.loads(DEFAULT_ROOM.read_text(encoding="utf-8"))
    config = RoomConfig.load(DEFAULT_ROOM)
    for name, camera in config.cameras.items():
        config.cameras[name] = replace(camera, intrinsics=CameraIntrinsics.from_fov(WIDTH, HEIGHT, FOV_DEG))
    config.save(OUT / "room.json")

    tree = build_world(raw["room"], [s for s in raw["surfaces"] if s["name"] != "floor"])
    world = tree.getroot().find("world")
    text(world.find("scene"), "ambient", (0.6, 0.6, 0.6, 1))
    furnish(world, raw["room"])
    for name, camera in config.cameras.items():
        add_camera(world, name, camera)
    truth = {}
    for name, ((x, y, z, yaw), solid) in LAYOUT.items():
        model = ET.SubElement(world, "model", name=name)
        text(model, "static", "true")
        text(model, "pose", (x, y, z, 0, 0, yaw))
        link = ET.SubElement(model, "link", name="link")
        uri = fetch(OUT, name)
        visual = ET.SubElement(link, "visual", name="visual")
        text(ET.SubElement(ET.SubElement(visual, "geometry"), "mesh"), "uri", uri)
        # The chair's mesh is not centred on its origin.
        middle_y = 0.10 if name == "chair" else 0.0
        if solid:
            collision = ET.SubElement(link, "collision", name="collision")
            text(collision, "pose", (0, middle_y, solid[2] / 2, 0, 0, 0))
            text(ET.SubElement(ET.SubElement(collision, "geometry"), "box"), "size", solid)
        truth[name] = [x - math.sin(yaw) * middle_y, y + math.cos(yaw) * middle_y, z + ITEMS[name][3]]
    ET.indent(tree)
    tree.write(OUT / "demo.sdf", encoding="utf-8", xml_declaration=True)
    (OUT / "demo_truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    print(OUT / "demo.sdf")


if __name__ == "__main__":
    main()
