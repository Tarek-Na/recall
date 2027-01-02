"""Generate a Gazebo world and Nav2 map in the room's metre-based world frame."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


SIM_DIR = Path(__file__).resolve().parent
DEFAULT_ROOM = SIM_DIR.parents[1] / "Project-Alzheimer/config/room.example.json"
WALL = 0.1
RESOLUTION = 0.05
TOP_THICKNESS = 0.03
LEG_SIZE = 0.05
LEG_INSET = 0.05
LIDAR_HEIGHT_M = 0.12  # models/mentorpi/model.sdf


def static_model(world, name):
    model = ET.SubElement(world, "model", name=name)
    ET.SubElement(model, "static").text = "true"
    return model


def add_link(model, name, centre, size, shape="box"):
    # Models sit at the world origin, so link poses use room coordinates.
    link = ET.SubElement(model, "link", name=name)
    ET.SubElement(link, "pose").text = " ".join(f"{v:g}" for v in centre) + " 0 0 0"
    for kind in ("collision", "visual"):
        element = ET.SubElement(link, kind, name=kind)
        geometry = ET.SubElement(element, "geometry")
        primitive = ET.SubElement(geometry, shape)
        if shape == "plane":
            ET.SubElement(primitive, "normal").text = "0 0 1"
        ET.SubElement(primitive, "size").text = " ".join(f"{v:g}" for v in size)


def add_furniture(world, surface):
    model = static_model(world, surface["name"])
    for link in furniture_boxes(surface):
        add_link(model, *link)


def furniture_boxes(surface):
    name = surface["name"]
    x0, x1 = surface["x_bounds"]
    y0, y1 = surface["y_bounds"]
    height = surface["height_m"]
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    width, depth = x1 - x0, y1 - y0
    if "table" not in name.lower():
        yield "body", (x, y, height / 2), (width, depth, height)
        return

    yield "top", (x, y, height - TOP_THICKNESS / 2), (width, depth, TOP_THICKNESS)
    leg_height = height - TOP_THICKNESS
    for i, leg_x in enumerate((x0 + LEG_INSET, x1 - LEG_INSET)):
        for j, leg_y in enumerate((y0 + LEG_INSET, y1 - LEG_INSET)):
            yield f"leg_{i}_{j}", (leg_x, leg_y, leg_height / 2), (LEG_SIZE, LEG_SIZE, leg_height)


def wall_boxes(room):
    width, depth, height = room["width_m"], room["depth_m"], room["height_m"]
    # Extend the north and south walls to close the four outer corners.
    for name, x, y, dx, dy in (
        ("wall_west", -WALL / 2, depth / 2, WALL, depth),
        ("wall_east", width + WALL / 2, depth / 2, WALL, depth),
        ("wall_south", width / 2, -WALL / 2, width + 2 * WALL, WALL),
        ("wall_north", width / 2, depth + WALL / 2, width + 2 * WALL, WALL),
    ):
        yield name, (x, y, height / 2), (dx, dy, height)


def build_world(room, furniture):
    sdf = ET.Element("sdf", version="1.9")
    world = ET.SubElement(sdf, "world", name="recall_room")
    physics = ET.SubElement(world, "physics", name="default", type="ignored")
    # 4 ms: ample for a velocity-controlled robot at 0.2 m/s, and a quarter of
    # the default physics load on a laptop that also runs Nav2.
    ET.SubElement(physics, "max_step_size").text = "0.004"
    ET.SubElement(physics, "real_time_factor").text = "1"
    for system, filename in (
        ("Physics", "physics"),
        ("UserCommands", "user-commands"),
        ("SceneBroadcaster", "scene-broadcaster"),
        ("Sensors", "sensors"),
        ("Contact", "contact"),
    ):
        plugin = ET.SubElement(world, "plugin", name=f"gz::sim::systems::{system}",
                               filename=f"gz-sim-{filename}-system")
        if system == "Sensors":
            ET.SubElement(plugin, "render_engine").text = "ogre2"

    sun = ET.SubElement(world, "light", name="sun", type="directional")
    ET.SubElement(sun, "pose").text = "0 0 10 0 0 0"
    ET.SubElement(sun, "direction").text = "-0.5 0.1 -0.9"
    ET.SubElement(sun, "diffuse").text = "0.8 0.8 0.8 1"
    # Shadows cost rendering time on integrated graphics and no sensor uses them.
    ET.SubElement(sun, "cast_shadows").text = "false"
    scene = ET.SubElement(world, "scene")
    ET.SubElement(scene, "shadows").text = "false"

    width, depth = room["width_m"], room["depth_m"]
    ground = static_model(world, "ground_plane")
    add_link(ground, "floor", (width / 2, depth / 2, 0), (width, depth), "plane")
    for name, centre, size in wall_boxes(room):
        add_link(static_model(world, name), "wall", centre, size)
    for surface in furniture:
        add_furniture(world, surface)
    ET.indent(sdf)
    return ET.ElementTree(sdf)


def footprints_at(surface, lidar_height_m):
    """Rectangles a horizontal scan at ``lidar_height_m`` meets, or the whole footprint if None."""
    x0, x1 = surface["x_bounds"]
    y0, y1 = surface["y_bounds"]
    under_top = surface["height_m"] - TOP_THICKNESS
    if lidar_height_m is None or "table" not in surface["name"].lower() or lidar_height_m >= under_top:
        return [(x0, x1, y0, y1)]
    half = LEG_SIZE / 2
    return [(lx - half, lx + half, ly - half, ly + half)
            for lx in (x0 + LEG_INSET, x1 - LEG_INSET)
            for ly in (y0 + LEG_INSET, y1 - LEG_INSET)]


def build_map(room, furniture, *, lidar_height_m=None):
    """Occupancy PGM. With ``lidar_height_m``, what the lidar sees (table legs, not tops):
    the localization map. Without, every furniture footprint: the keepout mask."""
    columns = round((room["width_m"] + 2 * WALL) / RESOLUTION)
    rows = round((room["depth_m"] + 2 * WALL) / RESOLUTION)
    border = round(WALL / RESOLUTION)
    pixels = np.zeros((rows, columns), dtype=np.uint8)
    pixels[border:-border, border:-border] = 254

    # Cell centres in world coordinates. PGM starts at the north edge.
    x = (np.arange(columns) + 0.5) * RESOLUTION - WALL
    y = (np.arange(rows)[::-1] + 0.5) * RESOLUTION - WALL
    for surface in furniture:
        # Footprints mark cells whose centre lies inside. Scan obstacles mark
        # every cell they overlap, so a 5 cm leg is never lost between centres.
        grow = 0.0 if lidar_height_m is None else RESOLUTION / 2
        for x0, x1, y0, y1 in footprints_at(surface, lidar_height_m):
            within_x = (x0 - grow <= x) & (x < x1 + grow)
            within_y = (y0 - grow <= y) & (y < y1 + grow)
            pixels[np.ix_(within_y, within_x)] = 0
    return f"P5\n{columns} {rows}\n255\n".encode("ascii") + pixels.tobytes()


def write_map(out, stem, pgm):
    pgm_path = out / f"{stem}.pgm"
    yaml_path = out / f"{stem}.yaml"
    pgm_path.write_bytes(pgm)
    yaml_path.write_text(
        f"image: {pgm_path.name}\n"
        f"resolution: {RESOLUTION}\n"
        f"origin: [{-WALL}, {-WALL}, 0.0]\n"
        "negate: 0\n"
        "occupied_thresh: 0.65\n"
        "free_thresh: 0.25\n"
        "mode: trinary\n",
        encoding="utf-8",
    )
    return pgm_path, yaml_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room", type=Path, default=DEFAULT_ROOM)
    parser.add_argument("--out", type=Path, default=SIM_DIR / "build")
    parser.add_argument("--lidar-height", type=float, default=LIDAR_HEIGHT_M,
                        help="scan plane for the localization map, metres above the floor")
    args = parser.parse_args()
    config = json.loads(args.room.read_text(encoding="utf-8"))
    room = config["room"]
    furniture = [s for s in config["surfaces"] if s["name"] != "floor"]
    world = build_world(room, furniture)

    args.out.mkdir(parents=True, exist_ok=True)
    sdf_path = args.out / "room.sdf"
    world.write(sdf_path, encoding="utf-8", xml_declaration=True)
    paths = [sdf_path]
    # room_map: furniture footprints, used as the Nav2 keepout mask.
    paths += write_map(args.out, "room_map", build_map(room, furniture))
    # room_scan_map: what the lidar can see, used by AMCL and the planner.
    paths += write_map(args.out, "room_scan_map",
                       build_map(room, furniture, lidar_height_m=args.lidar_height))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
