"""The Recall room with glasses, keys, a remote and a phone, for the AI detector.

Like camera_world.py, but nothing carries a marker: OWLv2 has to recognise the
items. Library models of these items do not exist in Gazebo Fuel, so they are
modelled here at real size. Two scanned objects act as decoys (Google Scanned
Objects, CC BY 4.0, downloaded into build/items/ on first use).

    python item_world.py [--scenes 12] [--width 3840]
    CAMERA_SCENE=items bash run_cameras.sh       # ROS 2 / WSL
    python locate_items.py
"""
import argparse
import json
import math
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM))

from camera_world import EDGE_M, add_camera, furnish, text  # noqa: E402  (also puts perception on the path)
from generate_world import DEFAULT_ROOM, build_world  # noqa: E402
from perception.config import RoomConfig  # noqa: E402
from perception.geometry.camera import CameraIntrinsics  # noqa: E402

DECOYS = {"mouse": "Razer_Abyssus_Ambidextrous_Gaming_Mouse", "magnifier": "Magnifying_Glassassrt"}
FUEL = "https://fuel.gazebosim.org/1.0/GoogleResearch/models/{}/1/{}.zip"


class Mesh:
    """A small Wavefront OBJ writer with one flat colour per part."""

    def __init__(self):
        self.vertices, self.parts, self.colours = [], [], {}

    def add(self, vertices, faces, colour, name, alpha=1.0):
        base = len(self.vertices) + 1
        self.vertices += [tuple(v) for v in np.asarray(vertices, float)]
        self.colours[name] = (colour, alpha)
        self.parts.append((name, [[base + i for i in face] for face in faces]))

    def tube(self, path, radius, colour, name, closed=False, sides=10):
        path = np.asarray(path, float)
        count = len(path)
        ahead = np.roll(path, -1, 0) - np.roll(path, 1, 0)
        if not closed:
            ahead[0], ahead[-1] = path[1] - path[0], path[-1] - path[-2]
        ahead /= np.linalg.norm(ahead, axis=1)[:, None]
        rings = []
        for point, direction in zip(path, ahead):
            hint = np.array([0, 0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0, 0])
            u = np.cross(direction, hint)
            u /= np.linalg.norm(u)
            v = np.cross(direction, u)
            angles = np.arange(sides) * math.tau / sides
            rings.append(point + radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v))
        faces = [[i * sides + j, (i + 1) % count * sides + j, (i + 1) % count * sides + (j + 1) % sides,
                  i * sides + (j + 1) % sides]
                 for i in range(count if closed else count - 1) for j in range(sides)]
        self.add(np.vstack(rings), [f[::-1] for f in faces], colour, name)

    def slab(self, outline, z0, z1, colour, name, alpha=1.0):
        """An extruded flat outline (counter-clockwise, star-shaped about its mean)."""
        outline = np.asarray(outline, float)
        n = len(outline)
        low, high = np.column_stack([outline, np.full(n, z0)]), np.column_stack([outline, np.full(n, z1)])
        centre = outline.mean(0)
        vertices = np.vstack([low, high, [[*centre, z0]], [[*centre, z1]]])
        faces = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
        faces += [[2 * n + 1, n + i, n + (i + 1) % n] for i in range(n)]
        faces += [[2 * n, (i + 1) % n, i] for i in range(n)]
        self.add(vertices, faces, colour, name, alpha)

    def save(self, path):
        with open(path.with_suffix(".mtl"), "w", encoding="ascii") as out:
            for name, (rgb, alpha) in self.colours.items():
                out.write(f"newmtl {name}\nKa {rgb[0]} {rgb[1]} {rgb[2]}\nKd {rgb[0]} {rgb[1]} {rgb[2]}\n"
                          f"Ks 0.2 0.2 0.2\nNs 40\nd {alpha}\n")
        points = np.asarray(self.vertices)
        with open(path, "w", encoding="ascii") as out:
            out.write(f"mtllib {path.with_suffix('.mtl').name}\n")
            normal = 0
            for v in points:
                out.write("v {:.6f} {:.6f} {:.6f}\n".format(*v))
            for name, faces in self.parts:
                out.write(f"o {name}\nusemtl {name}\n")
                for face in faces:
                    a, b, c = (points[i - 1] for i in face[:3])
                    n = np.cross(b - a, c - a)
                    n = n / (np.linalg.norm(n) or 1)
                    normal += 1
                    out.write("vn {:.4f} {:.4f} {:.4f}\nf ".format(*n) + " ".join(f"{i}//{normal}" for i in face) + "\n")


def rounded(length, width, radius, steps=6):
    corners = [(1, 1, 0), (-1, 1, 1), (-1, -1, 2), (1, -1, 3)]
    return [(sx * (length / 2 - radius) + radius * math.cos((q + k / steps) * math.pi / 2),
             sy * (width / 2 - radius) + radius * math.sin((q + k / steps) * math.pi / 2))
            for sx, sy, q in corners for k in range(steps + 1)]


def disc(x, y, radius, steps=24):
    return [(x + radius * math.cos(t), y + radius * math.sin(t)) for t in np.arange(steps) * math.tau / steps]


def glasses():
    """Open reading glasses standing on their rims and temple tips. About 14 x 14 x 4 cm."""
    mesh, dark = Mesh(), (0.10, 0.06, 0.05)
    turn = np.arange(36) * math.tau / 36
    for side in (-1, 1):
        ring = np.column_stack([np.full(36, 0.06), side * 0.034 + 0.026 * np.cos(turn), 0.022 + 0.020 * np.sin(turn)])
        mesh.tube(ring, 0.0022, dark, "frame", closed=True)
        # The lens: a thin tinted disc, seen from both sides.
        middle = [[0.06, side * 0.034, 0.022]]
        fan = [[36, i, (i + 1) % 36] for i in range(36)]
        mesh.add(np.vstack([ring, middle]), fan + [f[::-1] for f in fan], (0.75, 0.85, 0.9), "lens", alpha=0.3)
        mesh.tube([(0.06, side * 0.061, 0.030), (0.055, side * 0.068, 0.031), (-0.045, side * 0.068, 0.030),
                   (-0.065, side * 0.066, 0.022), (-0.080, side * 0.064, 0.003)], 0.0020, dark, "frame")
    mesh.tube([(0.06, -0.009, 0.026), (0.063, 0, 0.030), (0.06, 0.009, 0.026)], 0.0022, dark, "frame")
    return mesh


def keys():
    """Three cut keys and a leather fob on a ring. About 9 x 8 cm, lying flat."""
    mesh, steel, brass = Mesh(), (0.62, 0.63, 0.66), (0.72, 0.56, 0.24)
    turn = np.arange(40) * math.tau / 40
    mesh.tube(np.column_stack([0.015 * np.cos(turn), 0.015 * np.sin(turn), np.full(40, 0.004)]), 0.0012, steel,
              "ring", closed=True)
    blade = [(0.0, -0.0035), (0.034, -0.0035), (0.037, 0), (0.034, 0.0035), (0.030, 0.001), (0.027, 0.0035),
             (0.023, 0.0005), (0.019, 0.0035), (0.015, 0.0012), (0.011, 0.0035), (0.0, 0.0035)]
    for index, (angle, colour) in enumerate(((-0.75, brass), (-0.15, steel), (0.5, brass))):
        c, s = math.cos(angle), math.sin(angle)
        spin = lambda points: [(c * x - s * y, s * x + c * y) for x, y in points]  # noqa: E731
        z = 0.001 + 0.0022 * index
        name = "brass" if colour is brass else "steel"
        mesh.slab(spin(disc(0.025, 0, 0.0115)), z, z + 0.002, colour, name)
        mesh.slab(spin([(x + 0.034, y) for x, y in blade]), z, z + 0.002, colour, name)
    fob = [(x - 0.040, y) for x, y in rounded(0.050, 0.028, 0.010)]
    mesh.slab(fob, 0.001, 0.007, (0.45, 0.12, 0.08), "fob")
    return mesh


def remote():
    """A TV remote with a direction pad, number keys and a red power button. 17 x 4.6 x 1.9 cm."""
    mesh, grey = Mesh(), (0.75, 0.75, 0.75)
    mesh.slab(rounded(0.170, 0.046, 0.010), 0, 0.017, (0.07, 0.07, 0.08), "body")
    mesh.slab(disc(0.073, -0.013, 0.0045), 0.017, 0.019, (0.85, 0.08, 0.06), "power")
    mesh.slab(disc(0.040, 0, 0.0150), 0.017, 0.0185, (0.25, 0.25, 0.27), "pad")
    mesh.slab(disc(0.040, 0, 0.0055), 0.0185, 0.0195, grey, "button")
    for row in range(5):
        for column in (-1, 0, 1):
            mesh.slab(rounded_at(0.012 - 0.017 * row, 0.0135 * column), 0.017, 0.019, grey, "button")
    for column, colour in zip((-1.5, -0.5, 0.5, 1.5), ((.8, .1, .1), (.1, .6, .2), (.9, .8, .1), (.1, .3, .8))):
        mesh.slab(disc(-0.074, 0.0095 * column, 0.0032), 0.017, 0.019, colour, f"colour{int(column * 2) + 3}")
    return mesh


def rounded_at(x, y):
    return [(x + a, y + b) for a, b in rounded(0.0095, 0.0085, 0.002, 3)]


def phone():
    mesh = Mesh()
    mesh.slab(rounded(0.150, 0.072, 0.011), 0, 0.008, (0.04, 0.04, 0.05), "case")
    return mesh


def phone_screen():
    """A lock screen: wallpaper, clock and app icons."""
    height, width = 1200, 560
    fade = np.linspace(0, 1, height)[:, None, None]
    screen = np.broadcast_to((1 - fade) * (150, 90, 40) + fade * (90, 50, 130), (height, width, 3)).astype(np.uint8).copy()
    cv2.putText(screen, "10:42", (95, 260), cv2.FONT_HERSHEY_SIMPLEX, 4.4, (255, 255, 255), 10, cv2.LINE_AA)
    colours = [(80, 200, 80), (230, 140, 40), (60, 80, 230), (40, 200, 240), (200, 200, 200), (200, 80, 180)]
    for index in range(16):
        x, y = 40 + index % 4 * 125, 560 + index // 4 * 145
        cv2.rectangle(screen, (x, y), (x + 95, y + 95), colours[index % 6], -1, cv2.LINE_AA)
    return cv2.rotate(screen, cv2.ROTATE_90_CLOCKWISE)


ITEMS = {"glasses": (glasses, 0.020), "keys": (keys, 0.004), "remote": (remote, 0.010), "phone": (phone, 0.004)}
"""Item -> (model, height of its middle above the surface)."""


def fetch_decoy(folder, name, model):
    target = folder / name
    if not (target / "model.sdf").exists():
        archive = folder / f"{name}.zip"
        request = urllib.request.Request(FUEL.format(model, model), headers={"User-Agent": "sim-setup"})
        with urllib.request.urlopen(request, timeout=90) as response:
            archive.write_bytes(response.read())
        with zipfile.ZipFile(archive) as bundle:
            for entry in bundle.namelist():  # never write outside the target folder
                if not (target / entry).resolve().is_relative_to(target.resolve()):
                    raise ValueError(f"unsafe path in {name}: {entry}")
            bundle.extractall(target)
        archive.unlink()
    mesh = next(target.rglob("*.obj"))
    return mesh.relative_to(folder).as_posix()


def add_mesh(world, name, uri):
    model = ET.SubElement(world, "model", name=name)
    text(model, "static", "true")
    text(model, "pose", (0, 0, -2, 0, 0, 0))
    link = ET.SubElement(model, "link", name="link")
    visual = ET.SubElement(link, "visual", name="visual")
    text(ET.SubElement(ET.SubElement(visual, "geometry"), "mesh"), "uri", uri)
    return link


def scenes(surfaces, count, seed):
    """Every object on random furniture, at least 25 cm from the others on the same surface."""
    rng = np.random.default_rng(seed)
    result = []
    for index in range(count):
        move, taken = {}, []
        for offset, name in enumerate([*ITEMS, *DECOYS]):
            # Items rotate over the surfaces so each is tested equally often on each.
            surface = surfaces[(index + offset) % len(surfaces)]
            for _ in range(500):
                x, y = (float(rng.uniform(lo + EDGE_M, hi - EDGE_M))
                        for lo, hi in (surface["x_bounds"], surface["y_bounds"]))
                if all(s != surface["name"] or math.hypot(x - a, y - b) >= 0.25 for s, a, b in taken):
                    break
            else:
                raise RuntimeError("no room left on " + surface["name"])
            taken.append((surface["name"], x, y))
            move[name] = [x, y, surface["height_m"], float(rng.uniform(-math.pi, math.pi))]
        true = {n: {"surface": surfaces[(index + k) % len(surfaces)]["name"],
                    "point": [*move[n][:2], move[n][2] + ITEMS[n][1]]} for k, n in enumerate(ITEMS)}
        result.append({"move": move, "true": true})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--width", type=int, default=3840)
    parser.add_argument("--scenes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=SIM / "build" / "items")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = json.loads(DEFAULT_ROOM.read_text(encoding="utf-8"))
    furniture = [s for s in raw["surfaces"] if s["name"] != "floor"]
    config = RoomConfig.load(DEFAULT_ROOM)
    for name, camera in config.cameras.items():
        lens = CameraIntrinsics.from_fov(args.width, args.width * 9 // 16, camera.intrinsics.horizontal_fov_deg)
        config.cameras[name] = replace(camera, intrinsics=lens)
    config.save(args.out / "room.json")

    tree = build_world(raw["room"], furniture)
    world = tree.getroot().find("world")
    text(world.find("scene"), "ambient", (0.6, 0.6, 0.6, 1))
    furnish(world, raw["room"])
    for name, camera in config.cameras.items():
        add_camera(world, name, camera)
    for name, (build, _) in ITEMS.items():
        build().save(args.out / f"{name}.obj")
        link = add_mesh(world, name, f"{name}.obj")
        if name == "phone":
            cv2.imwrite(str(args.out / "screen.png"), phone_screen())
            visual = ET.SubElement(link, "visual", name="screen")
            text(visual, "pose", (0, 0, 0.0084, 0, 0, 0))
            plane = ET.SubElement(ET.SubElement(visual, "geometry"), "plane")
            text(plane, "normal", (0, 0, 1))
            text(plane, "size", (0.140, 0.065))
            material = ET.SubElement(visual, "material")
            text(material, "diffuse", (1, 1, 1, 1))
            metal = ET.SubElement(ET.SubElement(material, "pbr"), "metal")
            text(metal, "albedo_map", "screen.png")
            text(metal, "roughness", 0.4)
            text(metal, "metalness", 0.0)
    for name, model in DECOYS.items():
        add_mesh(world, name, fetch_decoy(args.out, name, model))
    ET.indent(tree)
    tree.write(args.out / "cameras.sdf", encoding="utf-8", xml_declaration=True)
    plan = {"width": args.width, "seed": args.seed, "cameras": list(config.cameras),
            "placements": scenes(furniture, args.scenes, args.seed)}
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
