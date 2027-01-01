import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest


ROVER = Path(__file__).resolve().parents[1]
EXAMPLE = ROVER.parent / "Project-Alzheimer" / "config" / "room.example.json"


@pytest.fixture
def generated(tmp_path):
    output = tmp_path / "world"
    result = subprocess.run(
        [sys.executable, ROVER / "sim/generate_world.py", "--out", output],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert set(result.stdout.splitlines()) == {
        str(output / name) for name in ("room.sdf", "room_map.pgm", "room_map.yaml",
                                        "room_scan_map.pgm", "room_scan_map.yaml")
    }
    return output


def read_pgm(path):
    with path.open("rb") as pgm:
        assert pgm.readline().strip() == b"P5"
        width, height = map(int, pgm.readline().split())
        assert pgm.readline().strip() == b"255"
        return np.frombuffer(pgm.read(), dtype=np.uint8).reshape(height, width)


def cell(pixels, x, y, resolution=0.05, origin=-0.1):
    """Map value at a world point, with PGM row 0 at the map's top (max Y)."""
    column = int((x - origin) // resolution)
    row = pixels.shape[0] - 1 - int((y - origin) // resolution)
    return pixels[row, column]


def test_scan_map_shows_what_the_lidar_sees(generated):
    """AMCL must match scans against the 12 cm scan plane: table legs, not table tops."""
    scan = read_pgm(generated / "room_scan_map.pgm")
    keepout = read_pgm(generated / "room_map.pgm")
    assert scan.shape == keepout.shape
    # Coffee table x 0.6-1.8, y 2.6-3.6: a leg centre 5 cm in from the corner.
    assert cell(scan, 0.65, 2.65) == 0
    # Under the table top the lidar sees floor; the keepout mask still forbids it.
    assert cell(scan, 1.2, 3.1) == 254
    assert cell(keepout, 1.2, 3.1) == 0
    # Solid furniture (sideboard, counter) and walls are the same in both maps.
    for x, y in ((0.25, 2.2), (4.3, 0.4), (-0.05, 2.0)):
        assert cell(scan, x, y) == 0 and cell(keepout, x, y) == 0
    # Free floor at the demo's start position.
    assert cell(scan, 3.2, 2.4) == 254
    metadata = (generated / "room_scan_map.yaml").read_text()
    assert "image: room_scan_map.pgm" in metadata and "origin: [-0.1, -0.1, 0.0]" in metadata


def test_world_and_walls(generated):
    root = ET.parse(generated / "room.sdf").getroot()
    assert root.tag == "sdf" and root.get("version") == "1.9"
    world = root.find("world")
    assert world.get("name") == "recall_room"
    assert float(world.findtext("physics/max_step_size")) == 0.004
    assert float(world.findtext("physics/real_time_factor")) == 1
    plugins = {p.get("name"): p for p in world.findall("plugin")}
    for system in ("Physics", "UserCommands", "SceneBroadcaster", "Sensors", "Contact"):
        assert f"gz::sim::systems::{system}" in plugins
    assert plugins["gz::sim::systems::Sensors"].findtext("render_engine") == "ogre2"
    assert world.find("light[@type='directional']") is not None

    config = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    room = config["room"]
    width, depth, height = room["width_m"], room["depth_m"], room["height_m"]
    furniture = {s["name"] for s in config["surfaces"] if s["name"] != "floor"}
    walls = {"wall_west", "wall_east", "wall_south", "wall_north"}
    models = {m.get("name"): m for m in world.findall("model")}
    assert set(models) == furniture | walls | {"ground_plane"}
    assert len(models) == len(world.findall("model"))
    for model in models.values():
        assert model.findtext("static") == "true"
        for link in model.findall("link"):
            assert link.find("collision/geometry") is not None
            assert link.find("visual/geometry") is not None
    ground = models["ground_plane"].findtext("link/collision/geometry/plane/size")
    assert list(map(float, ground.split())) == [width, depth]
    for name, x, y, thickness_axis in (
        ("wall_west", -0.05, depth / 2, 0),
        ("wall_east", width + 0.05, depth / 2, 0),
        ("wall_south", width / 2, -0.05, 1),
        ("wall_north", width / 2, depth + 0.05, 1),
    ):
        centre, size = collision_box(models[name].find("link"))
        assert centre == pytest.approx((x, y, height / 2))
        assert size[thickness_axis] == pytest.approx(0.1)
        assert size[2] == pytest.approx(height)


def collision_box(link):
    pose = list(map(float, link.findtext("pose").split()))
    size = list(map(float, link.findtext("collision/geometry/box/size").split()))
    assert link.findtext("visual/geometry/box/size") == link.findtext("collision/geometry/box/size")
    return pose[:3], size


def test_furniture_geometry(generated):
    world = ET.parse(generated / "room.sdf").find("world")
    config = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    for surface in config["surfaces"]:
        name = surface["name"]
        if name == "floor":
            continue
        links = world.findall(f"model[@name='{name}']/link")
        (x0, x1), (y0, y1) = surface["x_bounds"], surface["y_bounds"]
        height = surface["height_m"]
        table = "table" in name
        assert len(links) == (5 if table else 1)
        centre, size = collision_box(links[0])
        assert centre[:2] == pytest.approx(((x0 + x1) / 2, (y0 + y1) / 2))
        assert size == pytest.approx((x1 - x0, y1 - y0, 0.03 if table else height))
        assert centre[2] + size[2] / 2 == pytest.approx(height, abs=0.001)
        assert centre[2] - size[2] / 2 == pytest.approx(height - 0.03 if table else 0)
        corners = []
        for leg in links[1:]:
            position, dimensions = collision_box(leg)
            assert dimensions == pytest.approx((0.05, 0.05, height - 0.03))
            assert position[2] == pytest.approx((height - 0.03) / 2)
            corners.append(position[:2])
        if table:
            expected = [(x, y) for x in (x0 + 0.05, x1 - 0.05)
                        for y in (y0 + 0.05, y1 - 0.05)]
            np.testing.assert_allclose(sorted(corners), expected)


def test_nav2_map(generated):
    config = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    room = config["room"]
    with (generated / "room_map.pgm").open("rb") as pgm:
        assert pgm.readline().strip() == b"P5"
        width, height = map(int, pgm.readline().split())
        assert width == round((room["width_m"] + 0.2) / 0.05)
        assert height == round((room["depth_m"] + 0.2) / 0.05)
        assert pgm.readline().strip() == b"255"
        pixels = np.frombuffer(pgm.read(), dtype=np.uint8).reshape(height, width)
    metadata = dict(line.split(": ", 1) for line in (generated / "room_map.yaml").read_text().splitlines())
    assert metadata.pop("mode") == "trinary"
    assert metadata.pop("image") == "room_map.pgm"
    assert {k: json.loads(v) for k, v in metadata.items()} == {
        "resolution": 0.05, "origin": [-0.1, -0.1, 0.0], "negate": 0,
        "occupied_thresh": 0.65, "free_thresh": 0.25,
    }

    def at(x, y):
        column = int((x + 0.1) / 0.05)
        row = height - 1 - int((y + 0.1) / 0.05)
        return pixels[row, column]

    assert at(1.2, 3.1) == 0
    assert at(3.2, 2.4) == 254
    assert np.all(pixels[[0, 1, -2, -1], :] == 0)
    assert np.all(pixels[:, [0, 1, -2, -1]] == 0)

    # Convert each pixel centre back to world coordinates, starting at max Y.
    x = (np.arange(width) + 0.5) * 0.05 - 0.1
    y = (height - np.arange(height) - 0.5) * 0.05 - 0.1
    free = ((x >= 0) & (x < room["width_m"])) & ((y >= 0) & (y < room["depth_m"]))[:, None]
    for surface in config["surfaces"]:
        if surface["name"] != "floor":
            (x0, x1), (y0, y1) = surface["x_bounds"], surface["y_bounds"]
            free &= ~(((x0 <= x) & (x < x1)) & ((y0 <= y) & (y < y1))[:, None])
    np.testing.assert_array_equal(pixels, np.where(free, 254, 0))
