import math
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from rover.floor_obstacles import MEMORY_S, FloorObstacles
from sim.floor_scan import FloorScans
from sim.make_nav2_params import configure


POSE = (0, 0, 0)
MOUNT = (0.11, 0, 0.13, math.pi / 6)
F = 80 / math.tan(math.radians(73.8 / 2))
K = (F, F, 79.5, 59.5)


def image(box=False):
    # Intersect optical rays with the floor and a 10 cm square box.
    v, u = np.indices((120, 160))
    down = (v - K[3]) / F
    forward = math.cos(MOUNT[3]) - down * math.sin(MOUNT[3])
    drop = math.sin(MOUNT[3]) + down * math.cos(MOUNT[3])
    depth = np.divide(0.13, drop, out=np.full_like(drop, np.inf), where=drop > 0)
    if box:
        front = (0.45 - MOUNT[0]) / forward
        top = 0.08 / np.maximum(drop, 1e-9)
        hit = np.maximum(front, top)
        inside = (hit * forward <= 0.55 - MOUNT[0]) & (abs((u - K[2]) * hit / F) <= 0.05)
        depth = np.where(inside, np.minimum(hit, depth), depth)
    return np.where((depth >= 0.2) & (depth <= 4), depth, np.nan)


@pytest.fixture
def memory():
    return FloorObstacles()


def test_box_and_memory_in_odometry(memory):
    assert memory.observe(image(True), K, MOUNT, (1, 2, math.pi / 2), 1)
    scan = memory.scan((1, 2, math.pi / 2), 1)
    assert len(scan) == 360
    assert scan[180] == pytest.approx(0.45, abs=0.02)
    assert np.isposinf(scan[0])
    close = (1, 2.30, math.pi / 2)
    memory.observe(image(), K, MOUNT, close, 2)
    assert memory.scan(close, 2)[180] == pytest.approx(0.15, abs=0.02)
    turned = (1, 2.30, -math.pi / 2)
    memory.observe(image(), K, MOUNT, turned, 3)
    assert memory.scan(turned, 3)[0] == pytest.approx(0.15, abs=0.02)
    assert MEMORY_S == 120.0
    assert np.isfinite(memory.scan(turned, 1 + MEMORY_S - 0.01)[0])
    assert np.isposinf(memory.scan(turned, 1 + MEMORY_S)).all()


def test_noise_and_single_pixel(memory):
    floor = image()
    for seed in range(10):
        noisy = floor + np.random.default_rng(seed).normal(0, 0.01, floor.shape)
        assert memory.observe(noisy, K, MOUNT, POSE, seed)
        assert np.isposinf(memory.scan(POSE, seed)).all()
    floor[47, 80] = 0.25  # A single return about 3 cm above the floor.
    memory.observe(floor, K, MOUNT, POSE, 10)
    assert np.isposinf(memory.scan(POSE, 10)).all()


def test_clear_only_with_floor_evidence(memory):
    memory.observe(image(True), K, MOUNT, POSE, 0)
    before = memory.scan(POSE, 0)
    for invalid in (np.nan, np.inf, -np.inf, 0, -1, 0.1, 5):
        assert not memory.observe(np.full((120, 160), invalid), K, MOUNT, POSE, 1)
        np.testing.assert_array_equal(memory.scan(POSE, 1), before)
    memory.observe(image(), K, MOUNT, POSE, 2)
    assert np.isposinf(memory.scan(POSE, 2)).all()


def test_bare_floor_clears_long_remembered_obstacle_immediately(memory):
    memory.observe(image(True), K, MOUNT, POSE, 0)
    now = MEMORY_S - 1
    assert np.isfinite(memory.scan(POSE, now)[180])
    memory.observe(image(), K, MOUNT, POSE, now)
    assert np.isposinf(memory.scan(POSE, now)).all()


def test_sparse_floor_and_mixed_returns_cannot_clear(memory):
    memory.observe(image(True), K, MOUNT, POSE, 0)
    before = memory.scan(POSE, 0)
    floor = image()
    sparse = np.full_like(floor, np.nan)
    sparse[44, 80] = floor[44, 80]
    memory.observe(sparse, K, MOUNT, POSE, 1)
    np.testing.assert_array_equal(memory.scan(POSE, 1), before)
    # The box's front face and the floor both project into the centre cell.
    floor[30, 80] = image(True)[30, 80]
    memory.observe(floor, K, MOUNT, POSE, 2)
    assert memory.scan(POSE, 2)[180] == before[180]


def test_camera_off_and_independent_layers():
    params = {}
    for name in ("local_costmap", "global_costmap"):
        params[name] = {name: {"ros__parameters": {
            "plugins": ["obstacle_layer", "inflation_layer"],
            "obstacle_layer": {"scan": {"topic": "/scan"}}}}}
    off = configure(deepcopy(params), POSE, floor_camera=False)
    on = configure(deepcopy(params), POSE)
    assert on["amcl"] == off["amcl"]
    assert on["amcl"]["ros__parameters"]["scan_topic"] == "scan"
    for name in params:
        section = on[name][name]["ros__parameters"]
        assert section["plugins"].pop(-2) == "floor_layer"
        layer = section.pop("floor_layer")
        assert layer["plugin"] == "nav2_costmap_2d::ObstacleLayer"
        source = layer[layer["observation_sources"]]
        assert source["topic"] == "/floor_scan"
        assert source["clearing"] and source["marking"] and source["inf_is_valid"]
    assert off == on


def test_mount_outside_chassis():
    root = ET.parse(Path(__file__).resolve().parents[1] / "sim/models/mentorpi/model.sdf")
    sensor = root.find(".//sensor[@type='depth_camera']")
    x, y, z, roll, pitch, yaw = map(float, sensor.findtext("pose").split())
    assert x > 0.105
    assert (x, y, z, pitch) == pytest.approx(MOUNT)
    assert roll == yaw == 0
    assert sensor.findtext("camera/image/width") == "160"
    assert sensor.findtext("camera/image/height") == "120"


def test_nearest_odometry_and_camera_silence():
    scans = FloorScans(MOUNT)
    scans.odom(0.96, POSE)
    scans.depth(1, image(True), K)
    scans.odom(1.01, (0.1, 0, 0))
    assert scans.scan(1.1)[180] == pytest.approx(0.45, abs=0.02)
    scans.odom(1.5, (0.4, 0, 0))
    assert scans.scan(1.5)[180] == pytest.approx(0.15, abs=0.02)
    scans.depth(1.5, np.full((120, 160), np.nan), K)
    assert scans.scan(1.99) is not None
    assert scans.scan(2) is None


def test_camera_makes_the_robot_face_where_it_drives():
    params = {"controller_server": {"ros__parameters": {
        "FollowPath": {"plugin": "nav2_mppi_controller::MPPIController"}}}}

    def follow(camera):
        return configure(deepcopy(params), POSE, camera)["controller_server"]["ros__parameters"]["FollowPath"]

    assert follow(True)["motion_model"] == "DiffDrive"
    assert follow(True)["plugin"].endswith("RotationShimController")
    assert follow(True)["primary_controller"] == "nav2_mppi_controller::MPPIController"
    assert follow(True)["vy_max"] == 0 and follow(True)["vx_min"] >= -0.05
    assert follow(False)["motion_model"] == "Omni" and follow(False)["vy_max"] > 0
