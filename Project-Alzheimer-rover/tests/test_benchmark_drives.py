import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import benchmark
import benchmark_drives as drives


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def room(tmp_path, monkeypatch):
    monkeypatch.setattr(drives, "SIM", tmp_path)
    folder = tmp_path / "build" / "fake"
    folder.mkdir(parents=True)
    args = SimpleNamespace(scene="fake", rooms=1, first=0, guard="on", camera="on",
                           json=tmp_path / "answers.json", out=tmp_path / "scores.json")
    scene = dict(layout=0, room="cluttered", true={"chair": [2, 2.5, 0.5], "hat": [4, 4, 1]},
                 move={"chair": [2, 2, 0, math.pi / 2], "hat": [4, 4, 0.8, 0],
                       "person": [1, 4, 0, 0], "laptop": [0, 0, -4, 0]})
    write(folder / "plan.json", {"seed": 100, "placements": [
        dict(scene, room="tidy"), scene, dict(scene, layout=1)]})
    write(folder / "room.json", {"room": {"width_m": 6, "depth_m": 6, "height_m": 3}, "surfaces": [
        {"name": "floor"}, {"name": "table", "height_m": 0.8, "x_bounds": [3, 5], "y_bounds": [3, 5]}]})
    models = "".join(f'<model name="{name}"><pose/><link><visual><pose>0.1 0 0 0 0 0</pose>'
                     f'<geometry><mesh><uri>{name}/mesh.obj</uri><scale>2 1 1</scale></mesh></geometry>'
                     '</visual></link></model>'
                     for name in [*scene["move"], "cam_sw"])
    (folder / "cameras.sdf").write_text(f"<sdf><world>{models}</world></sdf>")
    for name in ("chair", "hat", "person"):
        (folder / name).mkdir()
        height = 1.8 if name == "person" else 1
        (folder / name / "mesh.obj").write_text(
            f"v -0.15 -0.1 0\nv 0.55 -0.1 0\nv 0.55 0.1 0\nv -0.15 0.1 0\nv 0 0 {height}\n"
            "f 1 2 3 4\nf 1 2 5\n")
        (folder / name / "mesh_Col.obj").write_text("v 0 0 0\n")
    answer = dict(layout=0, room="cluttered", quality="clear", surface="floor", sent_to=[1, 1])
    write(args.json, {"questions": [
        dict(answer, item="chair"), dict(answer, item="laptop"), dict(answer, item="hat", surface="table"),
        dict(answer, item="backpack", sent_to=None), dict(answer, item="suitcase", room="tidy"),
        dict(answer, item="chair", quality="dim"), dict(answer, item="hat", layout=1)]})
    return folder, args


def test_walk_line_and_clearance():
    from rover.world import Furniture, Grid, Room

    table = Furniture("table", (1.5, 2.5), (2.95, 3.5))
    grid = Grid(Room("test", 4, 4, (table,)))
    path = [grid.cell((x, 2)) for x in np.linspace(1, 3, 81)]
    start, goal = grid.centre(path[0]), grid.centre(path[-1])
    a, b, crossing = drives.walk_line(grid, path, start, goal)
    assert crossing == pytest.approx(grid.centre(path[40]))
    assert a[0] == b[0] == crossing[0]
    assert sorted([math.dist(a, crossing), math.dist(b, crossing)]) == pytest.approx([0.63, 1.2], abs=0.01)
    assert min(math.dist(p, q) for p in (a, b) for q in (start, goal)) >= 0.7
    x, y = np.linspace(a, b, 1001).T
    assert table.distance(x, y).min() >= 0.30
    assert min(x.min(), y.min(), 4 - x.max(), 4 - y.max()) >= 0.30
    narrow = Grid(Room("test", 4, 0.9, ()))
    assert drives.walk_line(narrow, [(40, 18), (120, 18)], (1, 0.45), (3, 0.45)) is None


@pytest.mark.parametrize("height,blocked", [(0.08, False), (0.12, False), (0.77, True)])
def test_prepare_walk_respects_lidar_height(room, monkeypatch, capsys, height, blocked):
    from rover.world import Grid, Room

    folder, args = room
    grid = Grid(Room("test", 6, 6, ()))
    path = [grid.cell((x, 2.5)) for x in np.linspace(1, 3, 81)]
    goal = SimpleNamespace(xy=grid.centre(path[-1]))
    monkeypatch.setattr(drives.Mission, "plan", lambda *a, **kw: (goal, path, grid))
    plan = json.loads((folder / "plan.json").read_text())
    plan["placements"][1]["move"]["person"] = [2, 2.5, 0, 0]
    write(folder / "plan.json", plan)
    chair = folder / "chair" / "mesh.obj"
    chair.write_text(chair.read_text().replace("v 0 0 1", f"v 0 0 {height}"))
    drives.prepare(args)
    walk_file = folder / "drive_00_01_walk.json"
    if blocked and not walk_file.exists():
        assert "drive_00_01 walk skipped: no clear crossing" in capsys.readouterr().out
        return
    walk = json.loads(walk_file.read_text())
    if blocked:
        points = np.array(json.loads((folder / "drive_00_obstacles.json").read_text())[0]["points"])
        a, b = np.array(walk["a"]), np.array(walk["b"])
        fraction = np.clip((points - a) @ (b - a) / np.sum((b - a) ** 2), 0, 1)
        assert np.linalg.norm(points - a - fraction[:, None] * (b - a), axis=1).min() >= 0.30
    else:
        assert walk["crossing"] == pytest.approx(grid.centre(path[40]))
        assert walk["a"][0] == walk["b"][0] == walk["crossing"][0]


def test_walk_files_and_default_results(room, capsys):
    folder, args = room
    drives.prepare(args)
    before = {p.name: p.read_bytes() for p in folder.glob("drive_*") if "_walk" not in p.name}
    args.walk_speed = 0.7
    drives.prepare(args)
    assert before == {p.name: p.read_bytes() for p in folder.glob("drive_*") if "_walk" not in p.name}
    routes = list(drives.trip_files(folder, "on", "on", "on"))
    assert routes
    route, stem, result = routes[0]
    prefix = route.name.removesuffix("_stops.json")
    assert result.name == f"{prefix}_on_camera_on_walk_result.json"
    assert result != next(drives.trip_files(folder, "on", "on", "off"))[2]
    walk = json.loads((folder / f"{prefix}_walk.json").read_text())
    assert walk["speed_mps"] == 0.7
    assert (walk["crossings"], walk["pause_s"], walk["trigger_m"]) == (4, 1, 0.8)
    person = ET.parse(folder / f"{prefix}_walk.sdf").find("world/model[@name='person']")
    assert person.findtext("static") == "false"
    assert person.findtext("link/gravity") == "false"
    assert person.find("link/visual") is not None and person.find("link/collision") is None
    assert person.findtext("plugin/topic") == "/person/cmd_vel"
    assert person.findtext("plugin/odom_topic") == "/person/odom"
    assert list(map(float, person.findtext("pose").split()))[:2] == pytest.approx(walk["a"])
    for other, _, _ in routes[1:]:
        other.with_name(other.name.replace("_stops.json", "_walk.json")).unlink()
    args.walk = "on"
    write(result, [dict(item=json.loads(route.read_text())[0]["item"], status="collided",
                        end_truth=[5.5, 1, 0], person_end_truth=[5.5, 1, 0],
                        robot_speed_at_contact_mps=0.1, person_walked_into_robot=True, person_collision=True,
                        closest_person_gap_moving_m=0.001)])
    drives.score(args)
    trip, = json.loads(args.out.read_text())
    assert trip["nearest_name"] == "person"
    output = capsys.readouterr().out
    assert "moving robot: 1" in output and "waiting robot: 1" in output and "0.001 m" in output
    drives.prepare(args)
    assert not result.exists()


@pytest.mark.parametrize("setting", ["on", "off"])
def test_walk_runner_uses_only_complete_scenarios(room, monkeypatch, setting):
    folder, args = room
    drives.prepare(args)
    args.walk = "on"
    args.yield_mode = setting
    route, _, result = next(drives.trip_files(folder, "on", "on", "on", setting))
    suffix = "_noyield" if setting == "off" else ""
    assert result.name == route.name.replace("_stops.json", f"_on_camera_on{suffix}_walk_result.json")
    commands = []

    def process(command, **options):
        commands.append(command)
        if command[0] == "bash":
            assert options["env"]["SIM_WORLD"] == "fake/" + route.name.replace("_stops.json", "_walk.sdf")
            options["stdout"].write(b"Managed nodes are active\n" * 3)
            options["stdout"].flush()
        else:
            write(command[command.index("--json") + 1], [
                dict(item=json.loads(route.read_text())[0]["item"], status="failed")])
        return SimpleNamespace(poll=lambda: None, wait=lambda timeout: 1)

    monkeypatch.setattr(drives.subprocess, "Popen", process)
    monkeypatch.setattr(drives, "stop_group", lambda process: None)
    assert drives.run(args) == 0
    launch, driver = commands
    assert "walk:=true" in launch
    assert ("yield:=true" if setting == "on" else "yield:=false") in launch
    assert driver[driver.index("--walk") + 1] == folder / route.name.replace("_stops.json", "_walk.json")
    assert result.exists()
    drives.score(args)
    assert json.loads(args.out.read_text())[0]["status"] == "failed"
    assert not list(folder.glob("*_on_camera_on_result.json"))
    (folder / route.name.replace("_stops.json", "_walk.sdf")).unlink()
    assert drives.run(args) == 0
    assert len(commands) == 2


def test_camera_results_are_separate_and_cleaned(room):
    folder, args = room
    drives.prepare(args)
    names = set()
    for guard in ("on", "off"):
        for camera in ("on", "off"):
            for setting in ("on", "off"):
                result = next(drives.trip_files(folder, guard, camera, "off", setting))[2]
                names.add(result.name)
                for suffix in (".json", ".log", ".tmp", ".started"):
                    result.with_suffix(suffix).touch()
    assert len(names) == 8
    assert "drive_00_01_on_camera_off_noyield_result.json" in names
    assert "drive_00_01_on_result.json" not in names
    assert "drive_00_01_off_result.json" not in names
    drives.prepare(args)
    assert not list(folder.glob("drive_*_result.*"))


def test_prepare(room):
    folder, args = room
    (folder / "drive_00_notes.txt").write_text("keep")
    drives.prepare(args)
    assert (folder / "drive_00_notes.txt").read_text() == "keep"
    assert not (folder / "drive_01.sdf").exists()
    stops = []
    for i in range(1, 4):
        route = json.loads((folder / f"drive_00_{i:02d}_stops.json").read_text())
        assert len(route) == 1
        stops.extend(route)
    assert [s["item"] for s in stops] == ["chair", "laptop", "hat"]
    assert stops[0]["standoff"] == 0.55 and "standoff" not in stops[2]
    world = ET.parse(folder / "drive_00.sdf").getroot().find("world")
    assert {m.get("name") for m in world} == {"chair", "hat", "person"}
    for model in world:
        visual, collision = model.find("link/visual"), model.find("link/collision")
        assert collision.findtext("pose") == visual.findtext("pose")
        for tag in ("uri", "scale"):
            assert collision.findtext(f"geometry/mesh/{tag}") == visual.findtext(f"geometry/mesh/{tag}")
    chair = world.find("model[@name='chair']")
    assert list(map(float, chair.findtext("pose").split())) == pytest.approx([2, 2, 0, 0, 0, math.pi / 2])
    obstacles = json.loads((folder / "drive_00_obstacles.json").read_text())
    assert [o["name"] for o in obstacles if "kind" not in o] == ["chair", "person"]
    assert [o["kind"] for o in obstacles[2:]] == ["wall"] * 4 + ["furniture"] * 4
    assert not (folder / "drive_00_contacts.json").exists()
    for obj in obstacles[2:]:
        outline = np.array(obj["points"])
        assert np.linalg.norm(np.diff(outline, axis=0), axis=1).max() < 0.01
    points = np.array(obstacles[0]["points"])
    assert points.min(0) == pytest.approx([1.9, 1.8], abs=0.01)
    assert points.max(0) == pytest.approx([2.1, 3.2], abs=0.01)
    assert len(np.unique(np.rint(points / 0.01), axis=0)) == len(points)


@pytest.mark.parametrize("pose,contact,expected_gap,nearest", [
    ((3.02, 4, 0), False, 0.84, "person"),
    ((3.05, 3.05, 0), True, 0, "table"),
    ((4 - math.hypot(0.105, 0.085), 1.5, math.atan2(0.085, 0.105)), True, 0, "cabinet"),
    ((0.115, 1, 0), True, 0.01, "wall_west"),
])
def test_contact_with_reachable_room_geometry(room, pose, contact, expected_gap, nearest):
    from rover.drive_checks import ObjectGaps

    folder, args = room
    path = folder / "room.json"
    raw = json.loads(path.read_text())
    raw["surfaces"].append(dict(name="cabinet", height_m=1, x_bounds=[4, 5], y_bounds=[1, 2]))
    write(path, raw)
    drives.prepare(args)
    obstacles = json.loads((folder / "drive_00_obstacles.json").read_text())
    gaps = ObjectGaps(obstacles)
    gaps.reset(pose)
    assert gaps.collided is contact
    report = gaps.report()
    assert report["closest_furniture_gap_m"] == pytest.approx(expected_gap, abs=1e-12)
    assert report["closest_object_gap_m"] > 0.01
    assert report["closest_person_gap_m"] > 0.01
    assert drives.nearest_at_end(folder, "drive_00", pose)["name"] == nearest


def test_overhang_and_height_cut_across_triangle(room):
    from rover.drive_checks import ObjectGaps

    folder, args = room
    (folder / "chair" / "mesh.obj").write_text(
        "v 0 0 0\nv 0.5 0 0.3\nv 0.5 0.1 0.3\nv 0 0.1 0.3\nf 1 2 3\nf 2 3 4\n")
    drives.prepare(args)
    chair = json.loads((folder / "drive_00_obstacles.json").read_text())[0]
    gaps = ObjectGaps([chair])
    gaps.update((2, 2.6, 0))
    assert gaps.closest == pytest.approx(0, abs=0.001)
    gaps.reset((2, 3.1, 0))
    assert gaps.closest == pytest.approx(0.415, abs=0.01)


def test_large_triangle_has_no_sampling_holes():
    triangle = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
    samples = drives.world_points(drives.sample_floor(triangle), 0, 0, 0)
    for x in np.linspace(0, 1, 51):
        for y in np.linspace(0, 1 - x, 21):
            assert np.linalg.norm(samples - [x, y], axis=1).min() < 0.01


@pytest.mark.parametrize("yaw", [0, math.pi / 2, -0.73, 2.4])
def test_contact_at_any_heading_and_minimum_through_settling(yaw):
    from rover.drive_checks import ObjectGaps

    c, s = math.cos(yaw), math.sin(yaw)
    gaps = ObjectGaps([dict(name="person", points=[[0.115 * c, 0.115 * s]]),
                       dict(name="chair", points=[[5, 5]])])
    gaps.reset((-c, -s, yaw))
    assert not gaps.collided
    gaps.update((0, 0, yaw))
    gaps.update((-c, -s, yaw))
    assert gaps.collided
    assert gaps.closest == pytest.approx(0.01)
    assert gaps.report()["closest_person_gap_m"] == pytest.approx(0.01)
    gaps.reset((-c, -s, yaw))
    assert not gaps.collided


def test_start_rejects_actual_box_even_outside_nominal_radius(room, monkeypatch):
    import benchmark_world

    folder, args = room
    candidates = iter([[2, 3.1, 0, 0], [5.5, 1, 0, 0]])
    monkeypatch.setattr(benchmark_world, "spot", lambda *a: next(candidates))
    drives.prepare(args)
    assert (folder / "drive_00_start.txt").read_bytes() == b"x:=5.5 y:=1 yaw:=0\n"


def test_start_checks_person_outline_without_redrawing_for_an_overhang(room, monkeypatch):
    import benchmark_world

    folder, args = room
    # The foot extends beyond the old start exclusion, the arm is above the rover.
    (folder / "person" / "mesh.obj").write_text(
        "v 0.25 0 0\nv 0.2 0.1 0\nv 0 0 0\nf 1 2 3\n"
        "v -0.5 0 1\nv 0 0 1\nv 0 0.1 1\nf 4 5 6\n")
    candidates = iter([[1.7, 4, 0, 0], [0.35, 4, 0, 0], [5.5, 1, 0, 0]])
    monkeypatch.setattr(benchmark_world, "spot", lambda *a: next(candidates))
    drives.prepare(args)
    assert (folder / "drive_00_start.txt").read_bytes() == b"x:=0.35 y:=4 yaw:=0\n"


def test_turned_box():
    from rover.drive_checks import box_distance

    box = [2, 3, 1, 0.5, math.pi / 4]
    assert box_distance(2.6, 3.6, box) == 0
    assert box_distance(2.6, 2.4, box) == pytest.approx(math.hypot(0.6, 0.6) - 0.5)
    assert box_distance(2 + math.sqrt(2), 3, box) == pytest.approx(0.5)


def test_contact_latches_through_settling():
    from rover.drive_checks import CONTACT_CENTRE_M, box_clearance

    boxes = [[0, 0, 1, 0.25, math.pi / 2]]
    closest = math.inf
    for x in [1, 0.34, 1]:
        closest = min(closest, box_clearance(x, 0, boxes))
    assert closest <= CONTACT_CENTRE_M
    assert box_clearance(0.35, 0, boxes) > CONTACT_CENTRE_M


@pytest.mark.parametrize("pose,correct", [
    ([2, 1.5, math.pi / 2], True), ([2, 1.499, math.pi / 2], False),
    ([2, 2, math.pi / 2 + math.radians(30.01)], False), ([2.5, 2.5, -math.pi], True),
])
def test_score_uses_unrounded_truth(room, pose, correct):
    folder, args = room
    drives.prepare(args)
    write(folder / "drive_00_01_on_camera_on_result.json", [
        dict(item="chair", status="arrived", end_truth=pose, correct=not correct)])
    write(folder / "drive_00_02_on_camera_on_result.json", [
        dict(item="laptop", status="arrived", end_truth=[1, 1, 0], correct=True)])
    drives.score(args)
    chair, laptop, hat = json.loads(args.out.read_text())
    assert chair["correct"] is correct
    assert not laptop["correct"]
    assert hat["status"] == "no result" and not hat["correct"]


@pytest.mark.parametrize("result", [None, "{", '[{"item":"hat","status":"arrived","end_truth":[2,2,1.57]}]',
                                    '[{"item":"chair","status":"failed","end_truth":[]}]'])
def test_bad_result_reported(room, result, capsys):
    folder, args = room
    drives.prepare(args)
    if result is not None:
        (folder / "drive_00_01_on_camera_on_result.json").write_text(result)
    drives.score(args)
    assert all(t["status"] == "no result" and not t["correct"] for t in json.loads(args.out.read_text()))
    assert "no result" in capsys.readouterr().out


def test_resume_requires_matching_complete_route(room):
    folder, args = room
    drives.prepare(args)
    result = folder / "drive_00_01_on_camera_on_result.json"
    stops = json.loads((folder / "drive_00_01_stops.json").read_text())
    assert len(stops) == 1
    reports = [dict(item=s["item"], status="failed") for s in stops]
    write(result, [])
    assert not drives.complete(stops, result)
    write(result, [dict(item="hat", status="failed")])
    assert not drives.complete(stops, result)
    write(result, reports)
    assert drives.complete(stops, result)
    reports[0]["status"] = "arrived"
    write(result, reports)
    assert not drives.complete(stops, result)


def test_benchmark_outside_room_keeps_answer(tmp_path):
    path = tmp_path / "room.json"
    write(path, {"surfaces": [{"name": "floor", "height_m": 0, "x_bounds": [0, 5], "y_bounds": [0, 4]}]})
    area = SimpleNamespace(centre_xy=(5.1, 2), height_m=0.3, surface_name=None)
    assert benchmark.answer_surface(path, area) is None
    area.centre_xy = (1, 2)
    assert benchmark.answer_surface(path, area) == "floor"
    area.surface_name = "table"
    assert benchmark.answer_surface(path, area) == "table"


def test_first_cluttered_layout_is_not_necessarily_zero(room):
    folder, args = room
    plan = json.loads((folder / "plan.json").read_text())
    plan["placements"][1]["layout"] = 105
    write(folder / "plan.json", plan)
    answers = json.loads(args.json.read_text())
    answers["questions"][0]["layout"] = 105
    write(args.json, answers)
    drives.prepare(args)
    assert (folder / "drive_105_01_stops.json").exists()
    drives.score(args)
    assert json.loads(args.out.read_text()) == [
        dict(layout=105, item="chair", status="no result", correct=False)]


def test_collided_is_never_a_correct_arrival(room):
    folder, args = room
    drives.prepare(args)
    write(folder / "drive_00_01_on_camera_on_result.json", [
        dict(item="chair", status="collided", end_truth=[2, 2, math.pi / 2], correct=True)])
    drives.score(args)
    chair = json.loads(args.out.read_text())[0]
    assert chair["true_distance_m"] == 0.5 and not chair["correct"]
    assert chair["contact_name"] == "chair" and chair["contact_height_m"] == 1


def test_score_uses_turned_body_gap_even_without_contact(room):
    folder, args = room
    drives.prepare(args)
    # The wall is closer to the centre, but the long side reaches nearer the chair.
    write(folder / "drive_00_obstacles.json", [
        dict(name="wall_west", kind="wall", height_m=3, points=[[0, 1]]),
        dict(name="chair", height_m=1, points=[[0.39, 1]])])
    write(folder / "drive_00_01_on_camera_on_result.json", [dict(item="chair", status="arrived", end_truth=[0.2, 1, 0])])
    drives.score(args)
    trip = json.loads(args.out.read_text())[0]
    assert (trip["nearest_name"], trip["nearest_height_m"]) == ("chair", 1)


def test_skip_cluttered_rooms_keeps_start_and_cleans_old_trips(room):
    folder, args = room
    args.rooms = 2
    drives.prepare(args)
    start = (folder / "drive_01_start.txt").read_bytes()
    (folder / "drive_00_01_on_camera_on_result.started").touch()
    args.first, args.rooms = 1, 1
    drives.prepare(args)
    assert not list(folder.glob("drive_00*"))
    assert (folder / "drive_01_start.txt").read_bytes() == start
    assert (folder / "drive_01_01_stops.json").exists()


def test_contact_names_and_low_objects(room, capsys):
    folder, args = room
    (folder / "chair" / "mesh.obj").write_text("v -0.15 -0.1 0\nv 0.55 0.1 0.08\nv 0 0 0\nf 1 2 3\n")
    drives.prepare(args)
    for i, item, pose in [(1, "chair", [2, 2, 0]), (2, "laptop", [3, 3.05, 0]), (3, "hat", [1, 4, 0])]:
        write(folder / f"drive_00_{i:02d}_on_camera_on_result.json", [
            dict(item=item, status="collided", end_truth=pose, closest_person_gap_m=0.04 * i)])
    drives.score(args)
    trips = json.loads(args.out.read_text())
    assert [(t["contact_name"], t["contact_height_m"]) for t in trips] == [
        ("chair", 0.08), ("table", 0.8), ("person", 1.8)]
    output = capsys.readouterr().out
    assert "Smallest gap to the person: 0.04 m" in output
    low = output.split("Below lidar")[-1].split("Smallest gap")[0]
    assert "chair" in low and "table" not in low and "person" not in low


def test_wall_contact_is_not_attributed_to_distant_furniture(room):
    folder, args = room
    drives.prepare(args)
    write(folder / "drive_00_01_on_camera_on_result.json", [
        dict(item="chair", status="collided", end_truth=[0.09, 1, 0])])
    drives.score(args)
    trip = json.loads(args.out.read_text())[0]
    assert trip["contact_name"] == "wall_west" and trip["contact_height_m"] == 3


def test_runner_retries_startup_and_skips_completed_robot_failure(room, monkeypatch):
    folder, args = room
    drives.prepare(args)
    result = folder / "drive_00_01_on_camera_on_result.json"
    calls = []

    def drive(stops_file, output, guard, camera, walk, yield_mode):
        calls.append(stops_file)
        stops = json.loads(stops_file.read_text())
        if len(calls) == 1:
            write(output, [])
            return 2
        write(output, [dict(item=s["item"], status="failed") for s in stops])
        return 1

    monkeypatch.setattr(drives, "drive_room", drive)
    assert drives.run(args) == 0
    assert drives.run(args) == 0
    assert [p.name for p in calls] == [
        "drive_00_01_stops.json", "drive_00_01_stops.json",
        "drive_00_02_stops.json", "drive_00_03_stops.json"]
    assert result.exists()
    args.guard = "off"
    assert drives.run(args) == 0
    assert len(calls) == 7


def test_runner_does_not_retry_after_first_trip_started(room, monkeypatch):
    folder, args = room
    drives.prepare(args)
    calls = []

    def drive(stops_file, output, guard, camera, walk, yield_mode):
        calls.append(stops_file)
        output.with_suffix(".started").touch()
        write(output, [])
        return 2

    monkeypatch.setattr(drives, "drive_room", drive)
    assert drives.run(args) == 2
    assert len(calls) == 3
    assert not (folder / "drive_00_01_on_camera_on_result.json").exists()
    assert not (folder / "drive_00_01_on_camera_on_result.started").exists()


@pytest.mark.parametrize("failure", ["startup", "timeout", "interrupt"])
def test_process_cleanup(room, monkeypatch, failure):
    folder, args = room
    drives.prepare(args)
    args.guard = "off"
    started, signals = [], []

    class Process:
        def __init__(self, command, **options):
            assert options["start_new_session"]
            started.append(command)
            self.pid = len(started)
            if command[0] == "bash" and failure != "startup":
                options["stdout"].write(b"Managed nodes are active\n" * 3)
                options["stdout"].flush()

        def poll(self):
            return None

        def wait(self, timeout):
            assert timeout > 0
            if timeout > 5:
                if failure == "interrupt":
                    raise KeyboardInterrupt
                assert timeout == 60 + 30 + 150 + 30
                raise drives.subprocess.TimeoutExpired("driver", timeout)

    monkeypatch.setattr(drives.subprocess, "Popen", Process)
    monkeypatch.setattr(drives.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(drives.os, "killpg", lambda pid, sig: signals.append((pid, sig)), raising=False)
    monkeypatch.setattr(drives.signal, "SIGKILL", 9, raising=False)
    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            drives.run(args)
    else:
        assert drives.run(args) == 2
    assert len(started) == {"startup": 6, "timeout": 12, "interrupt": 2}[failure]
    assert "guard:=false" in started[0]
    assert "floor_camera:=true" in started[0]
    assert started[0][:2] == ["bash", "run_sim.sh"]
    if failure != "startup":
        assert "--obstacles" in started[1]
        assert started[1][started[1].index("--camera") + 1] == "on"
        assert "--started" in started[1]
    for pid in range(1, len(started) + 1):
        assert (pid, drives.signal.SIGTERM) in signals
        assert (pid, drives.signal.SIGKILL) in signals
    assert not (folder / "drive_00_01_off_camera_on_result.json").exists()
