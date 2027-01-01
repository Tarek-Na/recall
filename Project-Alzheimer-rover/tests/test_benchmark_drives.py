import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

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
    args = SimpleNamespace(scene="fake", rooms=1, json=tmp_path / "answers.json", out=tmp_path / "scores.json")
    scene = dict(layout=0, room="cluttered", true={"chair": [2, 2.5, 0.5], "hat": [4, 4, 1]},
                 move={"chair": [2, 2, 0, math.pi / 2], "hat": [4, 4, 0.8, 0],
                       "person": [1, 4, 0, 0], "laptop": [0, 0, -4, 0]})
    write(folder / "plan.json", {"seed": 100, "placements": [
        dict(scene, room="tidy"), scene, dict(scene, layout=1)]})
    write(folder / "room.json", {"room": {"width_m": 6, "depth_m": 6}, "surfaces": [
        {"name": "floor"}, {"name": "table", "x_bounds": [3, 5], "y_bounds": [3, 5]}]})
    models = "".join(f'<model name="{name}"><pose/><link/></model>'
                     for name in [*scene["move"], "cam_sw"])
    (folder / "cameras.sdf").write_text(f"<sdf><world>{models}</world></sdf>")
    for name in ("chair", "hat"):
        (folder / name).mkdir()
        (folder / name / "mesh.obj").write_text("v -0.2 -0.1 0\nv 1.2 0.1 1\n")
    answer = dict(layout=0, room="cluttered", quality="clear", surface="floor", sent_to=[1, 1])
    write(args.json, {"questions": [
        dict(answer, item="chair"), dict(answer, item="laptop"), dict(answer, item="hat", surface="table"),
        dict(answer, item="backpack", sent_to=None), dict(answer, item="suitcase", room="tidy"),
        dict(answer, item="chair", quality="dim"), dict(answer, item="hat", layout=1)]})
    return folder, args


def test_prepare(room):
    folder, args = room
    (folder / "drive_00_notes.txt").write_text("keep")
    drives.prepare(args)
    assert (folder / "drive_00_notes.txt").read_text() == "keep"
    assert not (folder / "drive_01.sdf").exists()
    stops = json.loads((folder / "drive_00_stops.json").read_text())
    assert [s["item"] for s in stops] == ["chair", "laptop", "hat"]
    assert stops[0]["standoff"] == 0.55 and "standoff" not in stops[2]
    world = ET.parse(folder / "drive_00.sdf").getroot().find("world")
    assert {m.get("name") for m in world} == {"chair", "hat", "person"}
    for model in world:
        assert model.find("link/collision/geometry/box") is not None
    chair = world.find("model[@name='chair']")
    assert list(map(float, chair.findtext("pose").split())) == pytest.approx([2, 2, 0, 0, 0, math.pi / 2])
    assert list(map(float, chair.findtext("link/collision/pose").split())) == [0.5, 0, 0.5, 0, 0, 0]
    boxes = json.loads((folder / "drive_00_obstacles.json").read_text())
    assert len(boxes) == 2
    assert boxes[0] == pytest.approx([2, 2.5, 0.7, 0.1, math.pi / 2])
    assert boxes[1] == [1, 4, 0.25, 0.25, 0]


def test_start_rejects_actual_box_even_outside_nominal_radius(room, monkeypatch):
    import benchmark_world

    folder, args = room
    candidates = iter([[2, 3.1, 0, 0], [5.5, 1, 0, 0]])
    monkeypatch.setattr(benchmark_world, "spot", lambda *a: next(candidates))
    drives.prepare(args)
    assert (folder / "drive_00_start.txt").read_bytes() == b"x:=5.5 y:=1 yaw:=0\n"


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
    write(folder / "drive_00_result.json", [
        dict(item="chair", status="arrived", end_truth=pose, correct=not correct),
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
        (folder / "drive_00_result.json").write_text(result)
    drives.score(args)
    assert all(t["status"] == "no result" and not t["correct"] for t in json.loads(args.out.read_text()))
    assert "no result" in capsys.readouterr().out


def test_resume_requires_matching_complete_route(room):
    folder, args = room
    drives.prepare(args)
    result = folder / "drive_00_result.json"
    stops = json.loads((folder / "drive_00_stops.json").read_text())
    reports = [dict(item=s["item"], status="failed") for s in stops]
    write(result, reports[:1])
    assert not drives.complete(stops, result)
    write(result, reports[::-1])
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
    assert (folder / "drive_105_stops.json").exists()
    drives.score(args)
    assert json.loads(args.out.read_text()) == [
        dict(layout=105, item="chair", status="no result", correct=False)]


def test_collided_is_never_a_correct_arrival(room):
    folder, args = room
    drives.prepare(args)
    write(folder / "drive_00_result.json", [
        dict(item="chair", status="collided", end_truth=[2, 2, math.pi / 2], correct=True)])
    drives.score(args)
    chair = json.loads(args.out.read_text())[0]
    assert chair["true_distance_m"] == 0.5 and not chair["correct"]


def test_runner_retries_startup_and_skips_completed_robot_failure(room, monkeypatch):
    folder, args = room
    drives.prepare(args)
    result = folder / "drive_00_result.json"
    calls = []

    def drive(stops_file, output, count):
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
    assert len(calls) == 2
    assert result.exists()


def test_runner_does_not_retry_after_first_trip_started(room, monkeypatch):
    folder, args = room
    drives.prepare(args)
    calls = []

    def drive(stops_file, output, count):
        calls.append(stops_file)
        output.with_suffix(".started").touch()
        write(output, [])
        return 2

    monkeypatch.setattr(drives, "drive_room", drive)
    assert drives.run(args) == 2
    assert len(calls) == 1
    assert not (folder / "drive_00_result.json").exists()
    assert not (folder / "drive_00_result.started").exists()


@pytest.mark.parametrize("failure", ["startup", "timeout", "interrupt"])
def test_process_cleanup(room, monkeypatch, failure):
    folder, args = room
    drives.prepare(args)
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
                assert timeout == 60 + 3 * 150 + 30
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
    assert len(started) == {"startup": 2, "timeout": 4, "interrupt": 2}[failure]
    assert started[0][:2] == ["bash", "run_sim.sh"]
    if failure != "startup":
        assert "--obstacles" in started[1]
        assert "--started" in started[1]
    for pid in range(1, len(started) + 1):
        assert (pid, drives.signal.SIGTERM) in signals
        assert (pid, drives.signal.SIGKILL) in signals
    assert not (folder / "drive_00_result.json").exists()
