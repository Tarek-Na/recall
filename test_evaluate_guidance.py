from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import evaluate_guidance as guidance
from recall_demo import Session
from rover import MissionResult
from rover.planner import Goal


def test_stationary_remote():
    assert guidance.trial("remote", "coffee_table", "stationary", 0, perfect=True) == (
        "correct", False)


def test_moved_remote_stops():
    result, injected = guidance.trial("remote", "coffee_table", "moved", 0, perfect=True)
    assert result == "target_lost"
    assert injected is True


def test_move_injected_once_when_callbacks_skip_two_seconds(monkeypatch):
    ask = Session.ask
    moves = []

    def shifted_ask(self, text, *, keep_going):
        detector = self.pipeline.detector
        move = detector.move

        def record_move(*args):
            moves.append(args)
            move(*args)

        monkeypatch.setattr(detector, "move", record_move)
        return ask(self, text, keep_going=lambda elapsed: keep_going(elapsed + .01))

    monkeypatch.setattr(Session, "ask", shifted_ask)
    assert guidance.trial("remote", "coffee_table", "moved", 0, perfect=True) == (
        "target_lost", True)
    assert len(moves) == 1


def test_outcome_uses_final_pose():
    goal = Goal(xy=(0., 0.), yaw_rad=0., distance_to_item_m=.5, cell=(0, 0))
    trip = MissionResult(status="arrived", goal=goal, trajectory=[(1., 0., 0.)], yaw_rad=0.)
    point = (.5, 0., .75)
    assert guidance.outcome(trip, point) == "correct"
    assert guidance.outcome(replace(trip, yaw_rad=math.radians(45)), point) == "wrong"
    assert guidance.outcome(replace(trip, trajectory=[(1., -1., 0.)]), point) == "wrong"


def test_write_json():
    arguments = {"correlated": False, "seed_start": 3, "tag_mm": None, "scale": 1, "blur": .55}
    counts = {"target_lost": 4, "injected": 4}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "guidance.json"
        guidance.write_json(path, arguments, {("perfect", "remote", "moved"): counts})
        document = json.loads(path.read_text(encoding="utf-8"))
    assert document == {
        "arguments": arguments,
        "results": [{"mode": "perfect", "label": "remote", "case": "moved", "counts": counts}],
    }


def test_experiment_marker_aliases():
    from experiments import key_tag_geometry
    from perception import simulation

    assert key_tag_geometry.render is simulation.render_marker_view
    assert key_tag_geometry.ID == simulation.PHONE_MARKER_ID == 49
