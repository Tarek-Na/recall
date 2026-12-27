from dataclasses import replace

import cv2
import numpy as np
import pytest

from perception.detection import Detection
from perception.detection.evidence import EvidenceDetector, fingerprints
from perception.clock import ManualClock
from perception.config import RoomConfig
from perception.run import build_runtime
from perception.storage import ItemStore
from pathlib import Path


def texture(seed=10):
    return np.random.default_rng(seed).integers(0, 256, (140, 140, 3), dtype=np.uint8)


class Boxes:
    labels = ("keys",)
    miss_correlation_s = 50

    def detect(self, frame, camera_name, timestamp):
        return [Detection(camera_name, "keys", .8, [0, 0, 140, 140], timestamp)]


def test_crop_requires_distinctive_matched_features():
    a = texture()
    shifted = cv2.warpAffine(a, cv2.getRotationMatrix2D((70, 70), 8., .96), (140, 140))
    detector = EvidenceDetector(Boxes(), [("keys", fingerprints(a))])
    assert detector.miss_correlation_s == 50
    assert detector.detect(shifted, "cam", 1)[0].embedding is not None
    for frame in (texture(12), np.zeros_like(a), a[:20, :20]):
        assert detector.detect(frame, "cam", 1)[0].embedding is None
    ambiguous = EvidenceDetector(Boxes(), [("keys", fingerprints(a))] * 2)
    assert ambiguous.detect(a, "cam", 1)[0].embedding is None


def test_occluders_have_no_descriptor():
    class People(Boxes):
        def detect(self, *args):
            return [replace(super().detect(*args)[0], label="person", embedding=np.ones(3))]
    combined = EvidenceDetector(Boxes(), [], people=People())
    assert "person" in combined.labels
    assert combined.detect(texture(), "cam", 0)[-1].embedding is None


def test_blank_reference_rejected():
    with pytest.raises(ValueError):
        fingerprints(np.zeros((80, 80, 3), np.uint8), required=True)


def test_runtime_binds_textured_reference_then_abstains_on_replacement(tmp_path):
    cfg = RoomConfig.load(Path(__file__).parents[1] / "config/room.example.json")
    boxes, frames = {}, {}
    for name, camera in cfg.cameras.items():
        (u, v), visible = camera.project_one([1.84, 1.3, .82])
        if not visible:
            continue
        x, y = round(u) - 70, round(v) - 70
        frame = np.zeros((camera.intrinsics.height, camera.intrinsics.width, 3), np.uint8)
        if x < 0 or y < 0 or x+140 > frame.shape[1] or y+140 > frame.shape[0]:
            continue
        boxes[name] = [x, y, x+140, y+140]
        frame[y:y+140, x:x+140] = texture()
        frames[name] = frame
    assert len(frames) >= 2

    class Projected(Boxes):
        def detect(self, frame, camera_name, timestamp):
            return [Detection(camera_name, "keys", .95, boxes[camera_name], timestamp)]

    reference = tmp_path / "crop.png"
    assert cv2.imwrite(str(reference), texture())
    clock = ManualClock(1_800_000_000.)
    with ItemStore(clock=clock) as store:
        runtime = build_runtime(cfg, detector=Projected(), store=store, clock=clock, sources={},
                                references=[f"keys_front_door={reference}"])
        for _ in range(8):
            assert not runtime.pipeline.step(frames, clock.now()).cameras_skipped
            clock.advance(1)
        assert store.where_is("keys_front_door").status == "visible"
        for frame in frames.values():
            frame.fill(0)
        runtime.pipeline.step(frames, clock.now())
        assert store.where_is("keys_front_door").status != "visible"
