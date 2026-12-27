import numpy as np
import pytest

from perception.detection.base import Detection
from perception.detection.tiling import CameraCropDetector
from perception.run import _camera_crops
from perception.simulation import default_room


class FakeDetector:
    labels = ("keys",)
    miss_correlation_s = 14.

    def __init__(self):
        self.calls = []

    def detect(self, frame, camera_name, timestamp):
        self.calls.append((camera_name, frame.shape[:2]))
        box = [15, 16, 25, 26] if frame.shape[0] == 40 else [25, 36, 35, 46]
        return [Detection(camera_name, "keys", .8, box, timestamp)]


def test_camera_specific_crop_preserves_global_pixels_and_deduplicates():
    model = FakeDetector()
    detector = CameraCropDetector(model, {"cam_a": [(10, 20, 50, 60)]})
    frame = np.zeros((80, 100, 3))
    output = detector.detect(frame, "cam_a", 10.)
    assert len(output) == 1
    assert output[0].bbox_px.tolist() == [25, 36, 35, 46]
    assert output[0].camera_name == "cam_a" and output[0].timestamp == 10.
    detector.detect(frame, "cam_b", 10.)
    assert model.calls == [("cam_a", (40, 40)), ("cam_a", (80, 100)), ("cam_b", (80, 100))]
    assert detector.miss_correlation_s == model.miss_correlation_s


def test_crop_config_checks_calibrated_image_boundaries():
    room = default_room()
    name = next(iter(room.cameras))
    assert _camera_crops(room, [f"{name}=0,0,50,50"]) == {name: [(0, 0, 50, 50)]}
    with pytest.raises(ValueError):
        _camera_crops(room, [f"{name}=0,0,100000,50"])
    with pytest.raises(ValueError):
        _camera_crops(room, ["unknown=0,0,50,50"])
