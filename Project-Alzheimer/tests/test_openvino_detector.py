"""The accelerated detector must be the same detector, only faster.

Parity with the PyTorch path is the property under test. An accelerated
detector that finds different objects -- or hands them different embeddings,
and so different identities -- is a regression dressed as an optimisation.

Runs on OpenVINO's CPU device by default, which every machine has, so the
suite stays portable. The GPU is exercised once, where present.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from perception.detection import Detection, Detector

YOLOS = "hustvl/yolos-tiny"
INPUT_PX = 640


def _available() -> bool:
    try:
        import onnx  # noqa: F401
        import openvino  # noqa: F401
        from transformers import AutoConfig

        AutoConfig.from_pretrained(YOLOS, local_files_only=True)
        return True
    except Exception:
        return False


def _has_gpu() -> bool:
    try:
        import openvino as ov

        return "GPU" in ov.Core().available_devices
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _available(), reason="needs openvino, onnx and YOLOS weights"
)


@pytest.fixture(scope="module")
def onnx_path(tmp_path_factory):
    os.environ["HF_HUB_OFFLINE"] = "1"
    from perception.detection.export import export_to_onnx, load_detr_style

    model, _ = load_detr_style(YOLOS)
    return export_to_onnx(model, tmp_path_factory.mktemp("onnx") / "yolos.onnx", input_px=INPUT_PX)


@pytest.fixture(scope="module")
def photograph():
    """A real photograph, in the BGR convention."""
    import matplotlib
    from PIL import Image

    path = os.path.join(
        os.path.dirname(matplotlib.__file__), "mpl-data", "sample_data", "grace_hopper.jpg"
    )
    return np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()


@pytest.fixture(scope="module")
def tile(photograph):
    """The photograph at exactly the compiled input size, as a tile would be."""
    import cv2

    return cv2.resize(photograph, (INPUT_PX, INPUT_PX), interpolation=cv2.INTER_AREA)


@pytest.fixture(scope="module")
def pytorch_detector():
    from perception.detection.huggingface import ClosedVocabularyDetector

    return ClosedVocabularyDetector(
        model_name=YOLOS, keep_unmapped=True, score_threshold=0.5,
        input_size_px=INPUT_PX, local_files_only=True,
    ).load()


@pytest.fixture(scope="module")
def cpu_detector(onnx_path):
    from perception.detection.openvino_detector import OpenVINODetector

    return OpenVINODetector(
        onnx_path=onnx_path, model_name=YOLOS, device="CPU",
        keep_unmapped=True, score_threshold=0.5, input_px=INPUT_PX,
    ).load()


def _match(reference, candidates, min_iou=0.5):
    """The candidate that is the same object as ``reference``, or None."""
    same = [c for c in candidates if c.label == reference.label]
    best = max(same, key=lambda c: c.iou(reference), default=None)
    return best if best is not None and best.iou(reference) >= min_iou else None


class TestParityWithPyTorch:
    def test_it_satisfies_the_detector_protocol(self, cpu_detector):
        assert isinstance(cpu_detector, Detector)

    def test_it_finds_what_the_pytorch_detector_finds(
        self, cpu_detector, pytorch_detector, tile
    ):
        expected = pytorch_detector.detect(tile, "cam_sw", 0.0)
        got = cpu_detector.detect(tile, "cam_sw", 0.0)
        assert expected, "the fixture tile yields no detections to compare"
        for detection in expected:
            assert _match(detection, got) is not None, (
                f"{detection.label} at {np.round(detection.bbox_px)} not reproduced"
            )

    def test_it_invents_nothing_the_pytorch_detector_did_not_find(
        self, cpu_detector, pytorch_detector, tile
    ):
        expected = pytorch_detector.detect(tile, "cam_sw", 0.0)
        for detection in cpu_detector.detect(tile, "cam_sw", 0.0):
            assert _match(detection, expected) is not None, (
                f"extra {detection.label} at {np.round(detection.bbox_px)}"
            )

    def test_embeddings_match_so_identity_survives_the_switch(
        self, cpu_detector, pytorch_detector, tile
    ):
        # Swapping the runtime must not change which registered item a track
        # binds to. Identical appearance vectors are what guarantee that.
        expected = pytorch_detector.detect(tile, "cam_sw", 0.0)
        got = cpu_detector.detect(tile, "cam_sw", 0.0)
        for detection in expected:
            twin = _match(detection, got)
            assert twin is not None and twin.embedding is not None
            assert float(np.dot(detection.embedding, twin.embedding)) > 0.999

    def test_detections_record_the_runtime(self, cpu_detector, tile):
        for detection in cpu_detector.detect(tile, "cam_sw", 0.0):
            assert detection.metadata["runtime"] == "openvino-cpu-f32"


class TestOtherFrameSizes:
    def test_a_non_square_frame_is_letterboxed_and_mapped_back(
        self, cpu_detector, photograph
    ):
        # 512x600: not the compiled shape. Boxes must come back in the
        # photograph's own coordinates, inside its bounds.
        found = cpu_detector.detect(photograph, "cam_sw", 0.0)
        height, width = photograph.shape[:2]
        assert found
        for detection in found:
            x1, y1, x2, y2 = detection.bbox_px
            assert 0 <= x1 < x2 <= width
            assert 0 <= y1 < y2 <= height

    def test_the_subject_is_found_in_the_right_place_after_letterboxing(
        self, cpu_detector, pytorch_detector, photograph
    ):
        # The mapping-back arithmetic, checked against the PyTorch detector on
        # the same unmodified photograph rather than against a hand calculation.
        people = [d for d in cpu_detector.detect(photograph, "c", 0.0) if d.label == "person"]
        reference = [d for d in pytorch_detector.detect(photograph, "c", 0.0) if d.label == "person"]
        assert people and reference
        assert people[0].iou(reference[0]) > 0.7

    def test_it_runs_inside_the_tiled_detector(self, cpu_detector, photograph):
        import cv2

        from perception.detection.tiling import TiledDetector

        frame = cv2.resize(photograph, (1280, 720))
        tiled = TiledDetector(inner=cpu_detector, tile_px=INPUT_PX, overlap_px=192)
        for detection in tiled.detect(frame, "cam_sw", 0.0):
            assert isinstance(detection, Detection)
            x1, y1, x2, y2 = detection.bbox_px
            assert 0 <= x1 < x2 <= 1280 and 0 <= y1 < y2 <= 720


class TestRefusals:
    def test_an_unknown_precision_is_refused(self, onnx_path):
        from perception.detection.openvino_detector import OpenVINODetector

        with pytest.raises(ValueError, match="precision"):
            OpenVINODetector(onnx_path=onnx_path, precision="int8")

    def test_a_missing_export_says_how_to_make_one(self, tmp_path):
        from perception.detection.openvino_detector import OpenVINODetector

        with pytest.raises(FileNotFoundError, match="export_to_onnx"):
            OpenVINODetector(onnx_path=tmp_path / "absent.onnx", model_name=YOLOS,
                             device="CPU").load()

    def test_a_size_mismatch_is_caught_at_load_not_at_first_frame(self, onnx_path):
        # Compiled for 640; asking for 320 must fail loudly and early, not
        # produce boxes scaled by the wrong factor for weeks.
        from perception.detection.openvino_detector import OpenVINODetector

        with pytest.raises(ValueError, match="exported for"):
            OpenVINODetector(onnx_path=onnx_path, model_name=YOLOS, device="CPU",
                             input_px=320).load()

    def test_detecting_before_loading_says_so(self, onnx_path, tile):
        from perception.detection.openvino_detector import OpenVINODetector

        with pytest.raises(RuntimeError, match="not loaded"):
            OpenVINODetector(onnx_path=onnx_path, model_name=YOLOS).detect(tile, "c", 0.0)


@pytest.mark.skipif(not _has_gpu(), reason="no OpenVINO GPU device")
class TestOnTheIntegratedGPU:
    def test_fp32_on_the_gpu_matches_pytorch(
        self, onnx_path, pytorch_detector, tile, tmp_path_factory
    ):
        from perception.detection.openvino_detector import OpenVINODetector

        gpu = OpenVINODetector(
            onnx_path=onnx_path, model_name=YOLOS, device="GPU", precision="f32",
            keep_unmapped=True, score_threshold=0.5, input_px=INPUT_PX,
            cache_dir=tmp_path_factory.mktemp("ov_cache"),
        ).load()
        expected = pytorch_detector.detect(tile, "cam_sw", 0.0)
        got = gpu.detect(tile, "cam_sw", 0.0)
        assert expected
        for detection in expected:
            assert _match(detection, got) is not None
