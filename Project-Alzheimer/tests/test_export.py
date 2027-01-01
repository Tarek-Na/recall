"""Exporting a detector without silently changing it.

Every failure this file guards against produced plausible output rather than an
error, which is why each has a test:

- DETR's export raised deep inside transformers' mask builder, where a traced
  sequence length was mistaken for a deprecated argument.
- Once that was fixed, the export *succeeded and passed the ONNX checker* -- but
  had left the caller's PyTorch model in training mode, so the reference it was
  compared against had dropout live and disagreed with it by 8.6 in the logits.
- Earlier, an embedding lookup handed YOLOS detections the hidden state of an
  image patch rather than of the object (covered in test_huggingface.py).
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.detection.export import (
    Agreement,
    _StaticMaskLengths,
    compare_outputs,
)

YOLOS = "hustvl/yolos-tiny"


def weights_present(model_name: str) -> bool:
    try:
        from transformers import AutoConfig

        AutoConfig.from_pretrained(model_name, local_files_only=True)
        return True
    except Exception:
        return False


def onnx_available() -> bool:
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401

        return True
    except Exception:
        return False


needs_export = pytest.mark.skipif(
    not (weights_present(YOLOS) and onnx_available()),
    reason="needs YOLOS weights, onnx and onnxruntime",
)


def _outputs(boxes_cxcywh, class_scores):
    """DETR-shaped outputs: normalised boxes and per-class probabilities."""
    pytest.importorskip("torch")
    scores = np.asarray([class_scores], dtype=np.float32)
    return {
        "logits": np.log(np.clip(scores, 1e-9, None)),
        "pred_boxes": np.asarray([boxes_cxcywh], dtype=np.float32),
    }


class TestCompareOutputs:
    def test_identical_outputs_agree_completely(self):
        outputs = _outputs([[0.5, 0.5, 0.2, 0.2]], [[0.9, 0.05, 0.05]])
        agreement = compare_outputs(outputs, outputs, width=640, height=640)
        assert agreement.detection_agreement == 1.0
        assert agreement.max_abs_logit_diff == 0.0

    def test_a_tiny_numerical_drift_still_agrees(self):
        # The point of checking detections rather than tensors: FP16 moves
        # every number a little, and that is harmless unless it moves a
        # detection.
        reference = _outputs([[0.5, 0.5, 0.2, 0.2]], [[0.9, 0.05, 0.05]])
        drifted = {key: value + 1e-4 for key, value in reference.items()}
        agreement = compare_outputs(reference, drifted, width=640, height=640)
        assert agreement.detection_agreement == 1.0
        assert agreement.max_abs_logit_diff > 0

    def test_a_moved_box_is_not_agreement(self):
        reference = _outputs([[0.5, 0.5, 0.2, 0.2]], [[0.9, 0.05, 0.05]])
        moved = _outputs([[0.7, 0.5, 0.2, 0.2]], [[0.9, 0.05, 0.05]])
        agreement = compare_outputs(reference, moved, width=640, height=640)
        assert agreement.detection_agreement == 0.0

    def test_a_detection_pushed_below_threshold_is_counted_as_lost(self):
        # The failure a lower precision could actually cause: a score near
        # the threshold falling across it.
        reference = _outputs([[0.5, 0.5, 0.2, 0.2]], [[0.55, 0.40, 0.05]])
        weakened = _outputs([[0.5, 0.5, 0.2, 0.2]], [[0.45, 0.50, 0.05]])
        agreement = compare_outputs(reference, weakened, width=640, height=640)
        assert agreement.detections_reference == 1
        assert agreement.detection_agreement == 0.0

    def test_no_reference_detections_means_nothing_to_disagree_with(self):
        assert Agreement(0.0, 0.0, 0, 0, 0).detection_agreement == 1.0

    def test_a_slightly_shifted_box_is_found_but_not_exact(self):
        # The distinction that reversed the verdict on FP16. A box nudged a
        # little is the same object; judging by IoU 0.9 alone called it lost.
        reference = _outputs([[0.50, 0.5, 0.40, 0.40]], [[0.9, 0.05, 0.05]])
        nudged = _outputs([[0.54, 0.5, 0.40, 0.40]], [[0.9, 0.05, 0.05]])
        agreement = compare_outputs(reference, nudged, width=640, height=640)
        assert agreement.detection_agreement == 1.0
        assert agreement.box_agreement == 0.0
        assert 0.5 <= agreement.min_found_iou < 0.9


class TestStaticMaskLengths:
    def test_the_library_is_restored_on_exit(self):
        # A patch that leaked would alter every model loaded afterwards in the
        # same process -- including the live detector.
        pytest.importorskip("torch")
        masking = pytest.importorskip("transformers.masking_utils")
        original = masking.sdpa_mask
        registry = dict(getattr(masking, "ALL_MASK_ATTENTION_FUNCTIONS", {}))

        with _StaticMaskLengths():
            assert masking.sdpa_mask is not original

        assert masking.sdpa_mask is original
        for key, function in registry.items():
            assert masking.ALL_MASK_ATTENTION_FUNCTIONS[key] is function

    def test_the_library_is_restored_even_if_export_raises(self):
        pytest.importorskip("torch")
        masking = pytest.importorskip("transformers.masking_utils")
        original = masking.sdpa_mask
        with pytest.raises(RuntimeError):
            with _StaticMaskLengths():
                raise RuntimeError("export failed")
        assert masking.sdpa_mask is original

    def test_zero_dimensional_lengths_become_python_ints(self):
        # The exact condition that broke DETR's export: under tracing, a
        # length arrives as a 0-d tensor and is mistaken for the deprecated
        # cache_position argument.
        torch = pytest.importorskip("torch")
        masking = pytest.importorskip("transformers.masking_utils")
        seen = {}
        original = masking.sdpa_mask

        def spy(*args, **kwargs):
            seen.update(kwargs)
            return None

        masking.sdpa_mask = spy
        try:
            with _StaticMaskLengths():
                masking.sdpa_mask(q_length=torch.tensor(400), kv_length=torch.tensor(400))
        finally:
            masking.sdpa_mask = original

        assert type(seen["q_length"]) is int and seen["q_length"] == 400
        assert type(seen["kv_length"]) is int


@needs_export
class TestExportAgainstRealWeights:
    @pytest.fixture(scope="class")
    def exported(self, tmp_path_factory):
        pytest.importorskip("torch")
        pytest.importorskip("transformers")
        from perception.detection.export import export_to_onnx, load_detr_style

        model, processor = load_detr_style(YOLOS)
        path = tmp_path_factory.mktemp("onnx") / "yolos.onnx"
        export_to_onnx(model, path, input_px=320)
        return model, path

    def test_export_does_not_leave_the_model_in_training_mode(self, exported):
        # The bug that made a correct export look wrong: the wrapper module is
        # built in training mode, and restoring its mode after tracing
        # recursed .train() into the detector.
        model, _ = exported
        assert model.training is False

    def test_the_export_reproduces_the_model(self, exported):
        import onnxruntime as ort
        torch = pytest.importorskip("torch")

        model, path = exported
        x = np.random.default_rng(0).standard_normal((1, 3, 320, 320)).astype(np.float32)
        reference = model(pixel_values=torch.from_numpy(x))
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        logits, boxes = session.run(["logits", "pred_boxes"], {"pixel_values": x})

        assert np.abs(logits - reference.logits.numpy()).max() < 1e-3
        assert np.abs(boxes - reference.pred_boxes.numpy()).max() < 1e-3

    def test_the_input_shape_is_static(self, exported):
        # Accelerators compile for one shape, and the tiled pipeline only ever
        # needs one.
        import onnx

        _, path = exported
        graph = onnx.load(str(path)).graph
        dims = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]
        assert dims == [1, 3, 320, 320]

    def test_the_embedding_state_is_exported(self, exported):
        # Without it every track would be unidentifiable after switching to
        # the accelerated runtime.
        import onnx

        _, path = exported
        names = [output.name for output in onnx.load(str(path)).graph.output]
        assert "last_hidden_state" in names
