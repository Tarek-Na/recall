"""Exporting a detector to ONNX, and checking the export is still the same model.

The point of exporting is to run the detector somewhere PyTorch cannot reach
efficiently -- here, Intel's OpenVINO runtime on the Iris Xe integrated GPU.
The risk of exporting is that it silently changes the model: an operator
traced wrongly, a precision drop that moves a score across a threshold, a
dynamic shape frozen at the wrong size. A faster detector that finds different
objects is not an optimisation, so :func:`compare_outputs` exists alongside
the export and nothing downstream should use an export it has not passed.

Why the input shape is fixed
----------------------------
Accelerators compile a model for a specific tensor shape, and integrated GPUs
in particular pay heavily for dynamic ones. This system happens to be ideal for
that: :class:`~perception.detection.tiling.TiledDetector` feeds the model
fixed-size tiles, so a single static 640x640 export serves every pass. The
design choice made for recall also turns out to be the one an accelerator
wants.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

OUTPUT_NAMES = ("logits", "pred_boxes", "last_hidden_state")


def load_detr_style(
    model_name: str,
    *,
    local_files_only: bool = True,
    attn_implementation: str | None = None,
):
    """The PyTorch model and its image processor, in inference mode.

    ``attn_implementation`` is passed through if given, but exporting does not
    need it. Switching DETR to eager attention was tried as a fix for its export
    failure and did not help -- ``eager_mask`` calls the same ``sdpa_mask`` that
    fails. :class:`_StaticMaskLengths` is what fixes it.
    """
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    processor = AutoImageProcessor.from_pretrained(
        model_name, local_files_only=local_files_only
    )
    options = {"local_files_only": local_files_only}
    if attn_implementation is not None:
        options["attn_implementation"] = attn_implementation
    model = AutoModelForObjectDetection.from_pretrained(model_name, **options)
    model.eval()
    torch.set_grad_enabled(False)
    return model, processor


class _StaticMaskLengths:
    """Make transformers' attention-mask builder traceable, for the export only.

    The failure this works around is specific and worth understanding, because
    it looks like a bug in the model rather than in the tracer. Under
    TorchScript tracing, a sequence length computed from a tensor's shape comes
    back as a *zero-dimensional tensor* rather than a Python int. transformers
    5.6 keeps a backwards-compatibility branch in ``sdpa_mask``: any tensor
    passed as ``q_length`` is assumed to be the deprecated ``cache_position``
    argument -- a 1-D tensor of positions -- and is indexed with ``.shape[0]``.
    A traced scalar is a tensor, so it takes that branch, and indexing the
    shape of a zero-dimensional tensor raises ``IndexError: tuple index out of
    range`` from deep inside the library.

    Switching to eager attention does not avoid it: ``eager_mask`` calls
    ``sdpa_mask`` internally. So the lengths are coerced to Python ints on the
    way in. That bakes them into the graph as constants -- which would be wrong
    for a dynamic-shape export and is exactly right for this one, whose input
    is fixed at a single tile size.

    Both routes to the function are patched: the module attribute, which
    ``eager_mask`` looks up at call time, and the registry that dispatches the
    default attention implementation, which holds its own direct reference.
    Everything is restored on exit, so the live model is never affected.
    """

    _LENGTHS = ("q_length", "kv_length", "q_offset", "kv_offset")

    def __enter__(self):
        import torch

        try:
            import transformers.masking_utils as masking
        except ImportError:  # older transformers: nothing to patch
            self._masking = None
            return self

        self._masking = masking
        self._original = masking.sdpa_mask
        original = self._original

        def static_sdpa_mask(*args, **kwargs):
            for name in self._LENGTHS:
                value = kwargs.get(name)
                if isinstance(value, torch.Tensor) and value.dim() == 0:
                    kwargs[name] = int(value)
            return original(*args, **kwargs)

        masking.sdpa_mask = static_sdpa_mask
        registry = getattr(masking, "ALL_MASK_ATTENTION_FUNCTIONS", None)
        self._registry_restore = {}
        if registry is not None:
            for key in list(registry.keys()):
                if registry[key] is original:
                    self._registry_restore[key] = original
                    registry[key] = static_sdpa_mask
        return self

    def __exit__(self, *exception):
        if self._masking is None:
            return False
        self._masking.sdpa_mask = self._original
        registry = getattr(self._masking, "ALL_MASK_ATTENTION_FUNCTIONS", None)
        for key, function in self._registry_restore.items():
            registry[key] = function
        return False


def export_to_onnx(
    model,
    path: Path,
    *,
    input_px: int = 640,
    opset: int = 17,
) -> Path:
    """Trace a DETR-style model to ONNX with a static ``1x3xNxN`` input.

    Exports the decoder's hidden state alongside the boxes and scores, because
    that is where the tracking layer's appearance embeddings come from -- an
    export that dropped it would leave every track unidentifiable.
    """
    import torch

    class _Outputs(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values):
            out = self.inner(pixel_values=pixel_values)
            return out.logits, out.pred_boxes, out.last_hidden_state

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, input_px, input_px)

    # The exporter puts a module into eval mode for tracing and then restores
    # the mode it found. A freshly constructed wrapper is in *training* mode --
    # the nn.Module default -- so restoring it calls .train(), which recurses
    # into the wrapped model. Exporting would leave the caller's detector in
    # training mode, with dropout live: DETR-R50's logits moved by 8.6 on the
    # same input, silently, after an export that had itself succeeded. Build
    # the wrapper in eval mode, and put the model back exactly as it was found.
    was_training = model.training
    wrapper = _Outputs(model).eval()
    try:
        with _StaticMaskLengths():
            torch.onnx.export(
                wrapper,
                (dummy,),
                str(path),
                input_names=["pixel_values"],
                output_names=list(OUTPUT_NAMES),
                opset_version=opset,
                dynamo=False,
            )
    finally:
        model.train(was_training)
    return path


def pixel_values_for(processor, tile_bgr, input_px: int = 640) -> np.ndarray:
    """The exact tensor every runtime is fed, so comparisons are like for like."""
    from .huggingface import to_pil

    image = to_pil(tile_bgr)
    tensor = processor(
        images=image,
        return_tensors="np",
        size={"shortest_edge": input_px, "longest_edge": input_px * 2},
    )["pixel_values"]
    return np.ascontiguousarray(tensor.astype(np.float32))


@dataclass(frozen=True)
class Agreement:
    """How closely an exported model reproduces the original.

    Two questions, deliberately kept apart because only one of them matters:

    **Was each object still found?** Same class, overlapping at IoU >= 0.5 --
    the standard criterion for a detection counting as a match. This is the
    gate. An object that disappears, or turns into a different class, is a
    real change in what the system can see.

    **Is each box exactly where it was?** IoU >= 0.9. Reported, not gated on.
    Measured on the Iris Xe at FP16, every detection "lost" by this stricter
    test was in fact still found -- same class, box shifted to IoU 0.52-0.88 --
    and every one was a large object with ill-defined edges: a dining table, a
    chair, a keyboard. Judging by IoU 0.9 alone reported 97% agreement and
    called the fastest runtime unusable, when it had lost nothing at all.
    """

    max_abs_logit_diff: float
    max_abs_box_diff: float
    detections_reference: int
    detections_found: int
    detections_exact: int
    min_found_iou: float | None = None
    """Weakest overlap among the objects that were still found."""
    moved_classes: tuple[str, ...] = ()
    """Class ids of objects still found but with a box that moved (IoU < 0.9).

    Kept so a report can say *which* objects jitter rather than asserting it.
    """

    @property
    def detection_agreement(self) -> float:
        """Fraction of the original's objects the export still finds.

        The number that matters. Raw tensor differences are informative, but a
        drift of 1e-3 in a logit is harmless unless it moves a detection across
        the threshold -- this is what says whether it did.
        """
        if self.detections_reference == 0:
            return 1.0
        return self.detections_found / self.detections_reference

    @property
    def box_agreement(self) -> float:
        """Fraction whose box is also essentially unmoved (IoU >= 0.9)."""
        if self.detections_reference == 0:
            return 1.0
        return self.detections_exact / self.detections_reference


def _decoded(logits, boxes, width, height, threshold):
    import torch

    from .huggingface import decode_detr_style

    class _Out:
        pass

    out = _Out()
    out.logits = torch.as_tensor(np.asarray(logits, dtype=np.float32))
    out.pred_boxes = torch.as_tensor(np.asarray(boxes, dtype=np.float32))
    result = decode_detr_style(out, width, height, threshold)
    return ([], [], [], []) if result is None else result


def compare_outputs(
    reference: dict,
    candidate: dict,
    *,
    width: int,
    height: int,
    threshold: float = 0.5,
    found_iou: float = 0.5,
    exact_iou: float = 0.9,
) -> Agreement:
    """Measure how faithfully ``candidate`` reproduces ``reference``.

    Both are ``{"logits": ..., "pred_boxes": ...}`` arrays from the same input.
    """
    from .base import Detection

    logit_diff = float(np.max(np.abs(reference["logits"] - candidate["logits"])))
    box_diff = float(np.max(np.abs(reference["pred_boxes"] - candidate["pred_boxes"])))

    def detections(outputs):
        boxes, scores, classes, _ = _decoded(
            outputs["logits"], outputs["pred_boxes"], width, height, threshold
        )
        return [
            Detection("x", str(int(c)), float(s), np.asarray(b, dtype=float), 0.0)
            for b, s, c in zip(boxes, scores, classes)
        ]

    wanted = detections(reference)
    got = detections(candidate)
    found = exact = 0
    found_ious = []
    moved = []
    for d in wanted:
        best = max((g.iou(d) for g in got if g.label == d.label), default=0.0)
        if best >= found_iou:
            found += 1
            found_ious.append(best)
            if best < exact_iou:
                moved.append(d.label)
        if best >= exact_iou:
            exact += 1
    return Agreement(
        logit_diff,
        box_diff,
        len(wanted),
        found,
        exact,
        min(found_ious) if found_ious else None,
        tuple(moved),
    )
