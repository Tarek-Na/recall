"""A detector that runs on the Iris Xe integrated GPU -- the accelerated path.

Behind the same :class:`~perception.detection.base.Detector` interface as every
other detector, so the tracker and storage cannot tell it apart from the
PyTorch one. That is spec §11's substitution claim applied a second time: once
to swap the mock for a real model, and now to swap the runtime underneath it.

Measured on this machine (``experiments/accelerator.py``), DETR-R50 on a
640x640 tile:

=========================  ========  ========  ==========  =========
runtime                    per pass  speed-up  found       exact box
=========================  ========  ========  ==========  =========
PyTorch, CPU               1.89 s    1.0x      145/145     reference
OpenVINO, CPU              0.72 s    2.6x      145/145     100%
OpenVINO, Iris Xe, FP32    0.43 s    4.4x      145/145     100%
OpenVINO, Iris Xe, FP16    0.20 s    9.4x      145/145     97%
=========================  ========  ========  ==========  =========

Sixteen real tiles; the cached run in ``results/accelerator.json``. Across
three runs the agreement figures were identical and the GPU figures stable --
FP32 at 4.2-4.4x, FP16 at 9.4-11.1x. The CPU runtimes were not: ONNX Runtime
went from slower than OpenVINO-on-CPU to faster between runs, so no ranking of
those two should be read into a single measurement.

Why FP32 is the default
-----------------------
FP16 is about twice as fast again and found every object on the tiles tested.
Its boxes moved slightly on 3% of detections, and on inspection those were all
large objects with no crisp edge -- dining tables, chairs, keyboards. That is
encouraging, and it is not yet evidence about the objects this system exists
for: those tiles contained very few small, well-defined items like glasses or
keys, which are exactly where a few pixels of box drift would matter most.

So FP32 -- proven identical to the original model -- is the default, and FP16
is one argument away for whoever measures it on the real item vocabulary.
Choosing the faster setting on the strength of evidence about sofas would be
the kind of unmeasured optimism this project has already had to retract twice.

Frames of other sizes
---------------------
The model is compiled for one static shape, which is what makes the GPU fast.
Tiles from :class:`~perception.detection.tiling.TiledDetector` match it
exactly. Anything else -- including the tiler's whole-frame pass for large
objects -- is letterboxed: scaled to fit, padded, and the boxes mapped back.
The padding is treated by the model as image content, since the export takes no
pixel mask; for the large objects the whole-frame pass exists to find, that
costs little.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .base import Detection
from .huggingface import COCO_ITEMS_OF_INTEREST, decode_detr_style, to_pil

PRECISIONS = {"f32", "f16"}


@dataclass
class OpenVINODetector:
    """An exported DETR-style model, run through OpenVINO."""

    onnx_path: Path
    model_name: str = "facebook/detr-resnet-50"
    """Whose image processor and class names to use. Must match the export."""
    device: str = "GPU"
    precision: str = "f32"
    """``"f32"`` (default, proven identical) or ``"f16"`` (faster; see module docs)."""
    input_px: int = 640
    score_threshold: float = 0.30
    label_map: dict[str, str] = field(default_factory=lambda: dict(COCO_ITEMS_OF_INTEREST))
    keep_unmapped: bool = False
    cache_dir: Path | None = None
    """Where compiled GPU kernels are kept between runs.

    Measured: roughly 20-50 s to compile from scratch, under 2 s from this cache. For a
    device that may be power-cycled in someone's home, leaving it unset means
    every restart is up to a minute of not watching the room.
    """
    local_files_only: bool = True

    _request: object = field(default=None, repr=False)
    _processor: object = field(default=None, repr=False)
    _id2label: dict = field(default_factory=dict, repr=False)
    _outputs: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {sorted(PRECISIONS)}, got {self.precision!r}")
        self.onnx_path = Path(self.onnx_path)

    def load(self) -> "OpenVINODetector":
        import openvino as ov
        from transformers import AutoConfig, AutoImageProcessor

        if not self.onnx_path.exists():
            raise FileNotFoundError(
                f"{self.onnx_path} does not exist; export the model first with "
                "perception.detection.export.export_to_onnx"
            )

        core = ov.Core()
        if self.device not in core.available_devices:
            raise RuntimeError(
                f"OpenVINO device {self.device!r} unavailable; have {core.available_devices}"
            )

        config: dict = {}
        if self.device == "GPU":
            config["INFERENCE_PRECISION_HINT"] = self.precision
            if self.cache_dir is not None:
                Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
                config["CACHE_DIR"] = str(self.cache_dir)

        graph = core.read_model(str(self.onnx_path))
        shape = list(graph.input(0).get_partial_shape().to_shape())
        if shape[-2:] != [self.input_px, self.input_px]:
            raise ValueError(
                f"{self.onnx_path} was exported for {shape[-2:]}, not "
                f"{self.input_px}x{self.input_px}"
            )

        compiled = core.compile_model(graph, self.device, config)
        self._request = compiled.create_infer_request()
        self._outputs = {port.get_any_name(): port for port in compiled.outputs}

        self._processor = AutoImageProcessor.from_pretrained(
            self.model_name, local_files_only=self.local_files_only
        )
        self._id2label = AutoConfig.from_pretrained(
            self.model_name, local_files_only=self.local_files_only
        ).id2label
        return self

    @property
    def is_loaded(self) -> bool:
        return self._request is not None

    @property
    def labels(self) -> tuple[str, ...]:
        if not self._id2label:
            return tuple(sorted(set(self.label_map.values())))
        names = self._id2label.values()
        if self.keep_unmapped:
            return tuple(sorted({self.label_map.get(n, n) for n in names}))
        return tuple(sorted({self.label_map[n] for n in names if n in self.label_map}))

    def _letterbox(self, frame):
        """Fit ``frame`` into the static input square. Returns ``(canvas, scale)``.

        Padded at the bottom and right, so mapping a box back needs only the
        scale -- no offset to get wrong.
        """
        import cv2

        height, width = frame.shape[:2]
        if (height, width) == (self.input_px, self.input_px):
            return frame, 1.0
        scale = self.input_px / max(height, width)
        resized = cv2.resize(
            frame,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        canvas = np.zeros((self.input_px, self.input_px, 3), dtype=frame.dtype)
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        return canvas, scale

    def detect(self, frame, camera_name: str, timestamp: float) -> list[Detection]:
        if self._request is None:
            raise RuntimeError(f"{self.onnx_path.name} not loaded; call load() first")
        import torch

        canvas, scale = self._letterbox(np.asarray(frame))
        pixel_values = self._processor(
            images=to_pil(canvas),
            return_tensors="np",
            size={"shortest_edge": self.input_px, "longest_edge": self.input_px * 2},
        )["pixel_values"].astype(np.float32)

        result = self._request.infer({"pixel_values": pixel_values})
        logits = result[self._outputs["logits"]]
        boxes = result[self._outputs["pred_boxes"]]

        class _Outputs:
            pass

        outputs = _Outputs()
        outputs.logits = torch.from_numpy(np.ascontiguousarray(logits))
        outputs.pred_boxes = torch.from_numpy(np.ascontiguousarray(boxes))
        decoded = decode_detr_style(outputs, self.input_px, self.input_px, self.score_threshold)
        if not decoded:
            return []
        box_px, scores, class_ids, queries = decoded

        states = None
        if "last_hidden_state" in self._outputs:
            hidden = result[self._outputs["last_hidden_state"]][0]
            n_queries = logits.shape[1]
            # Trailing rows: YOLOS prepends image-patch tokens, DETR does not.
            # See _query_states in perception.detection.huggingface.
            if hidden.shape[0] >= n_queries:
                states = hidden[-n_queries:]

        frame_height, frame_width = np.asarray(frame).shape[:2]
        found: list[Detection] = []
        for box, score, class_id, query in zip(box_px, scores, class_ids, queries):
            coco_label = self._id2label[int(class_id)]
            if coco_label in self.label_map:
                label = self.label_map[coco_label]
            elif self.keep_unmapped:
                label = coco_label
            else:
                continue

            # Back to the caller's frame, clipped: a box predicted partly over
            # the letterbox padding would otherwise extend past the image.
            x1, y1, x2, y2 = np.asarray(box, dtype=float) / scale
            x1, x2 = np.clip([x1, x2], 0, frame_width)
            y1, y2 = np.clip([y1, y2], 0, frame_height)
            if x2 <= x1 or y2 <= y1:
                continue

            found.append(
                Detection(
                    camera_name=camera_name,
                    label=label,
                    score=float(score),
                    bbox_px=np.array([x1, y1, x2, y2]),
                    timestamp=timestamp,
                    embedding=None if states is None else states[int(query)],
                    metadata={
                        "model": self.model_name,
                        "runtime": f"openvino-{self.device.lower()}-{self.precision}",
                        "coco_label": coco_label,
                        "query_index": int(query),
                    },
                )
            )
        return found
