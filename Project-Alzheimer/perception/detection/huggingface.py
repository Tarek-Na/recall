"""Real detectors, behind the interface the mock implements -- spec §3 stage 5.

Spec §11 asks that "a real detector can be substituted without changes to
tracking or storage". This module is the test of that claim: everything here
produces :class:`~perception.detection.base.Detection` objects, and nothing
above it learns that a neural network is involved.

Two kinds, because the object list splits cleanly in two:

:class:`ClosedVocabularyDetector`
    A model with a fixed class list -- DETR, YOLOS, RT-DETR, all COCO-trained.
    Fast and accurate on what it knows, and **COCO does not know glasses, keys
    or a wallet**. It covers ``cell phone``, ``remote``, ``book``, ``cup``,
    ``bottle``, ``scissors``: a real but partial answer, and partial in the
    unhelpful direction, since the phone is the item people lose least often.

:class:`OpenVocabularyDetector`
    OWLv2 by default, or OWL-ViT, prompted with text at inference time. Slower,
    but "eyeglasses" is a valid query, which is the half of the problem a
    closed-vocabulary model cannot reach at all.

Both are Apache-2.0. Ultralytics YOLO (AGPL-3.0) and YOLO-World (GPL-3.0) are
excluded by the licensing constraint in spec §2, not by their accuracy.

On embeddings
-------------
Instance identity (spec §7) needs an appearance descriptor per detection, and a
DETR-style model already computes one: the decoder's hidden state for the query
that produced the box. Taking it from the model is both cheaper than embedding
a crop separately and better grounded -- it is the representation the model
itself used to decide an object was there.

Getting at it requires decoding the raw outputs rather than calling the
processor's ``post_process_object_detection``, which returns boxes and scores
but discards which query each came from. :func:`decode_detr_style` does that
decode, and the embedding falls out of it for free.

The descriptor is still weak for small objects, and that is not a defect here.
A 17-pixel crop does not contain enough information to tell two similar pairs
of glasses apart whatever is run over it, which is why the tracking layer is
built to leave such tracks unidentified rather than guess.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import Detection, non_max_suppress

# COCO classes that correspond to things someone might mislay, mapped onto this
# project's vocabulary. Everything else the model reports is discarded: a
# detector that also finds sofas and people generates tracks for them, and the
# room is full of furniture that never moves.
COCO_ITEMS_OF_INTEREST = {
    "cell phone": "phone",
    "remote": "remote",
    "book": "book",
    "cup": "cup",
    "bottle": "bottle",
    "scissors": "scissors",
    "handbag": "bag",
    "backpack": "bag",
    "umbrella": "umbrella",
    "clock": "clock",
    "vase": "vase",
    "mouse": "mouse",
    "keyboard": "keyboard",
    "laptop": "laptop",
}

DEFAULT_OPEN_VOCABULARY_MODEL = "google/owlv2-base-patch16-ensemble"
"""OWLv2 B/16: the best of eight open-vocabulary detectors at finding small glasses.

Measured against LVIS's human labels (``experiments/colab/open_vocab_lvis.py``):
50% recall on glasses at 16 px, at one false alarm per twenty images. OWL-ViT
B/32, the previous default, never reaches 50% at any size.
"""

BENCHMARK_PROMPTS = {
    "eyeglasses": "glasses",
    "keys": "keys",
    "wallet": "wallet",
    "remote control": "remote",
    "mobile phone": "phone",
}
"""The prompts the benchmark measured, word for word.

"eyeglasses" rather than "glasses", which retrieves drinking glasses about as
readily as spectacles. Measured with this wording, seven of eight models called
none of 46 labelled tumblers eyeglasses.
"""

DEFAULT_PROMPTS = dict(BENCHMARK_PROMPTS)
"""What the system looks for by default: the five items the benchmark measured.

Hearing aids are deliberately absent. At 3 cm across they are 5-8 px from a
corner camera, far below the size at which any detector measured finds
anything, and a vocabulary entry that never fires is worse than none: it
reads as "not seen" rather than "cannot be seen".
"""

CALIBRATED_THRESHOLDS = {
    "owlv2-base-patch16-ensemble": {
        "glasses": ("eyeglasses", {0.01: 0.50991, 0.05: 0.29507, 0.2: 0.19538}),
        "keys": ("keys", {0.01: 0.57118, 0.05: 0.46560, 0.2: 0.37994}),
        "wallet": ("wallet", {0.01: 0.51968, 0.05: 0.38369, 0.2: 0.13201}),
        "remote": ("remote control", {0.01: 0.46640, 0.05: 0.33437, 0.2: 0.21166}),
        "phone": ("mobile phone", {0.01: 0.37936, 0.05: 0.31402, 0.2: 0.19273}),
    },
}
"""Score thresholds giving a known false-alarm rate, per checkpoint, item and prompt.

``{checkpoint: {label: (prompt, {false alarms per image: threshold})}}``, from
``results/open_vocab_lvis.json``. A threshold is only meaningful for the exact
checkpoint and prompt it was measured with, so anything else falls back to
``score_threshold``. The 0.01 column rests on two or three false alarms per
item and is correspondingly fragile.
"""

MEASURED_RECALL = {
    "owlv2-base-patch16-ensemble": {
        "glasses": 0.35, "keys": 0.06, "wallet": 0.20, "remote": 0.25, "phone": 0.38,
    },
}
"""Recall per item at one false alarm per twenty images, all sizes pooled (LVIS).

Pooled over sizes mostly below 22 px, so these rank the items rather than
predict a room. Used to warn about items a detector will rarely find: an
installation that registers keys should be told, not left to discover it.
"""
LOW_RECALL_WARNING = 0.10

MEASURED_MISS_CORRELATION_S = {"owlv2-base-patch16-ensemble": 60.0}
"""How long a miss on an unchanged scene persists, per checkpoint, in seconds.

From ``experiments/colab/miss_persistence.py`` (``results/miss_persistence.json``):
the same LVIS photograph shown six times with independent camera-like noise,
compression, flicker and a pixel of shake. Two looks at one item agreed with a
latent correlation of 0.96, a correlation time of 49-71 s per item at a 2 s
sweep (glasses 49, phone 51, remote 64, wallet 71); 44% of 12-16 px glasses were
missed in all six looks where independence predicts 3%. A *lower bound*: the
perturbations stand for frames seconds apart, and the part of the correlation
that is simply "hard from this view" lasts until the view changes.
"""
UNMEASURED_MISS_CORRELATION_S = 60.0
"""For any other checkpoint: the one measured figure, since assuming independence is known to be wrong."""

REFERENCE_IMAGE = "reference/grace_hopper.jpg"
REFERENCE_EXPECTATIONS = {
    "owlv2-base-patch16-ensemble": {"prompt": "eyeglasses", "box": (169.7, 168.6, 359.3, 231.5), "score": 0.266},
}
"""What each checkpoint finds in the reference photograph when it works.

Recorded from a run whose detections matched the benchmark's adapter to 0.0001
in score and half a pixel in box, and that adapter's boxes were in turn checked
against LVIS labels on a GPU. The next-best "eyeglasses" box scores 0.016, so
the expectation is unambiguous.

Note what the recorded score says about the default operating point: 0.266 is
*below* the 0.295 glasses threshold for one false alarm per twenty images. A
plainly visible pair of glasses, worn, in good light, would not be reported. The
tracker's multi-frame evidence and the 0.2 operating point are the answers to
that; the photographs of the real room will say which is needed.
"""
REFERENCE_MIN_IOU = 0.85
REFERENCE_SCORE_TOLERANCE = 0.05
"""Loose enough for FP16 and a different GPU; far tighter than any real breakage.

The failure this exists for -- MM-Grounding DINO under transformers 5.16.1 --
kept plausible scores and put boxes in the wrong place: IoU 0.34 on the
benchmark's own glasses image.
"""


class ReferenceCheckError(RuntimeError):
    """A detector that loaded but does not find what it should in the reference image."""


@dataclass(frozen=True)
class ReferenceCheck:
    passed: bool
    iou: float
    score: float
    expected_score: float
    detail: str


def checkpoint_name(model_name: str) -> str:
    """``google/owlv2-base-patch16-ensemble`` and ``models/owlv2-base-patch16-ensemble`` alike."""
    return str(model_name).replace("\\", "/").rstrip("/").split("/")[-1]


def to_pil(frame):
    """An HxWx3 BGR array -- the interface's convention -- as an RGB PIL image.

    The channel swap is not cosmetic. OpenCV hands out BGR, every one of these
    models was trained on RGB, and feeding one the other costs accuracy in a
    way that produces plausible-looking detections rather than an error.
    """
    from PIL import Image

    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 image, got shape {array.shape}")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array[:, :, ::-1])


def decode_detr_style(outputs, width: int, height: int, threshold: float):
    """Boxes, scores, class ids and *query indices* from a DETR-style model.

    Returns ``None`` if the outputs are not of that shape, so a caller can fall
    back to the processor's own post-processing.

    Written out rather than delegated because the query index is the whole
    point: it is what connects a box back to the decoder state that produced
    it, and the library's post-processing drops it.
    """
    logits = getattr(outputs, "logits", None)
    boxes = getattr(outputs, "pred_boxes", None)
    if logits is None or boxes is None or logits.ndim != 3 or boxes.ndim != 3:
        return None

    import torch

    # The final logit is DETR's "no object" class and is not a candidate.
    probabilities = logits.softmax(-1)[0, :, :-1]
    scores, class_ids = probabilities.max(-1)
    keep = scores > threshold
    if not bool(keep.any()):
        return [], [], [], []

    queries = torch.nonzero(keep).flatten()
    centre = boxes[0][keep]
    # cxcywh normalised to the image, which is what DETR predicts, into
    # absolute xyxy, which is what the Detection contract requires.
    cx, cy, w, h = centre.unbind(-1)
    absolute = torch.stack(
        [
            (cx - 0.5 * w) * width,
            (cy - 0.5 * h) * height,
            (cx + 0.5 * w) * width,
            (cy + 0.5 * h) * height,
        ],
        dim=-1,
    )
    return (
        absolute.detach().cpu().numpy(),
        scores[keep].detach().cpu().numpy(),
        class_ids[keep].detach().cpu().numpy(),
        queries.detach().cpu().numpy(),
    )


def _query_states(outputs):
    """One hidden state per detection query, or ``None`` if unavailable.

    ``last_hidden_state`` does not mean the same thing in every DETR-style
    model, and assuming it does is a silent error. In DETR it is the decoder's
    output: exactly one row per query. In YOLOS -- a plain ViT with detection
    tokens appended to the image patches -- it is the *whole* sequence: a class
    token, then one token per image patch, then the queries, last. At 640 px
    that is 1 + 1600 + 100 = 1701 rows, and indexing it from the front hands
    every detection the embedding of a patch in the image's top-left corner.

    Taking the trailing ``n_queries`` rows is right for both: for DETR it is
    the whole array. This was found by inspecting the ONNX export's output
    shapes, after the tests had passed -- they checked an embedding was
    *present* and normalised, not that it was the object's own.
    """
    state = getattr(outputs, "last_hidden_state", None)
    logits = getattr(outputs, "logits", None)
    if state is None:
        return None
    array = state[0].detach().cpu().numpy()
    if array.ndim != 2:
        return None
    if logits is not None and logits.ndim == 3:
        n_queries = int(logits.shape[1])
        if array.shape[0] < n_queries:
            return None
        array = array[-n_queries:]
    return array


@dataclass
class ClosedVocabularyDetector:
    """A COCO-trained detector (YOLOS, DETR, ...) behind the Detector protocol."""

    model_name: str = "hustvl/yolos-tiny"
    score_threshold: float = 0.30
    label_map: dict[str, str] = field(
        default_factory=lambda: dict(COCO_ITEMS_OF_INTEREST)
    )
    keep_unmapped: bool = False
    """If True, report classes outside ``label_map`` under their COCO name."""
    input_size_px: int | None = None
    """Override the shortest edge the processor resizes to, or ``None`` for its default.

    The single most consequential setting on this class. A detector's default
    resize is chosen for COCO, where objects are large; here it is what turns
    32-pixel glasses into 16-pixel glasses and drops expected recall from 0.44
    to 0.16 -- on the *measured* recall curve, not an assumed one. Raising it
    costs inference time roughly quadratically, which
    :mod:`experiments.inference_cost` measures on this machine.
    """
    device: str = "cpu"
    local_files_only: bool = False
    """Load only from the local cache, never contacting the Hub.

    Worth setting in a deployed system. Loading a cached model still asks
    whether a newer revision exists, so a perception server in someone's home
    would otherwise depend on an internet connection to start -- and on a slow
    link, stall waiting for one.
    """

    _model: object = field(default=None, repr=False)
    _processor: object = field(default=None, repr=False)

    def load(self) -> "ClosedVocabularyDetector":
        """Fetch and instantiate the model.

        Separate from ``__init__`` so that constructing a detector stays cheap
        and the cost of loading a few hundred megabytes is where a reader can
        see it.
        """
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        options = {"local_files_only": self.local_files_only}
        self._processor = AutoImageProcessor.from_pretrained(self.model_name, **options)
        self._model = AutoModelForObjectDetection.from_pretrained(
            self.model_name, **options
        )
        self._model.eval().to(self.device)
        torch.set_grad_enabled(False)
        return self

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def labels(self) -> tuple[str, ...]:
        if self._model is None:
            return tuple(sorted(set(self.label_map.values())))
        names = self._model.config.id2label.values()
        if self.keep_unmapped:
            return tuple(sorted({self.label_map.get(n, n) for n in names}))
        return tuple(sorted({self.label_map[n] for n in names if n in self.label_map}))

    def detect(self, frame, camera_name: str, timestamp: float) -> list[Detection]:
        if self._model is None:
            raise RuntimeError(f"{self.model_name} not loaded; call load() first")
        import torch

        image = to_pil(frame)
        options = {}
        if self.input_size_px is not None:
            # longest_edge generous so a 16:9 frame is limited by its short
            # side, which is what "resolution" means for a fixed camera.
            options["size"] = {
                "shortest_edge": self.input_size_px,
                "longest_edge": self.input_size_px * 2,
            }
        inputs = self._processor(images=image, return_tensors="pt", **options)
        inputs = inputs.to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs)

        decoded = decode_detr_style(
            outputs, image.width, image.height, self.score_threshold
        )
        states = _query_states(outputs)
        id2label = self._model.config.id2label

        if decoded is None:
            # Not a DETR-style model. Boxes still work; embeddings do not.
            processed = self._processor.post_process_object_detection(
                outputs,
                threshold=self.score_threshold,
                target_sizes=[(image.height, image.width)],
            )[0]
            boxes = processed["boxes"].detach().cpu().numpy()
            scores = processed["scores"].detach().cpu().numpy()
            class_ids = processed["labels"].detach().cpu().numpy()
            queries = [None] * len(scores)
        else:
            boxes, scores, class_ids, queries = decoded

        found: list[Detection] = []
        for box, score, class_id, query in zip(boxes, scores, class_ids, queries):
            coco_label = id2label[int(class_id)]
            if coco_label in self.label_map:
                label = self.label_map[coco_label]
            elif self.keep_unmapped:
                label = coco_label
            else:
                continue

            embedding = None
            if states is not None and query is not None and int(query) < len(states):
                embedding = states[int(query)]

            found.append(
                Detection(
                    camera_name=camera_name,
                    label=label,
                    score=float(score),
                    bbox_px=np.asarray(box, dtype=float),
                    timestamp=timestamp,
                    embedding=embedding,
                    metadata={
                        "model": self.model_name,
                        "coco_label": coco_label,
                        # Which decoder query produced this box. Kept because
                        # it is the only way to check, after the fact, that
                        # the embedding really is this object's own state.
                        "query_index": None if query is None else int(query),
                    },
                )
            )
        return found


def owl_target_size(model_type: str, width: int, height: int) -> tuple[int, int]:
    """The ``(height, width)`` an OWL model's normalised boxes are relative to.

    OWL-ViT stretches the frame to a square, so its boxes are fractions of the
    frame itself. OWLv2 instead *pads* the frame to a square -- bottom and right
    -- before resizing, so its boxes are fractions of that padded square.

    Current ``transformers`` already accounts for that: OWLv2's post-processing
    scales both axes by the longer side whatever target size it is handed, so
    for OWLv2 this function changes nothing today. It is kept because the
    square is correct under either convention, whereas the frame's own
    ``(height, width)`` is correct only while the library keeps doing the
    padding arithmetic itself. (An earlier version of this docstring claimed
    that passing ``(height, width)`` misplaced every box. That was inferred
    from the preprocessing, never measured, and is wrong for transformers
    5.6.2 and 5.16.1.)
    """
    if model_type == "owlv2":
        side = max(width, height)
        return side, side
    return height, width


PRECISIONS = ("float32", "float16")


@dataclass
class OpenVocabularyDetector:
    """OWLv2 or OWL-ViT, prompted with text -- the only path to glasses, keys and wallets.

    ``prompts`` maps the phrase handed to the model onto this project's label
    for it. The phrasing matters more than it looks, which is why the prompts
    are data rather than hard-coded.

    By default this is OWLv2 B/16 with the benchmark's prompts, and each item
    gets the threshold measured to give one false alarm per twenty images. That
    is also the operating point ``DetectorProfile.measured_per_item`` models,
    so the simulation and the real detector agree about how often each item is
    found. On loading, the detector runs itself over a reference photograph and
    refuses to start if the result is wrong.
    """

    model_name: str = DEFAULT_OPEN_VOCABULARY_MODEL
    prompts: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PROMPTS))
    false_alarms_per_image: float | None = 0.05
    """Which calibrated threshold to use per item: 0.01, 0.05 or 0.2.

    ``None`` switches calibration off and applies ``score_threshold`` to
    everything -- what a benchmark wants, to see every detection.
    """
    score_threshold: float = 0.08
    """For any prompt without a calibrated threshold.

    Much lower than a closed-vocabulary model's, and deliberately so: OWL
    scores are image-text similarities, not probabilities. A 0.3 threshold
    carried over from DETR finds essentially nothing with OWL-ViT, which looks
    exactly like a broken installation. With OWLv2 it lets through far more
    false alarms than the calibrated thresholds do, which is why detections
    record whether their threshold was calibrated.
    """
    device: str = "cpu"
    nms_iou: float | None = 0.5
    """Overlap above which a second box of the same label is dropped as a duplicate.

    OWLv2's post-processing keeps every box above threshold, and one object can
    raise several overlapping ones. Each duplicate the tracker cannot place
    starts a track of its own -- in the simulation, a duplicate on three
    detections in ten gave every item a second confirmed track. Only the
    lower-scoring boxes go, so recall is untouched and false alarms can only
    fall below the calibrated rate. ``None`` reproduces the raw output the
    benchmark calibrated against.
    """
    precision: str = "float32"
    """``"float16"`` on a GPU: half the memory, and measured on a T4 3.6 times as fast
    (109 ms a pass against 397) with recall at the operating point unchanged to
    within a percentage point on every item. Not on a CPU, where half precision
    is slower if it runs at all. The reference check at load is what confirms
    it on the GPU actually in use.
    """
    local_files_only: bool = False
    """Load only from the local cache, never contacting the Hub.

    Worth setting in a deployed system. Loading a cached model still asks
    whether a newer revision exists, so a perception server in someone's home
    would otherwise depend on an internet connection to start -- and on a slow
    link, stall waiting for one.
    """
    verify_on_load: bool = True
    """Check the loaded model against the reference photograph before trusting it.

    One inference at start-up -- about twenty seconds on the development
    laptop's CPU, under a second on a GPU. It exists because a broken library can produce confident
    boxes in the wrong places without raising anything.
    """

    reference_check: ReferenceCheck | None = field(default=None, init=False)
    """The result of the check at load; ``None`` if this checkpoint has no reference."""

    _model: object = field(default=None, repr=False)
    _processor: object = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {self.precision!r}")
        if self.precision == "float16" and self.device == "cpu":
            raise ValueError("float16 needs a GPU; on a CPU use float32")
        table = CALIBRATED_THRESHOLDS.get(checkpoint_name(self.model_name))
        if table and self.false_alarms_per_image is not None:
            measured = sorted({rate for _, rates in table.values() for rate in rates})
            if self.false_alarms_per_image not in measured:
                raise ValueError(
                    f"no thresholds measured at {self.false_alarms_per_image} false alarms per "
                    f"image for {checkpoint_name(self.model_name)}; measured: {measured}"
                )

    def load(self) -> "OpenVocabularyDetector":
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        options = {"local_files_only": self.local_files_only}
        self._processor = AutoProcessor.from_pretrained(self.model_name, **options)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_name, **options
        )
        self._model.eval().to(self.device)
        if self.precision != "float32":
            self._model = self._model.to(dtype=getattr(torch, self.precision))
        torch.set_grad_enabled(False)
        if self.verify_on_load:
            self.reference_check = self.verify()
            if self.reference_check is not None and not self.reference_check.passed:
                raise ReferenceCheckError(self.reference_check.detail)
        return self

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.prompts.values())))

    @property
    def miss_correlation_s(self) -> float:
        """How long this detector's misses persist; the tracker counts absence in these. See ``MEASURED_MISS_CORRELATION_S``."""
        return MEASURED_MISS_CORRELATION_S.get(checkpoint_name(self.model_name), UNMEASURED_MISS_CORRELATION_S)

    @property
    def thresholds(self) -> dict[str, tuple[float, bool]]:
        """For each prompt, the score it must reach and whether that threshold is calibrated."""
        table = {}
        if self.false_alarms_per_image is not None:
            table = CALIBRATED_THRESHOLDS.get(checkpoint_name(self.model_name), {})
        result = {}
        for phrase, label in self.prompts.items():
            prompt, rates = table.get(label, (None, {}))
            if prompt == phrase and self.false_alarms_per_image in rates:
                result[phrase] = (rates[self.false_alarms_per_image], True)
            else:
                result[phrase] = (self.score_threshold, False)
        return result

    def _infer(self, image, phrases: list[str], threshold: float) -> dict:
        import torch

        inputs = self._processor(text=[phrases], images=image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(getattr(torch, self.precision))
        with torch.no_grad():
            outputs = self._model(**inputs)
        if self.precision != "float32":
            # Boxes are decoded at full precision: the network is where half
            # precision saves time, and box arithmetic is not.
            for key, value in list(outputs.items()):
                if torch.is_tensor(value) and value.is_floating_point():
                    outputs[key] = value.float()
        model_type = getattr(self._model.config, "model_type", "")
        return self._processor.post_process_grounded_object_detection(
            outputs,
            threshold=threshold,
            target_sizes=[owl_target_size(model_type, image.width, image.height)],
        )[0]

    def detect(self, frame, camera_name: str, timestamp: float) -> list[Detection]:
        if self._model is None:
            raise RuntimeError(f"{self.model_name} not loaded; call load() first")

        image = to_pil(frame)
        phrases = list(self.prompts)
        limits = self.thresholds
        processed = self._infer(image, phrases, min(threshold for threshold, _ in limits.values()))

        found: list[Detection] = []
        for index in range(len(processed["scores"])):
            raw = processed["labels"][index]
            phrase = raw if isinstance(raw, str) else phrases[int(raw)]
            score = float(processed["scores"][index])
            threshold, calibrated = limits.get(phrase, (self.score_threshold, False))
            if score < threshold:
                continue
            found.append(
                Detection(
                    camera_name=camera_name,
                    label=self.prompts.get(phrase, phrase),
                    score=score,
                    bbox_px=np.asarray(
                        processed["boxes"][index].detach().cpu().numpy(), dtype=float
                    ),
                    timestamp=timestamp,
                    embedding=None,
                    metadata={
                        "model": self.model_name,
                        "prompt": phrase,
                        "threshold": threshold,
                        "calibrated": calibrated,
                    },
                )
            )
        if self.nms_iou is not None:
            found = non_max_suppress(found, iou_threshold=self.nms_iou)
        return found

    def verify(self) -> ReferenceCheck | None:
        """Run the reference photograph and compare with what this checkpoint should find.

        ``None`` when there is no recorded expectation for the checkpoint.
        """
        if self._model is None:
            raise RuntimeError(f"{self.model_name} not loaded; call load() first")
        expected = REFERENCE_EXPECTATIONS.get(checkpoint_name(self.model_name))
        if expected is None:
            return None
        from importlib.resources import files

        from PIL import Image

        with files(__package__).joinpath(REFERENCE_IMAGE).open("rb") as handle:
            image = Image.open(handle).convert("RGB")
        processed = self._infer(image, [expected["prompt"]], threshold=0.01)
        candidates = [
            (float(score), np.asarray(box.detach().cpu().numpy(), dtype=float))
            for score, box in zip(processed["scores"], processed["boxes"])
        ]
        if not candidates:
            return ReferenceCheck(False, 0.0, 0.0, expected["score"],
                                  f"{self.model_name} found no {expected['prompt']} at all in the "
                                  "reference photograph")
        score, box = max(candidates, key=lambda candidate: candidate[0])
        overlap = _box_iou(box, np.asarray(expected["box"], dtype=float))
        passed = overlap >= REFERENCE_MIN_IOU and abs(score - expected["score"]) <= REFERENCE_SCORE_TOLERANCE
        detail = (
            f"{self.model_name} on the reference photograph: best {expected['prompt']!r} box "
            f"{np.round(box, 1).tolist()} scoring {score:.3f}, against {list(expected['box'])} "
            f"scoring {expected['score']:.3f} when it works (IoU {overlap:.2f}). "
            + ("OK." if passed else
               "Refusing to trust it: a model or library version that moves boxes like this "
               "reports confident detections in the wrong places.")
        )
        return ReferenceCheck(passed, overlap, score, expected["score"], detail)


def _box_iou(a, b) -> float:
    overlap_w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = overlap_w * overlap_h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return float(intersection / union) if union > 0 else 0.0
