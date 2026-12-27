"""The detector interface -- the seam a real model plugs into.

Spec §11: "A real detector can be substituted without changes to tracking or
storage." That is the whole job of this module. Everything above it consumes
:class:`Detection` objects and never learns what produced them.

The interface is deliberately narrow. A detector is handed one frame from one
named camera and returns boxes. It does not know about the world frame, the
room's surfaces, tracking, or identity; those belong to layers that can be
tested without a GPU.

Which pixel represents the object?
----------------------------------
A detector returns a box; the geometry needs a point, and *which* point is not
a detail:

``centroid_px``
    The middle of the box. This is the right input for **triangulation**,
    where two cameras both see the object's centre and the rays should meet
    there.

``support_px``
    The bottom-centre of the box -- where the object meets whatever it is
    resting on. This is the right input for **surface intersection**, because
    the support-plane assumption is precisely that this point lies on the
    surface. Using the centroid there biases every single-view estimate away
    from the camera by half the object's apparent height, which for a mug on a
    far counter is a real number, not a rounding error.

Getting this backwards produces a small, consistent, easily-overlooked offset,
so the two are separate named properties rather than one "the point" that
different callers interpret differently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class Detection:
    """One object found in one frame of one camera.

    Pixel coordinates, because that is all a detector knows. Converting to the
    world frame is :mod:`perception.geometry`'s job and needs calibration this
    object has no access to.
    """

    camera_name: str
    label: str
    """The detector's class name, e.g. ``"glasses"``. Not an item identity.

    Spec §7: "The person wants *their* glasses, not any glasses." A class
    label cannot distinguish two similar objects; binding a detection to a
    registered item needs ``embedding`` and happens in the tracking layer.
    """
    score: float
    bbox_px: np.ndarray
    """``(x1, y1, x2, y2)`` in pixels, top-left origin, x right and y down."""
    timestamp: float
    """UTC epoch seconds, per spec §4."""
    embedding: np.ndarray | None = None
    """Appearance descriptor for instance identity, or ``None`` if unavailable.

    When this is missing or weak, spec §7 requires the track to stay
    unidentified rather than be bound to the wrong item.
    """
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        bbox = np.asarray(self.bbox_px, dtype=float).reshape(4)
        if not np.all(np.isfinite(bbox)):
            raise ValueError(f"bbox contains non-finite values: {bbox}")
        if bbox[2] < bbox[0] or bbox[3] < bbox[1]:
            raise ValueError(
                f"bbox must be (x1, y1, x2, y2) with x2>=x1 and y2>=y1, got {bbox}. "
                "A reversed box usually means an (x, y, w, h) format was passed "
                "through unconverted."
            )
        bbox.flags.writeable = False
        object.__setattr__(self, "bbox_px", bbox)
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(self, "timestamp", float(self.timestamp))
        if self.embedding is not None:
            embedding = np.asarray(self.embedding, dtype=float).reshape(-1)
            norm = float(np.linalg.norm(embedding))
            if norm > 0:
                # Stored L2-normalised so similarity is a plain dot product
                # and no caller has to remember to normalise first.
                embedding = embedding / norm
            embedding.flags.writeable = False
            object.__setattr__(self, "embedding", embedding)

    @property
    def centroid_px(self) -> np.ndarray:
        """Middle of the box. The correct input for triangulation."""
        return np.array(
            [
                (self.bbox_px[0] + self.bbox_px[2]) / 2.0,
                (self.bbox_px[1] + self.bbox_px[3]) / 2.0,
            ]
        )

    @property
    def support_px(self) -> np.ndarray:
        """Bottom-centre of the box: where the object meets its support.

        The correct input for single-view surface intersection -- but an
        approximate one, and the approximation is worth knowing about.

        A bounding box is the *axis-aligned hull* of the object's silhouette.
        Seen obliquely, an object with any height projects its base and its top
        to different image columns, so the hull's horizontal centre sits
        between them rather than above the contact point. The bottom edge is
        right; the centre is biased towards the top of the object, by roughly
        half the apparent horizontal offset between base and top.

        Measured in the synthetic room that is a couple of pixels for a
        0.08 m object on a far counter, and it grows with object height and
        with how obliquely the camera views it. It is small against the
        support-plane error that dominates single-view estimates, but it is a
        *bias*, not noise, so it does not average away over frames.

        Multi-camera triangulation avoids it entirely by using
        :attr:`centroid_px`, which is what the hull centre actually estimates.
        """
        return np.array(
            [(self.bbox_px[0] + self.bbox_px[2]) / 2.0, self.bbox_px[3]]
        )

    @property
    def width_px(self) -> float:
        return float(self.bbox_px[2] - self.bbox_px[0])

    @property
    def height_px(self) -> float:
        return float(self.bbox_px[3] - self.bbox_px[1])

    @property
    def apparent_size_px(self) -> float:
        """Geometric mean of the box's sides -- one number for "how big".

        The x-axis of spec §9's required recall-versus-apparent-size curve.
        Folded glasses from a 3 m ceiling occupy 15-20 px by this measure.
        """
        return float(np.sqrt(max(self.width_px, 0.0) * max(self.height_px, 0.0)))

    @property
    def area_px2(self) -> float:
        return float(max(self.width_px, 0.0) * max(self.height_px, 0.0))

    def iou(self, other: "Detection") -> float:
        """Intersection over union with another box, for matching and scoring."""
        ax1, ay1, ax2, ay2 = self.bbox_px
        bx1, by1, bx2, by2 = other.bbox_px
        overlap_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        overlap_h = max(0.0, min(ay2, by2) - max(ay1, by1))
        intersection = overlap_w * overlap_h
        union = self.area_px2 + other.area_px2 - intersection
        return float(intersection / union) if union > 0 else 0.0

    def similarity(self, other: "Detection") -> float | None:
        """Appearance similarity in [-1, 1], or ``None`` if either lacks one.

        ``None`` is not zero. A missing embedding means "no evidence", which
        spec §7 says must leave a track unidentified rather than force a
        binding; zero would mean "evidence of dissimilarity".
        """
        if self.embedding is None or other.embedding is None:
            return None
        return float(np.dot(self.embedding, other.embedding))


@runtime_checkable
class Detector(Protocol):
    """Anything that finds objects in a frame.

    Implementations: :class:`perception.detection.mock.MockDetector` for
    everything testable without a model, and an ONNX-backed detector in the
    final phase. Nothing above this layer may depend on which is in use.
    """

    @property
    def labels(self) -> tuple[str, ...]:
        """The class names this detector can produce."""
        ...

    def detect(self, frame, camera_name: str, timestamp: float) -> list[Detection]:
        """Find objects in one frame.

        ``frame`` is an HxWx3 BGR array for a real detector; the mock ignores
        it and reads ground truth instead. Returns detections in no particular
        order.
        """
        ...


def filter_by_score(detections, min_score: float) -> list[Detection]:
    """Drop detections below a confidence threshold."""
    return [d for d in detections if d.score >= min_score]


def non_max_suppress(detections, iou_threshold: float = 0.5) -> list[Detection]:
    """Greedy NMS within each class label.

    Most models do this internally, but a mock, a tiled/sliced inference run,
    or two overlapping crops can all produce duplicates, and a duplicate
    detection becomes a duplicate track, which becomes a second set of stored
    positions for one object.
    """
    kept: list[Detection] = []
    for detection in sorted(detections, key=lambda d: -d.score):
        if all(
            detection.iou(other) < iou_threshold
            for other in kept
            if other.label == detection.label
        ):
            kept.append(detection)
    return kept
