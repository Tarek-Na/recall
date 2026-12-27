"""A detector that needs no model, no GPU and no camera.

Spec §3 stage 4: "Detection interface + a mock -- so everything above is
testable without a model." This is what lets tracking and storage be built and
validated before any decision about which network to run.

It is not a stub that returns perfect boxes. A mock that never misses and
never lies would let tracking and storage pass their tests while being
completely unable to cope with a real detector, and the failure would only
surface at integration. So this one reproduces the failure modes that actually
matter here:

**Recall falls off with apparent size.** The dominant constraint in this
project. Folded glasses seen from a 3 m ceiling occupy 15-20 px, and that is
where current detectors stop working. :class:`DetectorProfile` models recall
as a function of apparent size so that camera placement can be reasoned about
before a model is chosen -- spec §9 says to measure this early because "it may
dictate camera placement".

**Appearance information degrades with size too.** A 15 px crop carries very
little of it. Spec §7 requires that a weak appearance signal leave a track
unidentified rather than bound to the wrong item, and that path is only
exercised if the mock can produce weak signals.

**Detectors also hallucinate.** A false-positive rate is included, because
spec §7 requires that a single spurious detection must not be promoted into a
tracked object.

**And they hallucinate the same thing twice.** Random false positives land
somewhere new each frame, which is the easy case. An open-vocabulary detector's
worst false alarms are not random: a black picture frame that reads as a phone
from one camera reads as a phone from that camera every frame. A
:class:`Confuser` is such a thing, and it is what the tracker's defences
against false positives were never designed to stop.

Every random choice comes from an injected ``numpy`` generator, so a failing
test fails the same way twice.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from ..geometry.camera import Camera
from .base import Detection

# Physical sizes in metres, longest dimension, for the objects this system
# exists to find. These set the apparent-size budget: at 3 m from a 1280 px
# 100-degree camera (f ~ 537 px), folded glasses subtend 537 * 0.14 / 3 ~ 25 px,
# and that is the *near* case.
TYPICAL_OBJECT_SIZES_M = {
    "glasses": 0.14,
    "keys": 0.08,
    "remote": 0.16,
    "phone": 0.15,
    "wallet": 0.11,
    "mug": 0.10,
    "book": 0.22,
    "hearing_aid": 0.03,
}


@dataclass(frozen=True)
class SceneObject:
    """One physical object in the synthetic scene, with known ground truth.

    ``position_world`` is the object's **resting point** -- the centre of its
    base, on whatever surface it sits on. Defining it this way rather than as
    the visual centre keeps it consistent with
    :attr:`~perception.detection.base.Detection.support_px`, which is the
    point the single-view surface intersection assumes lies on the surface.
    """

    item_id: str
    """The registered item this is, e.g. ``"dads_reading_glasses"``.

    Ground truth only. The detector never emits it -- recovering it is the
    instance-identity problem of spec §7.
    """
    label: str
    position_world: np.ndarray
    size_m: float = 0.12
    embedding: np.ndarray | None = None
    """This object's true appearance signature, for instance identity."""

    def __post_init__(self) -> None:
        position = np.asarray(self.position_world, dtype=float).reshape(3)
        position.flags.writeable = False
        object.__setattr__(self, "position_world", position)
        if self.embedding is not None:
            embedding = np.asarray(self.embedding, dtype=float).reshape(-1)
            embedding = embedding / max(float(np.linalg.norm(embedding)), 1e-12)
            embedding.flags.writeable = False
            object.__setattr__(self, "embedding", embedding)

    def moved_to(self, position_world) -> "SceneObject":
        """The same object at a new resting point."""
        return SceneObject(
            item_id=self.item_id,
            label=self.label,
            position_world=position_world,
            size_m=self.size_m,
            embedding=self.embedding,
        )

    @property
    def centre_world(self) -> np.ndarray:
        """The object's visual centre, half its height above its base."""
        return self.position_world + np.array([0.0, 0.0, self.size_m / 2.0])


@dataclass(frozen=True)
class RecallCurve:
    """Recall against apparent size: ``max_recall / (1 + exp(-k (size - half)))``.

    Note that ``size_at_half_recall_px`` is where recall reaches half of
    ``max_recall``, not 50%: with a ceiling of 0.77 it marks 38% recall.
    """

    size_at_half_recall_px: float
    recall_steepness: float
    max_recall: float

    def recall_at(self, apparent_size_px: float) -> float:
        exponent = -self.recall_steepness * (apparent_size_px - self.size_at_half_recall_px)
        return float(self.max_recall / (1.0 + np.exp(np.clip(exponent, -700.0, 700.0))))


OWLV2_B16_RECALL: Mapping[str, RecallCurve] = MappingProxyType({
    "glasses": RecallCurve(14.24, 0.2858, 0.7661),
    "phone": RecallCurve(29.65, 0.0722, 0.6912),
    "remote": RecallCurve(15.81, 0.2464, 0.4627),
    "wallet": RecallCurve(75.10, 0.0413, 0.6116),
    "keys": RecallCurve(43.17, 0.0765, 0.30),
})
"""OWLv2 B/16's recall per item, **measured against human labels**.

From ``experiments/colab/open_vocab_lvis.py``: LVIS validation photographs,
each object shrunk through six sizes and framed as a 1280x720 camera would
record it, with the threshold set to one false alarm per twenty images per
item. Results in ``results/open_vocab_lvis.json``; half precision measured the
same.

Two of these deserve less trust than the others. **Keys**: the fit pinned
``max_recall`` to its 0.30 lower bound, so the true ceiling is lower still and
this curve *overstates* keys -- measured recall stayed at or below 17% for every
size up to 75 px. **Wallet**: 29 labelled wallets, shrunk six ways; a small
sample. And every curve comes from eye-level photographs, not a ceiling camera.
"""

OWLV2_OPERATING_POINT_FALSE_ALARMS_PER_ITEM = 0.05
"""False alarms per image, per prompted item, at the threshold those curves assume."""


@dataclass(frozen=True)
class DetectorProfile:
    """How good the pretended detector is, as a function of apparent size.

    The defaults are **measured against human labels**, and have been replaced
    twice as the measurement improved:

    ========================  =========  ===============  =================
    parameter                 guessed    DETR-R50 [#]_    OWLv2 B/16 [#]_
    ========================  =========  ===============  =================
    ``size_at_half_recall``   18 px      30 px            **14.2 px**
    ``recall_steepness``      0.30       0.10             **0.29**
    ``max_recall``            0.97       0.82             **0.77**
    ========================  =========  ===============  =================

    .. [#] ``experiments/recall_curve.py``: relative recall over COCO classes,
       on the laptop's CPU. DETR-R50 cannot name glasses at all.
    .. [#] ``experiments/colab/open_vocab_lvis.py``: glasses against LVIS's
       human labels on a GPU, at one false alarm per twenty images.

    The default curve is OWLv2 B/16's for **glasses**, the item this system is
    built around, and it applies to every label. That flatters keys badly: use
    :meth:`measured_per_item` wherever keys, wallets or phones matter, which
    gives each item its own measured curve.

    Setting the flat fields -- ``max_recall=1.0`` to take detection out of a
    test, say -- affects exactly the labels without an entry in
    ``label_curves``, which by default is all of them.
    """

    size_at_half_recall_px: float = 14.24
    """Apparent size at which recall reaches half of ``max_recall``.

    Not 50% recall: with the default ceiling of 0.77, recall here is 38%, and
    50% arrives at about 16 px. Measured on OWLv2 B/16 for glasses; DETR-R50's
    curve, which this replaced, put the midpoint at 30 px, and a guess before
    that at 18 px.
    """
    recall_steepness: float = 0.2858
    """How sharply recall transitions. Larger is a sharper cliff.

    For one item it is steep; DETR-R50's measured 0.10 was shallow because that
    curve pooled classes of very different difficulty -- a keyboard survives
    shrinking that a spoon does not.
    """
    max_recall: float = 0.7661
    """Recall for a large, unambiguous object at the measured operating point.

    Below 1.0 partly because the threshold is set for one false alarm per
    twenty images, and a threshold strict enough for that misses some large
    objects too.
    """
    min_detectable_px: float = 6.0
    """Below this, nothing is ever found."""

    label_curves: Mapping[str, RecallCurve] = field(
        default_factory=lambda: MappingProxyType({})
    )
    """Per-label curves; labels without one use the flat fields above."""

    localisation_noise_px: float = 1.5
    """Per-coordinate standard deviation of box-corner error."""
    score_noise: float = 0.05
    false_positive_rate: float = 0.02
    """Expected spurious detections per camera per frame, across all labels."""
    false_positive_size_px: float = 22.0

    embedding_dim: int = 32
    embedding_noise: float = 0.12
    """Appearance noise for a large object; small crops get much more."""
    embedding_size_ref_px: float = 40.0
    """Apparent size above which appearance is as good as it gets."""

    miss_correlation_s: float = 0.0
    """How long the detector stays right or wrong about one object from one camera, in seconds.

    0 is the old behaviour: every frame an independent draw. Above it, each
    camera and object share a hidden state that drifts with this time constant,
    and the object is found when that state is under its recall -- so the
    long-run rate is exactly the measured recall, but misses arrive in runs, as
    they do when a real detector stares at an unchanged scene (the same glint,
    the same angle, a score sitting just under threshold). **No value of it has
    been measured**; it is the knob for asking how much correlation the
    absence logic survives. Seconds rather than frames, so changing the sweep
    rate does not change how long the detector stays wrong.
    """

    person_recall: float = 0.95
    """Chance, per camera per frame, that a person in view gets a ``person`` box.

    **Assumed, not measured.** A standing adult is hundreds of pixels tall from
    any corner of this room, far from the small-object cliff, so it is set
    high; it has not been measured for OWLv2 on ceiling views. A missed person
    is the case that matters: the camera then counts as having looked.
    """

    @classmethod
    def measured_per_item(cls, **overrides) -> "DetectorProfile":
        """OWLv2 B/16 as measured: a curve per item, and false alarms to match.

        The curves hold at one false alarm per twenty images *per item*, so a
        detector prompted for all five items raises about a quarter of a false
        alarm per frame -- more than twelve times the flat profile's default,
        which was never tied to an operating point. Pretending otherwise would
        test the tracker against a detector that does not exist.
        """
        options = {
            "label_curves": OWLV2_B16_RECALL,
            "false_positive_rate": OWLV2_OPERATING_POINT_FALSE_ALARMS_PER_ITEM * len(OWLV2_B16_RECALL),
        }
        options.update(overrides)
        return cls(**options)

    def curve_for(self, label: str | None = None) -> RecallCurve:
        """The recall curve this profile applies to ``label``."""
        if label is not None and label in self.label_curves:
            return self.label_curves[label]
        return RecallCurve(self.size_at_half_recall_px, self.recall_steepness, self.max_recall)

    def recall_at(self, apparent_size_px: float, label: str | None = None) -> float:
        """Probability of finding an object of this apparent size.

        A logistic in size, floored at zero below ``min_detectable_px``. The
        shape is what matters: recall does not degrade gracefully, it falls
        off a cliff, and the cliff sits right where this project's objects
        live.
        """
        if apparent_size_px < self.min_detectable_px:
            return 0.0
        return self.curve_for(label).recall_at(apparent_size_px)

    def score_at(self, apparent_size_px: float, label: str | None = None) -> float:
        """Confidence a real detector would report for this apparent size."""
        return float(np.clip(0.35 + 0.6 * self.recall_at(apparent_size_px, label), 0.0, 1.0))

    def embedding_noise_at(self, apparent_size_px: float) -> float:
        """Appearance noise grows as the crop shrinks.

        A 15 px crop of a pair of glasses contains almost no distinguishing
        detail, so the embedding it yields is close to useless. This is why
        spec §7's "leave it unidentified" path is not hypothetical.
        """
        ratio = max(apparent_size_px, 1.0) / self.embedding_size_ref_px
        return float(self.embedding_noise / np.clip(ratio, 0.15, 1.0))


@dataclass(frozen=True)
class Confuser:
    """Something in the room that the detector repeatedly mistakes for an item.

    A picture frame taken for a phone, a black coaster for a wallet. It sits
    still, so its false detections agree with each other the way a real
    object's do; and it is often confusing only from some angles, so it may
    fool one camera and not the next.
    """

    name: str
    label: str
    """What it is mistaken for."""
    position_world: np.ndarray
    size_m: float = 0.15
    cameras: tuple[str, ...] | None = None
    """The cameras it fools; ``None`` for every camera that can see it."""
    rate: float = 0.5
    """Chance, per frame, that a camera it fools reports it."""

    def __post_init__(self) -> None:
        position = np.asarray(self.position_world, dtype=float).reshape(3)
        position.flags.writeable = False
        object.__setattr__(self, "position_world", position)
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError(f"rate must be in [0, 1], got {self.rate}")


def apparent_size_px(camera: Camera, position_world, size_m: float) -> float:
    """How many pixels across an object of a given physical size appears.

    ``f * size / distance``, the thin-lens relation that connects camera
    placement to detectability. This is the function that turns "mount the
    cameras in the ceiling corners" into "and therefore the glasses are 16 px
    and will not be found".
    """
    point = np.asarray(position_world, dtype=float).reshape(3)
    in_camera = camera.pose.world_to_camera(point)[0]
    depth = float(in_camera[2])
    if depth <= 1e-6:
        return 0.0
    focal = (camera.intrinsics.fx + camera.intrinsics.fy) / 2.0
    return float(focal * float(size_m) / depth)


def random_embedding(rng: np.random.Generator, dim: int = 32) -> np.ndarray:
    """A random unit appearance vector, for giving scene objects identities."""
    vector = rng.normal(size=dim)
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


@dataclass
class MockDetector:
    """A detector backed by ground truth and a behaviour profile.

    Satisfies :class:`~perception.detection.base.Detector`, so tracking and
    storage cannot tell it from a real model. ``detect`` ignores its ``frame``
    argument entirely -- there are no images here.
    """

    cameras: dict[str, Camera]
    objects: list[SceneObject] = field(default_factory=list)
    profile: DetectorProfile = field(default_factory=DetectorProfile)
    confusers: list[Confuser] = field(default_factory=list)
    """Things mistaken for items, again and again. Reported even when ``perfect``."""
    people: list = field(default_factory=list)
    """People in the room, each with ``blocks(camera, point)`` and ``bbox_px(camera)``.

    See :class:`~perception.simulation.SimulatedPerson`. An object a person
    stands in front of is not found by that camera, and each person in view is
    reported as an anonymous ``person`` box: no appearance embedding, nothing
    that could tell one person from another.
    """
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    _miss_state: dict = field(default_factory=dict, repr=False)
    """(camera, item_id) -> (timestamp, hidden state), for ``miss_correlation_s``."""
    perfect: bool = False
    """Disable every failure mode: always detect, no noise, no false positives.

    For tests that are about something else and need detection not to be the
    variable.
    """

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(sorted({obj.label for obj in self.objects}))

    @property
    def miss_correlation_s(self) -> float:
        """How long this detector's misses persist, for the tracker to count absence in."""
        return self.profile.miss_correlation_s

    def set_objects(self, objects) -> None:
        """Replace the scene. Used to move objects between frames."""
        self.objects = list(objects)

    def move(self, item_id: str, position_world) -> None:
        """Move one object to a new resting point.

        A moved object is a new view, so the detector's luck with it starts afresh.
        """
        self._miss_state = {key: value for key, value in self._miss_state.items() if key[1] != item_id}
        self.objects = [
            obj.moved_to(position_world) if obj.item_id == item_id else obj
            for obj in self.objects
        ]

    def remove(self, item_id: str) -> None:
        """Take an object out of the scene -- someone pocketed it.

        Spec §6: disappearance is the most valuable event in the system, so
        being able to stage one is essential.
        """
        self.objects = [obj for obj in self.objects if obj.item_id != item_id]

    # -- the Detector interface -------------------------------------------

    def detect(self, frame, camera_name: str, timestamp: float) -> list[Detection]:
        """Find objects in one camera's view. ``frame`` is ignored."""
        try:
            camera = self.cameras[camera_name]
        except KeyError:
            raise KeyError(
                f"no camera named {camera_name!r}; have {sorted(self.cameras)}"
            ) from None

        detections = [
            detection
            for obj in self.objects
            if (detection := self._detect_one(camera, obj, timestamp)) is not None
        ]
        for confuser in self.confusers:
            if confuser.cameras is not None and camera_name not in confuser.cameras:
                continue
            if self.rng.random() >= confuser.rate:
                continue
            stand_in = SceneObject(f"confuser:{confuser.name}", confuser.label, confuser.position_world,
                                   confuser.size_m)
            detection = self._detect_one(camera, stand_in, timestamp, recall=1.0)
            if detection is not None:
                detection.metadata.update(truth_item_id=None, truth_confuser=confuser.name)
                detections.append(detection)

        if not self.perfect and self.profile.false_positive_rate > 0:
            detections.extend(self._false_positives(camera, timestamp))
        detections.extend(self._people(camera, timestamp))
        return detections

    def detect_all(self, timestamp: float) -> dict[str, list[Detection]]:
        """Run every camera for one instant. The shape the tracker consumes."""
        return {
            name: self.detect(None, name, timestamp) for name in self.cameras
        }

    # -- internals ---------------------------------------------------------

    def _detect_one(
        self, camera: Camera, obj: SceneObject, timestamp: float, recall: float | None = None
    ) -> Detection | None:
        base_px, base_visible = camera.project_one(obj.position_world)
        top_px, _ = camera.project_one(
            obj.position_world + np.array([0.0, 0.0, obj.size_m])
        )
        if not base_visible or not np.all(np.isfinite(top_px)):
            return None
        if any(person.blocks(camera, obj.centre_world) for person in self.people):
            return None

        size_px = apparent_size_px(camera, obj.centre_world, obj.size_m)

        if not self.perfect and recall is None:
            chance = self.profile.recall_at(size_px, obj.label)
            if self.profile.miss_correlation_s > 0:
                if not self._correlated_find(camera.name, obj.item_id, chance, timestamp):
                    return None
            elif self.rng.random() > chance:
                return None

        # Build the box from the projected base and top, so that the box's
        # bottom edge really is the object's contact point with its surface.
        centre_x = (float(base_px[0]) + float(top_px[0])) / 2.0
        y_low, y_high = sorted((float(base_px[1]), float(top_px[1])))
        half_width = max(size_px, 1.0) / 2.0
        bbox = np.array([centre_x - half_width, y_low, centre_x + half_width, y_high])
        # A flat object projects to near-zero height; give it at least the
        # apparent width so the box is not degenerate.
        if bbox[3] - bbox[1] < 1.0:
            centre_y = (bbox[1] + bbox[3]) / 2.0
            bbox[1], bbox[3] = centre_y - half_width, centre_y + half_width

        score = 1.0
        embedding = obj.embedding
        if not self.perfect:
            bbox = bbox + self.rng.normal(0.0, self.profile.localisation_noise_px, size=4)
            if bbox[2] < bbox[0]:
                bbox[[0, 2]] = bbox[[2, 0]]
            if bbox[3] < bbox[1]:
                bbox[[1, 3]] = bbox[[3, 1]]
            score = float(
                np.clip(
                    self.profile.score_at(size_px, obj.label)
                    + self.rng.normal(0.0, self.profile.score_noise),
                    0.01,
                    1.0,
                )
            )
            if embedding is not None:
                noise = self.rng.normal(
                    0.0, self.profile.embedding_noise_at(size_px), size=embedding.shape
                )
                embedding = embedding + noise

        return Detection(
            camera_name=camera.name,
            label=obj.label,
            score=score,
            bbox_px=bbox,
            timestamp=timestamp,
            embedding=embedding,
            metadata={
                # Ground truth, for scoring the pipeline in experiments. A real
                # detector cannot supply these; nothing in the production path
                # may read them.
                "truth_item_id": obj.item_id,
                "truth_position_world": obj.position_world.copy(),
                "truth_apparent_size_px": size_px,
            },
        )

    def _correlated_find(self, camera_name: str, item_id: str, chance: float, timestamp: float) -> bool:
        """Whether a correlated detector finds this object now. See ``miss_correlation_s``.

        A Gaussian AR(1) state per camera and object, decaying as
        ``exp(-dt / miss_correlation_s)``; found when its normal CDF is under
        ``chance``, which keeps the long-run rate at ``chance`` exactly.
        """
        key = (camera_name, item_id)
        previous = self._miss_state.get(key)
        if previous is None:
            state = float(self.rng.standard_normal())
        else:
            elapsed = max(0.0, float(timestamp) - previous[0])
            rho = math.exp(-elapsed / self.profile.miss_correlation_s)
            state = rho * previous[1] + math.sqrt(1.0 - rho * rho) * float(self.rng.standard_normal())
        self._miss_state[key] = (float(timestamp), state)
        return 0.5 * (1.0 + math.erf(state / math.sqrt(2.0))) < chance

    def _people(self, camera: Camera, timestamp: float) -> list[Detection]:
        found = []
        for person in self.people:
            bbox = person.bbox_px(camera)
            if bbox is None:
                continue
            if not self.perfect and self.rng.random() >= self.profile.person_recall:
                continue
            found.append(Detection(camera_name=camera.name, label="person", score=0.9, bbox_px=bbox,
                                   timestamp=timestamp, metadata={"truth_item_id": None, "truth_person": True}))
        return found

    def _false_positives(self, camera: Camera, timestamp: float) -> list[Detection]:
        count = self.rng.poisson(self.profile.false_positive_rate)
        if count == 0 or not self.objects:
            return []
        labels = self.labels
        spurious: list[Detection] = []
        for _ in range(int(count)):
            size = max(self.profile.false_positive_size_px, 2.0)
            centre_x = self.rng.uniform(size, camera.intrinsics.width - size)
            centre_y = self.rng.uniform(size, camera.intrinsics.height - size)
            spurious.append(
                Detection(
                    camera_name=camera.name,
                    label=str(self.rng.choice(labels)),
                    score=float(self.rng.uniform(0.30, 0.60)),
                    bbox_px=np.array(
                        [
                            centre_x - size / 2,
                            centre_y - size / 2,
                            centre_x + size / 2,
                            centre_y + size / 2,
                        ]
                    ),
                    timestamp=timestamp,
                    embedding=random_embedding(self.rng, self.profile.embedding_dim),
                    metadata={"truth_item_id": None},
                )
            )
        return spurious
