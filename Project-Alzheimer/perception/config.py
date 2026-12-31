"""Loading and saving the room's configuration.

One JSON file describes an installation: the room, its horizontal surfaces,
the calibrated cameras, the marker layout used to calibrate them, and the
items the system should look for. ``config/room.example.json`` is a worked
example with every field filled in.

**Why JSON and not YAML.** Spec §2 says phase 1 must run on numpy, opencv and
scipy alone. YAML would mean a fourth dependency for no functional gain, and
this file is written by software (the calibration step persists poses into it)
at least as often as by hand.

**Validation is strict and loud.** A configuration error here is a silent
positional error everywhere downstream -- a camera pose off by a rotation, a
surface height typed in centimetres, a marker size measured from the PDF
rather than the printout. Every one of those produces a system that runs
perfectly and is wrong, so this module refuses to load anything it cannot make
sense of rather than filling in a plausible default.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .detection.huggingface import (
    DEFAULT_OPEN_VOCABULARY_MODEL,
    LOW_RECALL_WARNING,
    MEASURED_RECALL,
    OpenVocabularyDetector,
    checkpoint_name,
)
from .geometry.calibration import DEFAULT_DRIFT_BUDGET_PX, MarkerLayout
from .geometry.camera import Camera
from .geometry.estimator import PositionEstimator
from .geometry.markers import DEFAULT_DICTIONARY
from .geometry.surfaces import SupportSurface, SurfaceModel

CONFIG_VERSION = 1


@dataclass
class ItemConfig:
    """An item the system should look for."""

    item_id: str
    label: str
    display_name: str
    unique_in_home: bool = False
    """The installer's statement that the home holds no other object of this kind.

    The only way a detector without an appearance signal -- OWLv2 -- can answer
    for this specific item rather than for "a remote". Off by default, because
    it is a statement rather than evidence: a visitor's phone on the table would
    be reported as the person's. Refused for a label shared by two items.
    """

    aliases: tuple[str, ...] = ()
    size_m: tuple[float, float, float] | None = None

    def __post_init__(self):
        if not isinstance(self.aliases, (list, tuple)) or any(
                not isinstance(name, str) or not name.strip() for name in self.aliases):
            raise ValueError("aliases must be a list of nonempty names")
        self.aliases = tuple(dict.fromkeys(name.strip() for name in self.aliases))
        if self.size_m is not None:
            if not isinstance(self.size_m, (list, tuple)) or len(self.size_m) != 3 or not all(
                    type(value) in (int, float) and 0 < value <= 3.0 for value in self.size_m):
                raise ValueError("size_m must give three finite dimensions in metres, not centimetres, "
                                 "each greater than 0 and at most 3.0")
            self.size_m = tuple(float(value) for value in self.size_m)

    def to_dict(self) -> dict:
        data = {
            "item_id": self.item_id,
            "label": self.label,
            "display_name": self.display_name,
            "unique_in_home": self.unique_in_home,
            "aliases": list(self.aliases),
        }
        if self.size_m is not None:
            data["size_m"] = list(self.size_m)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ItemConfig":
        item_id = str(data["item_id"])
        return cls(
            item_id=item_id,
            label=str(data["label"]),
            display_name=str(data.get("display_name", item_id)),
            unique_in_home=_strict_bool(data.get("unique_in_home", False), "unique_in_home"),
            aliases=data.get("aliases", ()),
            size_m=data.get("size_m"),
        )


def _strict_bool(value, name: str) -> bool:
    # json gives real booleans; a quoted "false" is truthy in Python and would
    # silently switch the setting on.
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value


@dataclass
class DetectorConfig:
    """Which detector to run and how. Defaults: OWLv2 B/16 as benchmarked."""

    model: str = DEFAULT_OPEN_VOCABULARY_MODEL
    """A local folder of weights or a Hub id."""
    device: str = "cpu"
    precision: str = "float32"
    """``"float16"`` on a GPU; see :attr:`OpenVocabularyDetector.precision`."""
    false_alarms_per_image: float | None = 0.05
    prompts: dict[str, str] | None = None
    """Phrase -> label. ``None`` means the benchmark's prompts, whose thresholds are known."""
    score_threshold: float = 0.08
    nms_iou: float | None = 0.5
    """Overlap above which a second box of one label is dropped as a duplicate; ``null`` to keep every box."""
    local_files_only: bool = True
    """In someone's home the server must start without the internet."""
    verify_on_load: bool = True

    def __post_init__(self) -> None:
        if self.device != "cpu" and not (self.device == "cuda" or self.device.startswith("cuda:")):
            raise ValueError(f"detector device must be 'cpu', 'cuda' or 'cuda:N', got {self.device!r}")
        if self.nms_iou is not None and not 0.0 < self.nms_iou <= 1.0:
            raise ValueError(f"detector nms_iou must be in (0, 1] or null, got {self.nms_iou}")
        self.build()  # refuses an operating point nobody measured, before any weights load

    @property
    def labels(self) -> tuple[str, ...]:
        return self.build().labels

    def build(self) -> OpenVocabularyDetector:
        """The detector this describes, not yet loaded."""
        options = {
            "model_name": self.model,
            "device": self.device,
            "precision": self.precision,
            "false_alarms_per_image": self.false_alarms_per_image,
            "score_threshold": self.score_threshold,
            "nms_iou": self.nms_iou,
            "local_files_only": self.local_files_only,
            "verify_on_load": self.verify_on_load,
        }
        if self.prompts is not None:
            options["prompts"] = dict(self.prompts)
        return OpenVocabularyDetector(**options)

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "device": self.device,
            "precision": self.precision,
            "false_alarms_per_image": self.false_alarms_per_image,
            "prompts": self.prompts,
            "score_threshold": self.score_threshold,
            "nms_iou": self.nms_iou,
            "local_files_only": self.local_files_only,
            "verify_on_load": self.verify_on_load,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DetectorConfig":
        defaults = cls.__dataclass_fields__
        prompts = data.get("prompts")
        rate = data.get("false_alarms_per_image", defaults["false_alarms_per_image"].default)
        return cls(
            model=str(data.get("model", defaults["model"].default)),
            device=str(data.get("device", defaults["device"].default)),
            precision=str(data.get("precision", defaults["precision"].default)),
            nms_iou=(None if data.get("nms_iou", defaults["nms_iou"].default) is None
                     else float(data.get("nms_iou", defaults["nms_iou"].default))),
            false_alarms_per_image=None if rate is None else float(rate),
            prompts=None if prompts is None else {str(k): str(v) for k, v in prompts.items()},
            score_threshold=float(data.get("score_threshold", defaults["score_threshold"].default)),
            local_files_only=_strict_bool(data.get("local_files_only", True), "local_files_only"),
            verify_on_load=_strict_bool(data.get("verify_on_load", True), "verify_on_load"),
        )


@dataclass
class RuntimeConfig:
    """How the live system runs: where frames come from, how often, where results go."""

    streams: dict[str, int | str] = field(default_factory=dict)
    """Camera name -> a device index (``0``), a stream URL (``rtsp://...``) or a video file."""
    sweep_interval_s: float = 2.0
    """Seconds between detection sweeps. Household objects sit still for hours."""
    database: str = "data/items.sqlite"
    max_frame_age_s: float = 1.5
    """A frame older than this is not used.

    Two reasons. A frozen stream must not pass for a still room. And one sweep's
    frames are combined as if taken at one instant: a ray from a frame five
    seconds old, crossed with a fresh one, triangulates a moment that never
    happened. A live stream's newest frame is a fraction of a second old; a
    camera that stalls is left out of the sweep, which costs nothing, because a
    camera that did not look is not taken as evidence of anything.
    """
    drift_check_interval_s: float = 300.0
    drift_budget_px: float = DEFAULT_DRIFT_BUDGET_PX
    permanent_marker_ids: list[int] | None = None
    """Markers left on the walls for the drift check. ``None``: just the origin marker."""
    aruco_dictionary: str = DEFAULT_DICTIONARY
    max_inter_camera_skew_s: float | None = None
    """Optional maximum capture-time spread for cameras fused in one sweep."""
    max_consecutive_failures: int = 10
    """Consecutive sweep exceptions that stop the server."""

    def __post_init__(self) -> None:
        limit = self.max_consecutive_failures
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"runtime max_consecutive_failures must be a positive integer, got {limit!r}")
        skew = self.max_inter_camera_skew_s
        if skew is not None and (
            isinstance(skew, bool) or not isinstance(skew, (int, float))
            or not math.isfinite(skew) or skew <= 0
        ):
            raise ValueError("runtime max_inter_camera_skew_s must be finite and positive")
        for name, value in (("sweep_interval_s", self.sweep_interval_s),
                            ("max_frame_age_s", self.max_frame_age_s),
                            ("drift_check_interval_s", self.drift_check_interval_s),
                            ("drift_budget_px", self.drift_budget_px)):
            if not value > 0:
                raise ValueError(f"runtime {name} must be positive, got {value}")
        for camera, source in self.streams.items():
            if isinstance(source, bool) or not isinstance(source, (int, str)):
                raise ValueError(f"stream for {camera!r} must be a device index, a URL or a file, got {source!r}")

    def to_dict(self) -> dict:
        return {
            "streams": dict(self.streams),
            "sweep_interval_s": self.sweep_interval_s,
            "max_consecutive_failures": self.max_consecutive_failures,
            "database": self.database,
            "max_frame_age_s": self.max_frame_age_s,
            "drift_check_interval_s": self.drift_check_interval_s,
            "drift_budget_px": self.drift_budget_px,
            "permanent_marker_ids": self.permanent_marker_ids,
            "aruco_dictionary": self.aruco_dictionary,
            "max_inter_camera_skew_s": self.max_inter_camera_skew_s,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RuntimeConfig":
        defaults = cls()
        markers = data.get("permanent_marker_ids")
        return cls(
            streams={str(name): source for name, source in data.get("streams", {}).items()},
            sweep_interval_s=float(data.get("sweep_interval_s", defaults.sweep_interval_s)),
            max_consecutive_failures=data.get("max_consecutive_failures", defaults.max_consecutive_failures),
            database=str(data.get("database", defaults.database)),
            max_frame_age_s=float(data.get("max_frame_age_s", defaults.max_frame_age_s)),
            drift_check_interval_s=float(data.get("drift_check_interval_s", defaults.drift_check_interval_s)),
            drift_budget_px=float(data.get("drift_budget_px", defaults.drift_budget_px)),
            permanent_marker_ids=None if markers is None else [int(m) for m in markers],
            aruco_dictionary=str(data.get("aruco_dictionary", defaults.aruco_dictionary)),
            max_inter_camera_skew_s=data.get("max_inter_camera_skew_s"),
        )


@dataclass
class RoomConfig:
    """A complete installation: room, surfaces, cameras, markers, items."""

    name: str
    width_m: float
    depth_m: float
    height_m: float
    surfaces: SurfaceModel
    cameras: dict[str, Camera] = field(default_factory=dict)
    marker_layout: MarkerLayout | None = None
    items: list[ItemConfig] = field(default_factory=list)
    pixel_noise_px: float = 2.0
    detector: DetectorConfig | None = None
    runtime: RuntimeConfig | None = None

    def __post_init__(self) -> None:
        for dimension, value in (
            ("width_m", self.width_m),
            ("depth_m", self.depth_m),
            ("height_m", self.height_m),
        ):
            if value <= 0:
                raise ValueError(f"{dimension} must be positive, got {value}")

        floor_names = [s.name for s in self.surfaces if s.height_m == 0.0]
        if not floor_names:
            raise ValueError(
                "the surface model has no surface at height 0.0; every room needs "
                "a floor, and its absence means objects not on furniture cannot be "
                "located at all"
            )

        for surface in self.surfaces:
            if surface.height_m >= self.height_m:
                raise ValueError(
                    f"surface {surface.name!r} is at {surface.height_m} m, at or "
                    f"above the {self.height_m} m ceiling. Heights are in METRES "
                    "(spec §4) -- a value like 75 usually means centimetres were "
                    "entered by mistake."
                )

        labels = [item.label for item in self.items]
        for item in self.items:
            if item.unique_in_home and labels.count(item.label) > 1:
                raise ValueError(
                    f"item {item.item_id!r} is marked unique_in_home, but "
                    f"{labels.count(item.label)} items have the label {item.label!r}; "
                    "two of them cannot both be the only one"
                )

        if self.detector is not None:
            findable = set(self.detector.labels)
            for item in self.items:
                if item.label not in findable:
                    raise ValueError(
                        f"item {item.item_id!r} has label {item.label!r}, but the detector has no "
                        f"prompt for it (it looks for {sorted(findable)}). It would never be found, "
                        "and \"never found\" would be reported as \"not seen\"."
                    )

        if self.runtime is not None:
            # A stream for a camera with no calibration yet is normal while a room
            # is being calibrated one camera at a time: a warning, not an error.
            if self.runtime.permanent_marker_ids:
                if self.marker_layout is None:
                    raise ValueError("runtime permanent_marker_ids are set but there is no marker_layout")
                missing = sorted(set(self.runtime.permanent_marker_ids) - set(self.marker_layout.placements))
                if missing:
                    raise ValueError(f"permanent markers {missing} have no placement in marker_layout")

    def permanent_marker_ids(self) -> list[int]:
        """The markers the drift check looks for: those configured, else the origin marker."""
        if self.runtime is not None and self.runtime.permanent_marker_ids is not None:
            return list(self.runtime.permanent_marker_ids)
        if self.marker_layout is not None and self.marker_layout.origin_marker_id is not None:
            return [self.marker_layout.origin_marker_id]
        return []

    def warnings(self) -> list[str]:
        """Things that will not stop the system but that the installer must hear about."""
        notes = []
        if self.detector is not None:
            detector = self.detector.build()
            thresholds = detector.thresholds
            recall = MEASURED_RECALL.get(checkpoint_name(self.detector.model), {})
            for item in self.items:
                phrases = [p for p, label in detector.prompts.items() if label == item.label]
                if phrases and not any(thresholds[p][1] for p in phrases):
                    notes.append(
                        f"{item.item_id}: no calibrated threshold for {phrases} with "
                        f"{checkpoint_name(self.detector.model)}; its false-alarm rate is unmeasured"
                    )
                if item.label in recall and recall[item.label] < LOW_RECALL_WARNING:
                    notes.append(
                        f"{item.item_id}: the benchmark found only {recall[item.label]:.0%} of "
                        f"{item.label} at this operating point; do not rely on this detector for it"
                    )
            if not self.detector.local_files_only:
                notes.append("detector local_files_only is off: the server will need the internet to start")
        if self.runtime is not None:
            for name in sorted(set(self.cameras) - set(self.runtime.streams)):
                notes.append(f"{name} has no stream configured and will not be used")
            for name in sorted(set(self.runtime.streams) - set(self.cameras)):
                notes.append(f"{name} has a stream but no calibration and will not be used; "
                             f"calibrate it with python -m perception.calibrate")
        if self.runtime is not None and self.cameras:
            markers = self.permanent_marker_ids()
            if self.marker_layout is not None and markers:
                for name, camera in sorted(self.cameras.items()):
                    visible = any(camera.project(self.marker_layout.corners_world(m))[1].all() for m in markers)
                    if not visible:
                        notes.append(
                            f"{name} cannot see any permanent marker ({markers}), so a knocked camera "
                            "will not be noticed; give it one"
                        )
        for item in self.items:
            if item.unique_in_home:
                notes.append(
                    f"{item.item_id} is unique_in_home: any {item.label} seen alone will be reported "
                    "as this one"
                )
        return notes

    def estimator(self, **overrides) -> PositionEstimator:
        """Build the :class:`PositionEstimator` this configuration describes."""
        settings = {
            "cameras": self.cameras,
            "surface_model": self.surfaces,
            "pixel_noise_px": self.pixel_noise_px,
        }
        settings.update(overrides)
        return PositionEstimator(**settings)

    @property
    def is_calibrated(self) -> bool:
        return bool(self.cameras)

    def to_dict(self) -> dict:
        return {
            "config_version": CONFIG_VERSION,
            "room": {
                "name": self.name,
                "width_m": self.width_m,
                "depth_m": self.depth_m,
                "height_m": self.height_m,
            },
            "pixel_noise_px": self.pixel_noise_px,
            "surfaces": [surface.to_dict() for surface in self.surfaces],
            "cameras": [camera.to_dict() for camera in self.cameras.values()],
            "marker_layout": (
                self.marker_layout.to_dict() if self.marker_layout else None
            ),
            "items": [item.to_dict() for item in self.items],
            "detector": self.detector.to_dict() if self.detector else None,
            "runtime": self.runtime.to_dict() if self.runtime else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RoomConfig":
        version = int(data.get("config_version", CONFIG_VERSION))
        if version > CONFIG_VERSION:
            raise ValueError(
                f"configuration is version {version} but this code understands "
                f"version {CONFIG_VERSION}. Refusing to guess at fields it does "
                "not recognise."
            )

        room = data["room"]
        surfaces = SurfaceModel(
            tuple(SupportSurface.from_dict(item) for item in data["surfaces"])
        )
        cameras = {
            entry["name"]: Camera.from_dict(entry) for entry in data.get("cameras", [])
        }
        marker_layout = (
            MarkerLayout.from_dict(data["marker_layout"])
            if data.get("marker_layout")
            else None
        )
        return cls(
            name=str(room["name"]),
            width_m=float(room["width_m"]),
            depth_m=float(room["depth_m"]),
            height_m=float(room["height_m"]),
            surfaces=surfaces,
            cameras=cameras,
            marker_layout=marker_layout,
            items=[ItemConfig.from_dict(item) for item in data.get("items", [])],
            pixel_noise_px=float(data.get("pixel_noise_px", 2.0)),
            detector=DetectorConfig.from_dict(data["detector"]) if data.get("detector") else None,
            runtime=RuntimeConfig.from_dict(data["runtime"]) if data.get("runtime") else None,
        )

    def save(self, path: str | Path) -> None:
        """Write the configuration, including any newly solved camera poses."""
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "RoomConfig":
        """Read a configuration file, refusing anything malformed."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(
                f"no configuration at {file_path}. See config/room.example.json "
                "for a worked example."
            )
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{file_path} is not valid JSON: {error}") from error
        try:
            return cls.from_dict(data)
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"{file_path} is missing or has a malformed field: {error}"
            ) from error
