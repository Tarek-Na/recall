"""Hand-drawn boxes around the items in photographs of the real room.

The LVIS benchmark ranks detectors on other people's photographs, taken at eye
level, of glasses mostly being worn. What decides this installation is how a
detector does on pictures taken from where its cameras actually are. This is
the format for those: one JSON file beside each photograph, holding a box for
every item a person could see in it.

The labels record the photograph's SHA-256. A photo replaced after labelling --
retaken from a slightly different spot, say -- would otherwise keep boxes drawn
on a different picture, and every score computed from them would be quietly
wrong.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ITEMS = ("glasses", "keys", "wallet", "remote", "phone")
"""What gets labelled: the items the open-vocabulary benchmark measured."""

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
LABELS_SUFFIX = ".labels.json"
EDGE_TOLERANCE_PX = 1.0
"""How far a box may overhang the photograph before it is treated as a mistake."""


class LabelError(ValueError):
    """A labels file that cannot be trusted as written."""


class StaleLabelsError(LabelError):
    """The photograph changed after it was labelled."""


@dataclass(frozen=True)
class LabelledBox:
    label: str
    xyxy: tuple[float, float, float, float]
    """Corners in the original photograph's pixels: x1, y1, x2, y2."""


@dataclass
class PhotoLabels:
    image: str
    width: int
    height: int
    sha256: str
    boxes: list[LabelledBox] = field(default_factory=list)
    complete: bool = True
    """Every instance of every item in :data:`ITEMS` is boxed.

    Only complete photographs are used to count false alarms. On a photograph
    where someone boxed the glasses but not the phone, a detector that finds
    the phone would otherwise be charged with a false alarm for being right.
    Incomplete photographs still count towards recall.
    """
    notes: str = ""


def labels_path(image_path) -> Path:
    """Where a photograph's labels live: beside it, as ``<name>.<ext>.labels.json``.

    Keeping the extension in the name stops ``IMG_1.jpg`` and ``IMG_1.png``
    from sharing one labels file.
    """
    image_path = Path(image_path)
    return image_path.with_name(image_path.name + LABELS_SUFFIX)


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_photo(path) -> np.ndarray:
    """A photograph as an HxWx3 BGR array.

    Every part of the kit -- labeller, detector, review images -- loads through
    here, so all of them see exactly the same pixels. ``cv2.imread`` is avoided
    because it cannot open paths containing non-ASCII characters on Windows.
    """
    import cv2

    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"could not read {path} as an image")
    return image


def find_photos(folder) -> list[Path]:
    """Every photograph under ``folder``, in a stable order."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def camera_for(photo, root) -> str:
    """The camera position a photograph was taken from: its first subfolder under ``root``."""
    relative = Path(photo).relative_to(root)
    return relative.parts[0] if len(relative.parts) > 1 else ""


def new_labels(image_path) -> PhotoLabels:
    """Empty labels for a photograph, stamped with its size and checksum."""
    image = load_photo(image_path)
    height, width = image.shape[:2]
    return PhotoLabels(image=Path(image_path).name, width=width, height=height,
                       sha256=file_sha256(image_path))


def validate(labels: PhotoLabels) -> None:
    """Refuse labels that would silently corrupt a score."""
    for box in labels.boxes:
        if box.label not in ITEMS:
            raise LabelError(f"{labels.image}: unknown item {box.label!r}; expected one of {ITEMS}")
        x1, y1, x2, y2 = box.xyxy
        if not (x2 > x1 and y2 > y1):
            raise LabelError(f"{labels.image}: box {box.xyxy} is empty or reversed")
        if (x1 < -EDGE_TOLERANCE_PX or y1 < -EDGE_TOLERANCE_PX
                or x2 > labels.width + EDGE_TOLERANCE_PX or y2 > labels.height + EDGE_TOLERANCE_PX):
            raise LabelError(
                f"{labels.image}: box {box.xyxy} lies outside the {labels.width}x{labels.height} photograph"
            )


def save_labels(labels: PhotoLabels, image_path) -> Path:
    validate(labels)
    payload = {
        "image": labels.image,
        "width": labels.width,
        "height": labels.height,
        "sha256": labels.sha256,
        "complete": labels.complete,
        "notes": labels.notes,
        "boxes": [{"label": box.label, "xyxy": [round(float(v), 1) for v in box.xyxy]}
                  for box in labels.boxes],
    }
    path = labels_path(image_path)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_labels(image_path, check_image: bool = True) -> PhotoLabels | None:
    """A photograph's labels, or ``None`` if it has not been labelled.

    With ``check_image`` the photograph is re-hashed and a mismatch raises
    :class:`StaleLabelsError`.
    """
    path = labels_path(image_path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        labels = PhotoLabels(
            image=payload["image"],
            width=int(payload["width"]),
            height=int(payload["height"]),
            sha256=payload["sha256"],
            complete=bool(payload.get("complete", True)),
            notes=payload.get("notes", ""),
            boxes=[LabelledBox(box["label"], tuple(float(v) for v in box["xyxy"]))
                   for box in payload.get("boxes", [])],
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise LabelError(f"{path}: not a valid labels file ({error})") from error
    validate(labels)
    if check_image and file_sha256(image_path) != labels.sha256:
        raise StaleLabelsError(
            f"{Path(image_path).name} has changed since it was labelled; label it again"
        )
    return labels
