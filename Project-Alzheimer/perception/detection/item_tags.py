"""Optional ArUco evidence for individually enrolled objects."""
import cv2
import numpy as np

from .base import Detection
from ..geometry.markers import aruco_dictionary, detect_markers


class ItemTagDetector:
    """Track tagged categories exclusively through decoded markers.

    The wrapped detector still handles all other categories. The descriptor
    indexes the enrolled marker, leaving item registration to the tracker.
    """

    def __init__(self, inner, tags, dictionary):
        self.inner = inner
        self.tags = tags
        self.dictionary = aruco_dictionary(dictionary)
        self.tagged_labels = {label for label, _ in tags.values()}
        self.labels = tuple(sorted(set(inner.labels) | self.tagged_labels))
        self.miss_correlation_s = getattr(inner, "miss_correlation_s", 0.)

    def detect(self, frame, camera_name, timestamp):
        found = [d for d in self.inner.detect(frame, camera_name, timestamp)
                 if d.label not in self.tagged_labels]
        # Keep the same minimum contour size as the 1280 px prototype even
        # when a higher-resolution stream makes the tag a smaller fraction.
        markers = detect_markers(frame, self.dictionary, perimeter_reference_px=1280)
        if not self.tags.keys() & markers.keys():
            # A blurred black border can disappear into the quiet zone. Try
            # one sharpened grayscale pass, still requiring a decoded ID.
            grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            smooth = cv2.GaussianBlur(grey, (0, 0), 1.5)
            sharpened = cv2.addWeighted(grey, 4., smooth, -3., 0.)
            markers = detect_markers(sharpened, self.dictionary, perimeter_reference_px=1280)
        for marker_id, corners in markers.items():
            if marker_id not in self.tags:
                continue
            label, code = self.tags[marker_id]
            centre = corners.mean(axis=0)
            radius = np.max(abs(corners - centre), axis=0)
            found.append(Detection(camera_name, label, 1., np.r_[centre-radius, centre+radius],
                                   timestamp, embedding=code,
                                   metadata={"visual_code": True, "marker_id": marker_id}))
        return found


def configure_tags(config, detector, specifications, registered_codes):
    """Keep calibration markers and per-item tags in separate ID ranges."""
    dictionary = aruco_dictionary(config.runtime.aruco_dictionary)
    reserved = set(config.marker_layout.placements) if config.marker_layout else set()
    items = {item.item_id: item for item in config.items}
    reference_labels = {items[key].label for key in registered_codes}
    tags = {}
    for index, spec in enumerate(specifications):
        item_id, sep, raw_id = spec.partition("=")
        if not sep or item_id not in items or item_id in registered_codes:
            raise ValueError("Use one ITEM_ID=MARKER_ID per registered item")
        item = items[item_id]
        if item.unique_in_home or item.label in reference_labels:
            raise ValueError("Tag enrollment requires a non-unique category without photo references")
        marker_id = int(raw_id)
        if marker_id in reserved or marker_id in tags or not 0 <= marker_id < len(dictionary.bytesList):
            raise ValueError("Choose a distinct marker ID outside the calibration layout")
        code = np.eye(len(specifications))[index]
        registered_codes[item_id] = code
        tags[marker_id] = (item.label, code)
    return ItemTagDetector(detector, tags, config.runtime.aruco_dictionary)
