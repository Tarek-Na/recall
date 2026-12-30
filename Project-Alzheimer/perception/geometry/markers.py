"""Reading printed ArUco markers off camera frames.

Used at calibration, and afterwards by the drift check, which looks for the
permanent markers every few minutes to notice a camera that has been knocked.
It started life in :mod:`perception.simulation.render`, where it read markers
off rendered images; the live system needs the same thing on real frames.
"""

from __future__ import annotations

import numpy as np

DEFAULT_DICTIONARY = "DICT_4X4_50"
"""The ArUco family the markers are printed from. Must match the printout."""


class DuplicateMarkerError(ValueError):
    """The same marker id appears more than once in one image."""


def aruco_dictionary(name: str = DEFAULT_DICTIONARY):
    import cv2

    try:
        return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
    except AttributeError:
        raise ValueError(f"unknown ArUco dictionary {name!r}, e.g. {DEFAULT_DICTIONARY}") from None


def detect_markers(image, dictionary=None, *, perimeter_reference_px=None) -> dict[int, np.ndarray]:
    """ArUco corners from pixels, in whatever order the detector returns them.

    ``dictionary`` is a dictionary name such as ``"DICT_4X4_50"`` or an OpenCV
    dictionary object; the default is :data:`DEFAULT_DICTIONARY`.

    Refuses an image showing the same marker id twice. The obvious
    implementation -- a dict comprehension over the detections -- keeps whichever
    copy happens to come last and discards the other without a word. Measured
    with a second sheet printed with an id already in the layout, that silently
    paired one camera's view of the *stray* sheet with the real one's measured
    position; RANSAC rescued the pose that time only because five other
    markers outvoted it. With fewer markers in view it would not have. Printing
    an id twice is an easy mistake, and it has to be loud.
    """
    import cv2

    if dictionary is None or isinstance(dictionary, str):
        dictionary = aruco_dictionary(dictionary or DEFAULT_DICTIONARY)
    parameters = cv2.aruco.DetectorParameters()
    if perimeter_reference_px is not None:
        # OpenCV expresses the minimum contour perimeter as a fraction of the
        # longer image dimension. Preserve the pixel floor on larger streams.
        extent = max(image.shape[:2])
        parameters.minMarkerPerimeterRate *= min(1., perimeter_reference_px / extent)
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(grey)
    if ids is None:
        return {}
    found: dict[int, np.ndarray] = {}
    for corner_set, marker_id in zip(corners, ids.flatten()):
        marker_id = int(marker_id)
        if marker_id in found:
            raise DuplicateMarkerError(
                f"marker id {marker_id} appears more than once in this image; each id must "
                "be printed exactly once, or its corners cannot be paired with a position"
            )
        found[marker_id] = corner_set.reshape(4, 2).astype(float)
    return found
