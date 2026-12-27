"""Perception server for the assistive-robot project.

Cameras in, timestamped item positions out. See ``PERCEPTION_SPEC.md``.

The package is layered so that each layer can be tested without the one below
it existing:

    geometry/   pixels <-> world coordinates, calibration, uncertainty
    storage/    timestamped, confidence-carrying record of where things are
    tracking/   per-frame detections -> stable object identities
    detection/  the detector interface and a mock implementation

Only ``detection`` ever needs a trained model, and only the concrete detector
backends inside it need anything heavier than numpy/scipy/opencv.
"""

__all__ = ["clock", "geometry"]
