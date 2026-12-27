"""Optional anonymous person boxes and a local visual vocabulary for textured items.

Each dimension represents a reference crop. The detector never sees an item ID.
Matching needs multiple geometrically consistent SIFT landmarks and abstains on
ties. Small or untextured objects will usually produce no evidence.
"""
from dataclasses import replace

import cv2
import numpy as np


def fingerprints(frame, *, required=False):
    if frame is not None and min(frame.shape[:2]) >= 40:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        points, desc = cv2.SIFT_create(nfeatures=300).detectAndCompute(gray, None)
        if desc is not None and len(points) >= 8:
            return np.float32([p.pt for p in points]), desc
    if required:
        raise ValueError("Reference needs a larger, detailed crop with distinctive landmarks")
    return None


def matches(reference, crop):
    if reference is None or crop is None:
        return False
    src, a = reference
    dst, b = crop
    pairs = cv2.BFMatcher().knnMatch(a, b, k=2)
    good = [m for m, n in pairs if m.distance < .7 * n.distance]
    if len({m.trainIdx for m in good}) < 8:
        return False
    points = np.float32([src[m.queryIdx] for m in good])
    found = np.float32([dst[m.trainIdx] for m in good])
    transform, mask = cv2.estimateAffinePartial2D(points, found, ransacReprojThreshold=2.)
    if transform is None or mask.sum() < max(8, .75 * len(good)):
        return False
    inliers = found[mask.ravel().astype(bool)]
    return cv2.contourArea(cv2.convexHull(inliers)) >= 100


class EvidenceDetector:
    def __init__(self, detector, references, people=None):
        self.detector, self.references, self.people = detector, references, people
        self.labels = tuple(sorted(set(detector.labels) | ({"person"} if people else set())))
        self.miss_correlation_s = getattr(detector, "miss_correlation_s", 0.)
        self.reference_labels = {label for label, _ in references}

    def detect(self, frame, camera_name, timestamp):
        detections = self.detector.detect(frame, camera_name, timestamp)
        result = []
        for d in detections:
            if d.label in self.reference_labels:
                x, y, right, bottom = np.rint(d.bbox_px).astype(int)
                crop = None
                if 0 <= x < right <= frame.shape[1] and 0 <= y < bottom <= frame.shape[0]:
                    crop = fingerprints(frame[y:bottom, x:right])
                code = np.array([label == d.label and matches(ref, crop)
                                 for label, ref in self.references], dtype=float)
                d = replace(d, embedding=code if code.sum() == 1 else None,
                            metadata={**d.metadata, "visual_code": True})
            result.append(d)
        if self.people:
            result.extend(replace(d, embedding=None, metadata={})
                          for d in self.people.detect(frame, camera_name, timestamp)
                          if d.label == "person")
        return result
