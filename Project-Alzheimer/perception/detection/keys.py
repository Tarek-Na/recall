"""Experimental CPU key detector. HOG + linear SVM on public LVIS crops."""
import cv2
import numpy as np

from .base import Detection


def descriptor():
    return cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)


class KeyDetector:
    labels = ("keys",)

    def __init__(self, weights, threshold):
        self.hog = descriptor()
        weights = np.asarray(weights, np.float32)
        if weights.shape != (self.hog.getDescriptorSize() + 1,) or not np.isfinite(weights).all():
            raise ValueError("Invalid key classifier")
        self.hog.setSVMDetector(weights)
        if not np.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("Invalid key threshold")
        self.threshold = threshold

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as model:
            return cls(model["weights"], float(model["threshold"]))

    def detect(self, frame, camera_name, timestamp):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if min(gray.shape) < 16:
            return []
        # Twofold upsampling lets the smallest window span 16 original pixels.
        boxes, margins = self.hog.detectMultiScale(
            cv2.resize(gray, None, fx=2, fy=2), hitThreshold=0., winStride=(8, 8),
            scale=1.25, groupThreshold=0)
        if not len(boxes):
            return []
        scores = 1. / (1. + np.exp(-np.asarray(margins).reshape(-1)))
        # Squashed margins for ranking only. They are not calibrated probabilities.
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0., .35)
        result = []
        for idx in np.asarray(keep).reshape(-1):
            if scores[idx] >= self.threshold:
                x, y, w, h = boxes[idx].astype(float) / 2
                result.append(Detection(camera_name, "keys", scores[idx],
                                        [x, y, x+w, y+h], timestamp))
        return result
