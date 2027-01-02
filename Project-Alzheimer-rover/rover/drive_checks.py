"""Ground-truth checks shared by the simulated trip and benchmark."""
import math

import numpy as np

CORRECT_DISTANCE_M = 1.0
CORRECT_BEARING_DEG = 30.0
# Centre clearance for trips without benchmark obstacles.
CONTACT_CENTRE_M = 0.095
CONTACT_GAP_M = 0.01
BODY_RADIUS_M = math.hypot(0.105, 0.085)


def box_distance(x, y, box):
    """Distance from a point to a turned rectangle on the floor, zero inside."""
    bx, by, half_x, half_y, yaw = box
    dx, dy = x - bx, y - by
    along = abs(dx * math.cos(yaw) + dy * math.sin(yaw)) - half_x
    across = abs(-dx * math.sin(yaw) + dy * math.cos(yaw)) - half_y
    return math.hypot(max(along, 0.0), max(across, 0.0))


def box_clearance(x, y, boxes):
    return min((box_distance(x, y, box) for box in boxes), default=math.inf)


def body_gap(dx, dy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    along = np.maximum(np.abs(c * dx + s * dy) - 0.105, 0)
    across = np.maximum(np.abs(-s * dx + c * dy) - 0.085, 0)
    return float(np.hypot(along, across).min())


class ObjectGaps:
    """Ground-truth distances to reachable meshes and room outlines."""

    def __init__(self, obstacles):
        self.objects = []
        for obj in obstacles:
            points = np.asarray(obj["points"], dtype=float)
            if points.size:
                x, y = points.T
                fixed = obj.get("kind") in ("furniture", "wall")
                self.objects.append((fixed, obj["name"] == "person", x, y, x.min(), x.max(), y.min(), y.max()))
        self.closest = self.person = self.furniture = self.centre = math.inf

    def reset(self, pose):
        self.closest = self.person = self.furniture = self.centre = math.inf
        self.update(pose)

    def update(self, pose):
        x, y, yaw = pose
        for fixed, person, px, py, x0, x1, y0, y1 in self.objects:
            # Even the nearest corner of the robot cannot improve these minima.
            bound = math.hypot(max(x0 - x, x - x1, 0), max(y0 - y, y - y1, 0))
            limit = self.furniture if fixed else (self.person if person else self.closest)
            if (fixed or bound >= self.centre) and bound - BODY_RADIUS_M >= limit:
                continue
            dx, dy = px - x, py - y
            gap = body_gap(dx, dy, yaw)
            if fixed:
                self.furniture = min(self.furniture, gap)
                continue
            self.centre = min(self.centre, float(np.hypot(dx, dy).min()))
            self.closest = min(self.closest, gap)
            if person:
                self.person = min(self.person, gap)

    @property
    def collided(self):
        return min(self.closest, self.furniture) <= CONTACT_GAP_M + 1e-12

    def report(self):
        return {"closest_object_gap_m": self.closest if math.isfinite(self.closest) else None,
                "closest_person_gap_m": self.person if math.isfinite(self.person) else None,
                "closest_furniture_gap_m": self.furniture if math.isfinite(self.furniture) else None}


def item_error(pose, centre):
    x, y, yaw = pose
    tx, ty = centre
    distance = math.dist((x, y), centre)
    bearing = abs(math.degrees(math.remainder(math.atan2(ty - y, tx - x) - yaw, math.tau)))
    return distance, bearing


def near_item(distance, bearing):
    return distance <= CORRECT_DISTANCE_M and bearing <= CORRECT_BEARING_DEG
