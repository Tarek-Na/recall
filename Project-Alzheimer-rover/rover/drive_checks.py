"""Ground-truth checks shared by the simulated trip and benchmark."""
import math
from collections import deque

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


def person_points(points, origin, pose):
    """Carry the standing outline from its recorded world pose to the current one."""
    angle = pose[2] - origin[2]
    c, s = math.cos(angle), math.sin(angle)
    return (points - np.asarray(origin[:2])) @ [[c, s], [-s, c]] + pose[:2]


class ObjectGaps:
    """Ground-truth distances to reachable meshes and room outlines."""

    def __init__(self, obstacles, person_origin=None):
        self.person_origin = person_origin
        self.outline = None
        self.objects = []
        for obj in obstacles:
            points = np.asarray(obj["points"], dtype=float)
            if points.size:
                if person_origin is not None and obj["name"] == "person":
                    self.outline = points
                    continue
                x, y = points.T
                fixed = obj.get("kind") in ("furniture", "wall")
                self.objects.append((fixed, obj["name"] == "person", x, y, x.min(), x.max(), y.min(), y.max()))
        if person_origin is not None and self.outline is None:
            raise ValueError("walking requires the person's sampled outline")
        self._clear()

    def _clear(self):
        self.closest = self.person = self.furniture = self.centre = math.inf
        self.person_moving = math.inf
        self.walked_into_robot = self.person_collision = self.waiting_contact = False
        self.contact_speed = None
        self.history = deque()

    def reset(self, pose, person_pose=None, now=None):
        self._clear()
        self.update(pose, person_pose, now)

    def update(self, pose, person_pose=None, now=None):
        x, y, yaw = pose
        if self.outline is not None and person_pose is not None:
            self._walking_person(pose, person_pose, now)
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

    def _walking_person(self, pose, person_pose, now):
        dx, dy = (person_points(self.outline, self.person_origin, person_pose) - pose[:2]).T
        gap = body_gap(dx, dy, pose[2])
        self.person = min(self.person, gap)
        self.centre = min(self.centre, float(np.hypot(dx, dy).min()))

        # Use true poses over the last 0.2 s, including turns across +/- pi.
        self.history.append((now, pose))
        while len(self.history) > 1 and now - self.history[1][0] >= 0.2:
            self.history.popleft()
        then, previous = self.history[0]
        elapsed = now - then
        distance = rotation = 0.0
        for _, current in self.history:
            distance += math.dist(previous[:2], current[:2])
            rotation += abs(math.remainder(current[2] - previous[2], math.tau))
            previous = current
        speed = distance / elapsed if elapsed else 0.0
        moving = speed > 0.02 or rotation > 0.1 * elapsed
        if moving:
            self.person_moving = min(self.person_moving, gap)
        # Keep a waiting contact latched through the robot's retreat.
        if gap > 0.05:
            self.waiting_contact = False
        if gap <= CONTACT_GAP_M + 1e-12 and not self.waiting_contact and not self.person_collision:
            self.contact_speed = speed
            if moving:
                self.person_collision = True
            else:
                self.walked_into_robot = self.waiting_contact = True

    @property
    def collided(self):
        return self.person_collision or min(self.closest, self.furniture) <= CONTACT_GAP_M + 1e-12

    def report(self):
        closest = min(self.closest, self.person)
        report = {"closest_object_gap_m": closest if math.isfinite(closest) else None,
                  "closest_person_gap_m": self.person if math.isfinite(self.person) else None,
                  "closest_furniture_gap_m": self.furniture if math.isfinite(self.furniture) else None}
        if self.outline is not None:
            report["person_collision"] = self.person_collision
            report["closest_person_gap_moving_m"] = self.person_moving if math.isfinite(self.person_moving) else None
            if self.walked_into_robot:
                report["person_walked_into_robot"] = True
            if self.contact_speed is not None:
                report["robot_speed_at_contact_mps"] = self.contact_speed
        return report


def item_error(pose, centre):
    x, y, yaw = pose
    tx, ty = centre
    distance = math.dist((x, y), centre)
    bearing = abs(math.degrees(math.remainder(math.atan2(ty - y, tx - x) - yaw, math.tau)))
    return distance, bearing


def near_item(distance, bearing):
    return distance <= CORRECT_DISTANCE_M and bearing <= CORRECT_BEARING_DEG
