"""People in the synthetic room: things that stand in the way.

A person standing at a table hides whatever is on it from the cameras behind
them. Until this module existed the room had no one in it, and the tracker's
absence logic was only ever tested against cameras that either looked or did
not -- never against one that looked and could not see. In a lived-in room
that is the commonest reason a camera misses an object that is still there.

A person here is anonymous by construction: a position and a size, nothing
that could say *who*. Spec §10 rules out face recognition, and the system only
needs to know that someone is in the way.

The body is a vertical cylinder. That is crude, but what matters for occlusion
is the silhouette's width and height from a ceiling corner, and a cylinder of
a person's shoulder width and height gets both about right.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.camera import Camera

PERSON_RADIUS_M = 0.25
"""Half an adult's shoulder width, roughly."""
PERSON_HEIGHT_M = 1.70


@dataclass(frozen=True)
class SimulatedPerson:
    """Someone standing at a floor position, as a cylinder from the floor up."""

    position_xy: np.ndarray
    radius_m: float = PERSON_RADIUS_M
    height_m: float = PERSON_HEIGHT_M

    def __post_init__(self) -> None:
        position = np.asarray(self.position_xy, dtype=float).reshape(-1)[:2]
        position.flags.writeable = False
        object.__setattr__(self, "position_xy", position)
        if self.radius_m <= 0 or self.height_m <= 0:
            raise ValueError("a person needs a positive radius and height")

    def moved_to(self, position_xy) -> "SimulatedPerson":
        return SimulatedPerson(position_xy, self.radius_m, self.height_m)

    def blocks(self, camera: Camera, point_world) -> bool:
        """Whether this person is on the line of sight from ``camera`` to the point.

        A point inside the cylinder -- on a table the person is leaning over --
        counts as blocked from every camera.
        """
        start = np.asarray(camera.position_world, dtype=float).reshape(3)
        end = np.asarray(point_world, dtype=float).reshape(3)
        return _segment_hits_cylinder(start, end, self.position_xy, self.radius_m, self.height_m)

    def bbox_px(self, camera: Camera) -> np.ndarray | None:
        """The box a person detector would draw around this person in ``camera``.

        The bounding box of the projected cylinder, clipped to the image;
        ``None`` if no part of the person is in view. A box contains the
        projection of every point the person hides, which is the property the
        tracker relies on.
        """
        angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        rim = np.stack([self.position_xy[0] + self.radius_m * np.cos(angles),
                        self.position_xy[1] + self.radius_m * np.sin(angles)], axis=1)
        heights = np.linspace(0.0, self.height_m, 5)
        points = np.array([[x, y, z] for z in heights for x, y in rim])
        pixels, visible = camera.project(points)
        # Points in front of the camera but outside the frame still bound the
        # silhouette; clip them rather than dropping them.
        in_front = camera.pose.world_to_camera(points)[:, 2] > 1e-6
        usable = in_front & np.all(np.isfinite(pixels), axis=1)
        if not np.any(visible):
            return None
        width, height = camera.intrinsics.width, camera.intrinsics.height
        xs = np.clip(pixels[usable, 0], 0.0, width - 1)
        ys = np.clip(pixels[usable, 1], 0.0, height - 1)
        return np.array([xs.min(), ys.min(), xs.max(), ys.max()])


def _segment_hits_cylinder(start, end, centre_xy, radius, height) -> bool:
    """Whether the segment ``start -> end`` passes through a vertical cylinder on the floor."""
    d = end - start
    f = start[:2] - centre_xy
    a = float(d[0] ** 2 + d[1] ** 2)
    c = float(f @ f) - radius * radius
    if a < 1e-12:
        # A vertical segment: inside the circle or not, along its whole length.
        if c > 0:
            return False
        t_in, t_out = 0.0, 1.0
    else:
        b = 2.0 * float(f @ d[:2])
        disc = b * b - 4.0 * a * c
        if disc < 0:
            return False
        root = float(np.sqrt(disc))
        t_in, t_out = (-b - root) / (2.0 * a), (-b + root) / (2.0 * a)
    t_in, t_out = max(t_in, 0.0), min(t_out, 1.0)
    if t_in > t_out:
        return False
    z_in, z_out = start[2] + t_in * d[2], start[2] + t_out * d[2]
    return min(z_in, z_out) <= height and max(z_in, z_out) >= 0.0
