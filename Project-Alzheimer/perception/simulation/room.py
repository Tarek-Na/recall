"""A synthetic room with known ground truth, per spec §9.

Roughly 5 m x 4 m with a 2.8 m ceiling and cameras in the corners looking
obliquely down -- the geometry the real installation is expected to have, so
that error figures measured here transfer.

The room is furnished with surfaces at several different heights, because the
support-plane problem only shows itself when there is more than one plausible
height. A room modelled as bare floor would make the single-view path look far
better than it is.

World frame, as fixed by spec §4: ``Z`` up, ``Z = 0`` at the floor, metres.
The origin sits at one floor corner, so the room occupies
``x in [0, 5], y in [0, 4]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry.camera import Camera, CameraIntrinsics
from ..geometry.estimator import PositionEstimator
from ..geometry.frames import Pose
from ..geometry.surfaces import SupportSurface, SurfaceModel

ROOM_WIDTH_M = 5.0
ROOM_DEPTH_M = 4.0
ROOM_HEIGHT_M = 2.8

# Cameras sit just below the ceiling, inset from the corners by the amount a
# real bracket would need.
CAMERA_HEIGHT_M = 2.60
CAMERA_INSET_M = 0.15

# 1280x720 at ~100 degrees horizontal is an ordinary indoor security camera,
# and its 15-20 px folded-glasses problem at 3 m is exactly the small-object
# case spec §9 asks to be measured.
CAMERA_WIDTH_PX = 1280
CAMERA_HEIGHT_PX = 720
CAMERA_HFOV_DEG = 100.0

# Mild barrel distortion, so the undistortion path is exercised rather than
# being a no-op that silently works because everything is ideal.
DEFAULT_DISTORTION = np.array([-0.12, 0.02, 0.0, 0.0, 0.0])


def _furniture() -> tuple[SupportSurface, ...]:
    """The room's horizontal surfaces, at four distinct heights.

    Heights are ordinary domestic ones. The coffee table at 0.42 m and the
    dining table at 0.75 m are deliberately different enough to matter
    (0.33 m of height error is over a metre of horizontal error on a shallow
    ray) but close enough that a detector cannot tell them apart by apparent
    size.
    """
    return (
        SupportSurface("floor", 0.00, (0.0, ROOM_WIDTH_M), (0.0, ROOM_DEPTH_M)),
        SupportSurface("coffee_table", 0.42, (0.60, 1.80), (2.60, 3.60)),
        SupportSurface("dining_table", 0.75, (1.20, 2.80), (0.80, 1.80)),
        SupportSurface("sideboard", 0.80, (0.00, 0.50), (1.50, 3.00)),
        SupportSurface("kitchen_counter", 0.92, (3.60, 5.00), (0.00, 0.80)),
    )


@dataclass
class SyntheticRoom:
    """A room whose ground truth is known exactly, for tests and experiments."""

    cameras: dict[str, Camera]
    surface_model: SurfaceModel
    width_m: float = ROOM_WIDTH_M
    depth_m: float = ROOM_DEPTH_M
    height_m: float = ROOM_HEIGHT_M
    pixel_noise_px: float = 2.0

    def estimator(self, **overrides) -> PositionEstimator:
        """A :class:`PositionEstimator` configured for this room."""
        settings = {
            "cameras": self.cameras,
            "surface_model": self.surface_model,
            "pixel_noise_px": self.pixel_noise_px,
        }
        settings.update(overrides)
        return PositionEstimator(**settings)

    # -- ground truth -> observations -------------------------------------

    def observe(
        self,
        point_world,
        *,
        noise_px: float = 0.0,
        rng: np.random.Generator | None = None,
        cameras: list[str] | None = None,
    ) -> list[tuple[str, np.ndarray]]:
        """Project a world point into every camera that can see it.

        Returns ``(camera_name, pixel)`` pairs, which is the shape the
        estimator and the mock detector both consume. Cameras that cannot see
        the point are simply absent -- the same as in reality, and the reason
        the estimator has to cope with one observation as well as four.

        This models field of view only. Furniture does not occlude, so a point
        under a table is still "seen"; the tracker's occlusion handling is
        tested with explicit dropouts instead.
        """
        point = np.asarray(point_world, dtype=float).reshape(3)
        generator = rng if rng is not None else np.random.default_rng(0)
        chosen = self.cameras if cameras is None else {n: self.cameras[n] for n in cameras}

        observations: list[tuple[str, np.ndarray]] = []
        for name, camera in chosen.items():
            pixel, visible = camera.project_one(point)
            if not visible:
                continue
            if noise_px > 0.0:
                pixel = pixel + generator.normal(0.0, noise_px, size=2)
            observations.append((name, pixel))
        return observations

    def visible_from(self, point_world) -> tuple[str, ...]:
        """Names of the cameras that can see a point."""
        point = np.asarray(point_world, dtype=float).reshape(3)
        return tuple(name for name, cam in self.cameras.items() if cam.sees(point))

    # -- convenient ground-truth points -----------------------------------

    def point_on(self, surface_name: str, u: float = 0.5, v: float = 0.5,
                 clearance_m: float = 0.0) -> np.ndarray:
        """A world point resting on a named surface.

        ``u`` and ``v`` run 0..1 across the surface's extent, so
        ``point_on("dining_table")`` is the middle of the dining table and
        ``point_on("dining_table", 0.98, 0.5)`` is right on its edge -- the
        ambiguous case the confidence model has to catch.
        """
        surface = self.surface_model[surface_name]
        return np.array(
            [
                surface.x_bounds[0] + u * (surface.x_bounds[1] - surface.x_bounds[0]),
                surface.y_bounds[0] + v * (surface.y_bounds[1] - surface.y_bounds[0]),
                surface.height_m + clearance_m,
            ]
        )

    def sample_points_on_surfaces(
        self, per_surface: int = 25, *, rng: np.random.Generator | None = None,
        margin_m: float = 0.05,
    ) -> list[tuple[str, np.ndarray]]:
        """Random ground-truth points spread over every surface.

        The population the error statistics in the report are measured over.
        ``margin_m`` keeps samples just inside each extent so that a point is
        not ambiguous purely because it is exactly on a boundary.
        """
        generator = rng if rng is not None else np.random.default_rng(0)
        points: list[tuple[str, np.ndarray]] = []
        for surface in self.surface_model:
            for _ in range(per_surface):
                x = generator.uniform(
                    surface.x_bounds[0] + margin_m, surface.x_bounds[1] - margin_m
                )
                y = generator.uniform(
                    surface.y_bounds[0] + margin_m, surface.y_bounds[1] - margin_m
                )
                points.append((surface.name, np.array([x, y, surface.height_m])))
        return points

    # -- construction ------------------------------------------------------

    @classmethod
    def build(
        cls,
        *,
        n_cameras: int = 4,
        with_distortion: bool = True,
        hfov_deg: float = CAMERA_HFOV_DEG,
        camera_height_m: float = CAMERA_HEIGHT_M,
        aim_at=None,
        pixel_noise_px: float = 2.0,
    ) -> "SyntheticRoom":
        """Build the room with ``n_cameras`` (1-4) in the corners.

        Every camera is aimed at the middle of the floor, which is what an
        installer with a spirit level and no calibration software would do,
        and gives the oblique downward views spec §9 describes.
        """
        if not 1 <= n_cameras <= 4:
            raise ValueError(f"n_cameras must be between 1 and 4, got {n_cameras}")

        intrinsics = CameraIntrinsics.from_fov(
            CAMERA_WIDTH_PX,
            CAMERA_HEIGHT_PX,
            hfov_deg,
            distortion=DEFAULT_DISTORTION if with_distortion else None,
        )

        inset = CAMERA_INSET_M
        corners = [
            ("cam_sw", np.array([inset, inset, camera_height_m])),
            ("cam_ne", np.array([ROOM_WIDTH_M - inset, ROOM_DEPTH_M - inset, camera_height_m])),
            ("cam_se", np.array([ROOM_WIDTH_M - inset, inset, camera_height_m])),
            ("cam_nw", np.array([inset, ROOM_DEPTH_M - inset, camera_height_m])),
        ]
        target = (
            np.asarray(aim_at, dtype=float).reshape(3)
            if aim_at is not None
            else np.array([ROOM_WIDTH_M / 2.0, ROOM_DEPTH_M / 2.0, 0.0])
        )

        cameras = {
            name: Camera(name, intrinsics, Pose.look_at(position, target))
            for name, position in corners[:n_cameras]
        }
        return cls(
            cameras=cameras,
            surface_model=SurfaceModel(_furniture()),
            pixel_noise_px=pixel_noise_px,
        )

    def without_furniture(self) -> "SyntheticRoom":
        """The same cameras, but a room modelled as bare floor.

        The naive baseline: what the system would do if nobody had bothered to
        describe the furniture. Comparing against this is how the report
        quantifies what surface modelling is worth.
        """
        return SyntheticRoom(
            cameras=self.cameras,
            surface_model=SurfaceModel.floor_only(
                (0.0, self.width_m), (0.0, self.depth_m)
            ),
            width_m=self.width_m,
            depth_m=self.depth_m,
            height_m=self.height_m,
            pixel_noise_px=self.pixel_noise_px,
        )

    def coverage_map(self, height_m: float = 0.0, step_m: float = 0.25) -> dict:
        """How many cameras see each point on a grid at a given height.

        Spec §5 argues for overlapping coverage; this measures how much of it
        the current camera placement actually achieves. Anywhere the count is
        below 2 is somewhere the system is forced onto the single-view path.
        """
        xs = np.arange(step_m / 2, self.width_m, step_m)
        ys = np.arange(step_m / 2, self.depth_m, step_m)
        counts = np.zeros((ys.size, xs.size), dtype=int)
        for row, y in enumerate(ys):
            for column, x in enumerate(xs):
                counts[row, column] = len(self.visible_from([x, y, height_m]))
        total = counts.size
        return {
            "height_m": float(height_m),
            "step_m": float(step_m),
            "counts": counts,
            "x": xs,
            "y": ys,
            "fraction_seen_by_none": float(np.sum(counts == 0) / total),
            "fraction_single_view_only": float(np.sum(counts == 1) / total),
            "fraction_multi_view": float(np.sum(counts >= 2) / total),
            "mean_cameras": float(counts.mean()),
        }


def default_room(**overrides) -> SyntheticRoom:
    """The room every test and experiment uses unless it says otherwise."""
    return SyntheticRoom.build(**overrides)
