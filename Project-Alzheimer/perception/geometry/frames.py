"""Coordinate frames and rigid transforms.

Spec §4 fixes these conventions. They are not design choices; other components
depend on them.

World frame (the map frame shared with the robot)
    Right-handed, metres, ``Z`` up, ``Z = 0`` at the floor. ``X`` and ``Y``
    lie in the floor plane. The origin is arbitrary but fixed, anchored to a
    permanent physical marker.

Camera frame (OpenCV convention)
    ``x`` right, ``y`` **down**, ``z`` forward along the optical axis.

Naming rule for transforms
--------------------------
Every rigid transform in this codebase is named ``<target>_from_<source>`` and
maps a point expressed in ``<source>`` into ``<target>``::

    p_cam = R_cam_from_world @ p_world + t_cam_from_world

That is the same direction OpenCV's ``solvePnP`` returns its ``rvec``/``tvec``
in, so nothing needs inverting at the OpenCV boundary -- which is exactly
where the sign errors usually creep in. The inverse direction is always
spelled out explicitly (``R_world_from_cam``) rather than left implied.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# A rotation matrix is accepted as orthonormal if it is this close. Loose
# enough for matrices that have been through a solver, tight enough that a
# transposed or mirrored matrix is rejected.
_ORTHONORMALITY_TOLERANCE = 1e-6

WORLD_UP = np.array([0.0, 0.0, 1.0])


def as_vector3(value, name: str = "vector") -> np.ndarray:
    """Coerce to a float (3,) array, or raise a clear error."""
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.shape != (3,):
        raise ValueError(f"{name} must have 3 elements, got shape {np.shape(value)}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values: {array}")
    return array


def as_points3(value, name: str = "points") -> np.ndarray:
    """Coerce to a float (N, 3) array. A single (3,) point becomes (1, 3)."""
    array = np.asarray(value, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must be (N, 3), got shape {np.shape(value)}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def normalise(vector, name: str = "vector") -> np.ndarray:
    """Return the unit vector in the same direction."""
    array = as_vector3(vector, name)
    norm = float(np.linalg.norm(array))
    if norm < 1e-12:
        raise ValueError(f"{name} has effectively zero length and cannot be normalised")
    return array / norm


def is_rotation_matrix(matrix, tolerance: float = _ORTHONORMALITY_TOLERANCE) -> bool:
    """True if ``matrix`` is a proper rotation (orthonormal, determinant +1)."""
    array = np.asarray(matrix, dtype=float)
    if array.shape != (3, 3) or not np.all(np.isfinite(array)):
        return False
    if not np.allclose(array.T @ array, np.eye(3), atol=tolerance):
        return False
    return bool(abs(float(np.linalg.det(array)) - 1.0) < tolerance)


def orthonormalise(matrix) -> np.ndarray:
    """Snap a nearly-orthonormal matrix onto the closest proper rotation.

    Solvers and repeated multiplications drift. This projects back via SVD so
    that a stored pose stays a rotation rather than slowly becoming a general
    linear map.
    """
    array = np.asarray(matrix, dtype=float).reshape(3, 3)
    u, _, vt = np.linalg.svd(array)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    return rotation


def rotation_angle_deg(rotation_a, rotation_b) -> float:
    """Absolute angle in degrees between two rotations.

    Used to state pose-recovery accuracy in the report, and by the tests that
    check a recovered pose against the known one.
    """
    a = np.asarray(rotation_a, dtype=float).reshape(3, 3)
    b = np.asarray(rotation_b, dtype=float).reshape(3, 3)
    relative = a @ b.T
    # The skew part retains small angles even when the trace rounds to 3.
    twice_sine_axis = [
        relative[2, 1] - relative[1, 2],
        relative[0, 2] - relative[2, 0],
        relative[1, 0] - relative[0, 1],
    ]
    sine = np.linalg.norm(twice_sine_axis) / 2.0
    cosine = (float(np.trace(relative)) - 1.0) / 2.0
    return float(np.degrees(np.arctan2(sine, cosine)))


def elevation_deg(direction) -> float:
    """Angle in degrees between a direction and the horizontal plane.

    Zero means the direction is horizontal; +90 means straight up, -90
    straight down. This is the ``theta`` in the spec's ``0.75 / tan(theta)``
    support-plane error: as it approaches zero, a single-view position
    estimate becomes worthless.
    """
    unit = normalise(direction, "direction")
    return float(np.degrees(np.arcsin(np.clip(unit[2], -1.0, 1.0))))


@dataclass(frozen=True)
class Pose:
    """The rigid transform taking world coordinates into camera coordinates.

    ``p_cam = R_cam_from_world @ p_world + t_cam_from_world``

    Stored in this direction -- not the inverse -- because it is the direction
    OpenCV speaks, and because a camera pose that has to be inverted on every
    use eventually gets inverted an odd number of times somewhere.
    """

    R_cam_from_world: np.ndarray
    t_cam_from_world: np.ndarray

    def __post_init__(self) -> None:
        rotation = np.asarray(self.R_cam_from_world, dtype=float)
        if rotation.shape != (3, 3):
            raise ValueError(f"R_cam_from_world must be (3, 3), got {rotation.shape}")
        if not is_rotation_matrix(rotation):
            raise ValueError(
                "R_cam_from_world is not a proper rotation matrix "
                "(must be orthonormal with determinant +1). "
                "If it came from a solver, pass it through orthonormalise() first."
            )
        translation = as_vector3(self.t_cam_from_world, "t_cam_from_world")
        # frozen dataclass: bypass the blocked __setattr__ to store the
        # canonicalised arrays, then make them read-only so a shared Pose
        # cannot be mutated through one of its references.
        rotation = np.ascontiguousarray(rotation)
        rotation.flags.writeable = False
        translation.flags.writeable = False
        object.__setattr__(self, "R_cam_from_world", rotation)
        object.__setattr__(self, "t_cam_from_world", translation)

    # -- the inverse direction, spelled out ------------------------------

    @property
    def R_world_from_cam(self) -> np.ndarray:
        """Rotation taking camera coordinates into world coordinates."""
        return self.R_cam_from_world.T

    @property
    def camera_position_world(self) -> np.ndarray:
        """Where the camera's optical centre sits in the world frame.

        ``C = -R_cam_from_world^T @ t_cam_from_world``. Note this is *not*
        ``t_cam_from_world``; confusing the two puts the camera in the wrong
        place in a way that still produces plausible-looking numbers.
        """
        return -self.R_world_from_cam @ self.t_cam_from_world

    @property
    def optical_axis_world(self) -> np.ndarray:
        """Unit vector along the camera's viewing direction, in world coords."""
        return self.R_world_from_cam @ np.array([0.0, 0.0, 1.0])

    # -- applying the transform ------------------------------------------

    def world_to_camera(self, points_world) -> np.ndarray:
        """Transform (N, 3) world points into the camera frame."""
        points = as_points3(points_world, "points_world")
        return points @ self.R_cam_from_world.T + self.t_cam_from_world

    def camera_to_world(self, points_camera) -> np.ndarray:
        """Transform (N, 3) camera-frame points into the world frame."""
        points = as_points3(points_camera, "points_camera")
        return (points - self.t_cam_from_world) @ self.R_cam_from_world

    def direction_camera_to_world(self, direction_camera) -> np.ndarray:
        """Rotate a direction from the camera frame into the world frame.

        Directions rotate but do not translate; using ``camera_to_world`` on a
        direction is a common and silent mistake.
        """
        return self.R_world_from_cam @ as_vector3(direction_camera, "direction_camera")

    # -- interchange ------------------------------------------------------

    @classmethod
    def from_rvec_tvec(cls, rvec, tvec) -> "Pose":
        """Build from OpenCV's ``solvePnP`` output, which is already cam-from-world."""
        import cv2

        rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
        return cls(orthonormalise(rotation), as_vector3(tvec, "tvec"))

    def to_rvec_tvec(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(rvec, tvec)`` in the form OpenCV expects."""
        import cv2

        rvec, _ = cv2.Rodrigues(self.R_cam_from_world)
        return rvec.reshape(3), self.t_cam_from_world.copy()

    @classmethod
    def identity(cls) -> "Pose":
        """A camera at the world origin looking along +Z with world axes."""
        return cls(np.eye(3), np.zeros(3))

    @classmethod
    def look_at(cls, camera_position_world, target_world, world_up=WORLD_UP) -> "Pose":
        """Build a pose for a camera at a point, aimed at a target.

        Used to place the synthetic room's cameras, and to describe a real
        camera's nominal mounting before calibration refines it.

        The camera frame is built in the OpenCV convention: ``+z`` towards the
        target, ``+y`` down, ``+x`` right.
        """
        position = as_vector3(camera_position_world, "camera_position_world")
        target = as_vector3(target_world, "target_world")
        forward = target - position
        if float(np.linalg.norm(forward)) < 1e-9:
            raise ValueError("camera position and target coincide; view direction undefined")
        forward = normalise(forward, "view direction")

        up_hint = normalise(world_up, "world_up")
        # 'Right' is perpendicular to both the view direction and world up.
        right = np.cross(forward, up_hint)
        if float(np.linalg.norm(right)) < 1e-6:
            # Looking straight up or straight down: world up gives no roll
            # reference, so pick an arbitrary but deterministic one.
            right = np.cross(forward, np.array([1.0, 0.0, 0.0]))
            if float(np.linalg.norm(right)) < 1e-6:
                right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
        right = normalise(right, "camera right")
        # Camera y is *down*, hence forward x right rather than right x forward.
        down = np.cross(forward, right)

        # Rows of R_cam_from_world are the camera axes expressed in world coords.
        rotation = np.vstack([right, down, forward])
        rotation = orthonormalise(rotation)
        translation = -rotation @ position
        return cls(rotation, translation)

    # -- serialisation ----------------------------------------------------

    def to_dict(self) -> dict:
        """JSON-friendly form, as stored in the camera configuration file."""
        rvec, tvec = self.to_rvec_tvec()
        return {
            "convention": "cam_from_world",
            "rvec": [float(v) for v in rvec],
            "tvec": [float(v) for v in tvec],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Pose":
        convention = data.get("convention", "cam_from_world")
        if convention != "cam_from_world":
            raise ValueError(
                f"unsupported pose convention {convention!r}; this codebase stores "
                "cam_from_world and refuses to guess the direction of anything else"
            )
        return cls.from_rvec_tvec(data["rvec"], data["tvec"])

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        position = self.camera_position_world
        axis = self.optical_axis_world
        return (
            f"Pose(camera at [{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}] m, "
            f"looking [{axis[0]:.2f}, {axis[1]:.2f}, {axis[2]:.2f}])"
        )
