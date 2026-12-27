"""The printed board that lens calibration is done with.

Spec §8 step 2: intrinsics before anything else. The classic target is a plain
chessboard, and for these cameras it is the wrong one. OpenCV only accepts a
chessboard view when *every* inner corner is visible, and the views a wide,
cheap lens most needs are the ones that make that hard: the board held in the
corners of the picture, where barrel distortion is strongest. A board that
has to be wholly in frame is kept away from the edges, and the distortion
there ends up extrapolated from the middle.

A ChArUco board is a chessboard with an ArUco marker in each white square.
Each marker names the corners around it, so a board half out of frame still
yields every corner that is in frame. That is the whole reason for using it.

It is printed from a different ArUco family from the room's markers
(:data:`~perception.geometry.markers.DEFAULT_DICTIONARY`), so a board left
lying in view during pose calibration cannot be mistaken for them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_BOARD_DICTIONARY = "DICT_5X5_100"
MIN_CORNERS_PER_VIEW = 8
"""Fewer and a view says little about the lens, and near-collinear corners say nothing."""


@dataclass(frozen=True)
class BoardSpec:
    """A ChArUco board's layout.

    Only its proportions matter to a lens calibration -- focal length and
    distortion come out the same whatever size it is printed at -- so the
    sizes here need not match the printout.
    """

    squares_x: int = 9
    squares_y: int = 6
    square_m: float = 0.030
    marker_m: float = 0.022
    dictionary: str = DEFAULT_BOARD_DICTIONARY

    def __post_init__(self) -> None:
        if self.squares_x < 3 or self.squares_y < 3:
            raise ValueError(f"a board needs at least 3x3 squares, got {self.squares_x}x{self.squares_y}")
        if not 0 < self.marker_m < self.square_m:
            raise ValueError(f"markers ({self.marker_m} m) must be smaller than squares ({self.square_m} m)")

    @property
    def size_m(self) -> tuple[float, float]:
        return self.squares_x * self.square_m, self.squares_y * self.square_m

    def board(self):
        import cv2

        from .markers import aruco_dictionary

        return cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), self.square_m, self.marker_m,
                                      aruco_dictionary(self.dictionary))

    def to_dict(self) -> dict:
        return {"squares_x": self.squares_x, "squares_y": self.squares_y, "square_m": self.square_m,
                "marker_m": self.marker_m, "dictionary": self.dictionary}

    @classmethod
    def from_dict(cls, data: dict) -> "BoardSpec":
        return cls(int(data["squares_x"]), int(data["squares_y"]), float(data["square_m"]),
                   float(data["marker_m"]), str(data.get("dictionary", DEFAULT_BOARD_DICTIONARY)))


def board_texture(spec: BoardSpec, px_per_square: int = 80, border_squares: float = 0.5) -> tuple[np.ndarray, float]:
    """The board as an image with a white border, and that border's width in metres.

    The image's corners lie ``border`` outside the board's own corners, which
    are the origin and extent of its corner coordinates.
    """
    import cv2

    border_px = int(round(px_per_square * border_squares))
    inner = spec.board().generateImage((spec.squares_x * px_per_square, spec.squares_y * px_per_square),
                                       marginSize=0, borderBits=1)
    sheet = cv2.copyMakeBorder(inner, border_px, border_px, border_px, border_px, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR), border_px / px_per_square * spec.square_m


@dataclass(frozen=True)
class BoardView:
    """The corners of the board found in one image."""

    object_points: np.ndarray
    """(N, 3) board coordinates in metres, z = 0."""
    image_points: np.ndarray
    """(N, 2) pixels."""

    @property
    def n_corners(self) -> int:
        return int(self.image_points.shape[0])


def detect_board(image, spec: BoardSpec, min_corners: int = MIN_CORNERS_PER_VIEW) -> BoardView | None:
    """The board's corners in ``image``, or ``None`` if too few of them are visible."""
    import cv2

    board = spec.board()
    detector = cv2.aruco.CharucoDetector(board)
    grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _, _ = detector.detectBoard(grey)
    if ids is None or len(ids) < min_corners:
        return None
    if board.checkCharucoCornersCollinear(ids):
        return None
    object_points, image_points = board.matchImagePoints(corners, ids)
    return BoardView(np.asarray(object_points, dtype=float).reshape(-1, 3),
                     np.asarray(image_points, dtype=float).reshape(-1, 2))


@dataclass(frozen=True)
class Coverage:
    """How much of the picture the board's corners have been seen in."""

    grid: tuple[int, int]
    counts: np.ndarray
    """(rows, cols) corners seen per cell."""

    @property
    def fraction(self) -> float:
        return float(np.mean(self.counts > 0))

    @property
    def empty_corners(self) -> list[str]:
        """The picture's corners with no board corner seen in them -- where distortion is worst."""
        rows, cols = self.counts.shape
        cells = {"top left": (0, 0), "top right": (0, cols - 1),
                 "bottom left": (rows - 1, 0), "bottom right": (rows - 1, cols - 1)}
        return [name for name, cell in cells.items() if self.counts[cell] == 0]


def coverage(views, width: int, height: int, grid: tuple[int, int] = (6, 4)) -> Coverage:
    """Count board corners per cell of a ``grid`` (columns, rows) laid over the picture."""
    cols, rows = grid
    counts = np.zeros((rows, cols), dtype=int)
    for view in views:
        points = np.asarray(view.image_points, dtype=float).reshape(-1, 2)
        col = np.clip((points[:, 0] / width * cols).astype(int), 0, cols - 1)
        row = np.clip((points[:, 1] / height * rows).astype(int), 0, rows - 1)
        np.add.at(counts, (row, col), 1)
    return Coverage((cols, rows), counts)
