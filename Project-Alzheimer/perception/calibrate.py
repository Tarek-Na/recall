"""Calibrating an installation's cameras: spec §8 as commands.

    python -m perception.calibrate markers    --ids 0-5 --size-mm 150
    python -m perception.calibrate board
    python -m perception.calibrate intrinsics --camera cam_sw --config config/room.json
    python -m perception.calibrate pose       --camera cam_sw --config config/room.json
    python -m perception.calibrate check      --config config/room.json

In order:

1. **markers** writes a printable page per room marker, with the side it was
   meant to be and a 100 mm scale bar. Print at actual size on matte paper,
   then measure the black square and put *that* in the layout.
2. **board** writes the lens-calibration board. Its printed size does not
   matter -- focal length and distortion are the same whatever the scale -- but
   it must be flat: tape it to a rigid board.
3. **intrinsics** calibrates one camera's lens. Pointed at the camera's stream,
   it shows the picture and saves a view each time you press space; hold the
   board close, *tilted well away from facing the camera* and in every part of
   the picture, corners included. Pointed at a folder of saved views, it just
   solves. It refuses a fit that misses the budget, and says what is wrong
   with the views when the fit is poor for reasons the fit error does not show.
4. **pose** reads the room's markers off a few frames, solves where the camera
   is, and writes it into the configuration (keeping a dated backup). It
   refuses a pose outside the room, and when the markers disagree it works out
   which one: usually a tape-measure slip.
5. **check** asks every camera where its markers are now, against where
   calibration expects them. Run it after taking the temporary markers up, and
   whenever a camera may have been knocked.

Nothing here needs a GPU or a model. It needs the camera's own stream, at the
resolution the server will use: a lens calibrated from a phone's photographs
of the board is not the lens that streams at 1280x720.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
import time
import zlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import RoomConfig
from .geometry.board import BoardSpec, Coverage, coverage, detect_board
from .geometry.calibration import (
    DEFAULT_DRIFT_BUDGET_PX,
    DEFAULT_REPROJECTION_BUDGET_PX,
    CalibrationError,
    CalibrationResult,
    IntrinsicsSolution,
    solve_camera_pose,
    solve_intrinsics,
)
from .geometry.camera import Camera, CameraIntrinsics
from .geometry.markers import DEFAULT_DICTIONARY, aruco_dictionary, detect_markers
from .runtime.drift import DriftCheck, DriftMonitor
from .runtime.sources import VideoFileSource, open_source

PAGE_MM = {"A4": (210.0, 297.0), "letter": (215.9, 279.4)}
PRINT_DPI = 300
PAGE_MARGIN_MM = 15.0
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
MIN_COVERAGE = 0.75
"""Fraction of the picture the board's corners should have reached."""
ROOM_MARGIN_M = 0.5
"""How far outside the room's box a solved camera may sit before the layout is blamed."""


# -- printing ---------------------------------------------------------------


def _mm(mm: float, dpi: int) -> int:
    return int(round(mm / 25.4 * dpi))


def _page(paper: str, landscape: bool, dpi: int) -> np.ndarray:
    if paper not in PAGE_MM:
        raise ValueError(f"unknown paper {paper!r}; have {sorted(PAGE_MM)}")
    width_mm, height_mm = PAGE_MM[paper]
    if landscape:
        width_mm, height_mm = height_mm, width_mm
    return np.full((_mm(height_mm, dpi), _mm(width_mm, dpi)), 255, np.uint8)


def _text(page: np.ndarray, text: str, centre_x: int, baseline_y: int, dpi: int, height_mm: float = 4.0) -> None:
    import cv2

    scale = _mm(height_mm, dpi) / 22.0
    thickness = max(1, int(round(scale * 1.5)))
    (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.putText(page, text, (int(centre_x - width / 2), baseline_y), cv2.FONT_HERSHEY_SIMPLEX, scale, 0,
                thickness, cv2.LINE_AA)


def _scale_bar(page: np.ndarray, centre_x: int, y: int, dpi: int, length_mm: float = 100.0) -> None:
    import cv2

    left, right = centre_x - _mm(length_mm, dpi) // 2, centre_x - _mm(length_mm, dpi) // 2 + _mm(length_mm, dpi)
    thickness = max(1, _mm(0.4, dpi))
    cv2.line(page, (left, y), (right, y), 0, thickness)
    for tick in range(int(length_mm / 10) + 1):
        x = left + _mm(tick * 10.0, dpi)
        cv2.line(page, (x, y - _mm(3 if tick % 5 == 0 else 1.5, dpi)), (x, y), 0, thickness)
    _text(page, f"{length_mm:g} mm - check the printer did not scale the page", centre_x, y + _mm(7, dpi), dpi, 3.0)


def marker_page(marker_id: int, square_mm: float, *, dictionary: str = DEFAULT_DICTIONARY,
                paper: str = "A4", dpi: int = PRINT_DPI) -> np.ndarray:
    """One room marker on a portrait page, with its id, its intended size and a scale bar."""
    import cv2

    page = _page(paper, landscape=False, dpi=dpi)
    height, width = page.shape
    limit = PAGE_MM[paper][0] - 2 * PAGE_MARGIN_MM
    if not 0 < square_mm <= limit:
        raise ValueError(f"a {square_mm:g} mm marker does not fit on {paper}; at most {limit:g} mm")
    aruco = aruco_dictionary(dictionary)
    if not 0 <= marker_id < aruco.bytesList.shape[0]:
        raise ValueError(f"{dictionary} has ids 0-{aruco.bytesList.shape[0] - 1}, not {marker_id}")
    side = _mm(square_mm, dpi)
    top = _mm(PAGE_MARGIN_MM + 20, dpi)
    left = (width - side) // 2
    page[top:top + side, left:left + side] = cv2.aruco.generateImageMarker(aruco, marker_id, side)
    _text(page, "TOP", width // 2, top - _mm(6, dpi), dpi, 5.0)
    below = top + side + _mm(15, dpi)
    _text(page, f"marker {marker_id}  ({dictionary})", width // 2, below, dpi, 6.0)
    _text(page, f"black square printed at {square_mm:g} mm: measure it, and use what you measure",
          width // 2, below + _mm(10, dpi), dpi, 3.5)
    _text(page, "lay it flat, TOP edge towards the direction you record as its yaw",
          width // 2, below + _mm(17, dpi), dpi, 3.5)
    _scale_bar(page, width // 2, min(height - _mm(PAGE_MARGIN_MM + 8, dpi), below + _mm(32, dpi)), dpi)
    return page


def board_page(spec: BoardSpec, *, paper: str = "A4", dpi: int = PRINT_DPI) -> np.ndarray:
    """The lens-calibration board, as large as fits on a landscape page.

    Only the board's proportions matter to a lens calibration, so it is scaled
    to the paper rather than printed at ``spec.square_m``.
    """
    page = _page(paper, landscape=True, dpi=dpi)
    height, width = page.shape
    square = min((width - 2 * _mm(PAGE_MARGIN_MM, dpi)) // spec.squares_x,
                 (height - _mm(2 * PAGE_MARGIN_MM + 15, dpi)) // spec.squares_y)
    board_w, board_h = square * spec.squares_x, square * spec.squares_y
    image = spec.board().generateImage((board_w, board_h), marginSize=0, borderBits=1)
    top, left = _mm(PAGE_MARGIN_MM, dpi), (width - board_w) // 2
    page[top:top + board_h, left:left + board_w] = image
    _text(page, f"lens calibration board, {spec.squares_x} x {spec.squares_y} squares, {spec.dictionary}. "
                "Keep it flat: tape it to something rigid.", width // 2, top + board_h + _mm(10, dpi), dpi, 3.5)
    return page


def write_png(path, image: np.ndarray, dpi: int = PRINT_DPI) -> Path:
    """A PNG that says its own resolution, so 'actual size' prints at the size intended."""
    import cv2

    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"could not encode {path}")
    data = encoded.tobytes()
    pixels_per_metre = int(round(dpi / 0.0254))
    body = b"pHYs" + struct.pack(">IIB", pixels_per_metre, pixels_per_metre, 1)
    chunk = struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    header_end = 8 + 25  # signature, then the IHDR chunk, which PNG requires first
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data[:header_end] + chunk + data[header_end:])
    return path


def parse_ids(text: str) -> list[int]:
    """``"0-5,8"`` -> ``[0, 1, 2, 3, 4, 5, 8]``."""
    ids: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            first, last = (int(v) for v in part.split("-", 1))
            ids.extend(range(first, last + 1))
        elif part:
            ids.append(int(part))
    if len(set(ids)) != len(ids):
        raise ValueError(f"marker ids repeat in {text!r}; print each id exactly once")
    return ids


# -- the lens ---------------------------------------------------------------


@dataclass(frozen=True)
class LensCalibration:
    camera: str
    solution: IntrinsicsSolution
    coverage: Coverage
    board: BoardSpec
    used: tuple[str, ...]
    unusable: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def intrinsics(self) -> CameraIntrinsics:
        return self.solution.intrinsics

    def summary(self) -> str:
        k = self.intrinsics
        lines = [
            f"{self.camera}: {k.width}x{k.height}, {k.horizontal_fov_deg:.1f} degrees across, "
            f"fit {self.solution.rms_px:.2f} px over {len(self.used)} views "
            f"({len(self.unusable)} without enough of the board)",
            f"  board corners reached {self.coverage.fraction:.0%} of the picture; "
            f"steepest view {self.solution.view_tilts_deg.max():.0f} degrees",
        ]
        lines += [f"  warning: {warning}" for warning in self.warnings]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "camera": self.camera,
            "intrinsics": self.intrinsics.to_dict(),
            "rms_px": self.solution.rms_px,
            "views": len(self.used),
            "coverage": self.coverage.fraction,
            "board": self.board.to_dict(),
            "warnings": list(self.warnings),
            "calibrated_at": datetime.now().isoformat(timespec="seconds"),
        }


def calibrate_lens(images, board: BoardSpec, camera: str, *,
                   budget_px: float = DEFAULT_REPROJECTION_BUDGET_PX) -> LensCalibration:
    """Solve a lens from ``images``, a sequence of ``(label, image)`` views of the board."""
    images = list(images)
    sizes = {image.shape[:2] for _, image in images}
    if len(sizes) > 1:
        raise CalibrationError(f"{camera}: the views are not all the same size ({sorted(sizes)}); a lens is "
                               "calibrated at one resolution, the one the server will stream at")
    views, used, unusable = [], [], []
    for label, image in images:
        view = detect_board(image, board)
        if view is None:
            unusable.append(label)
        else:
            views.append(view)
            used.append(label)
    if len(views) < 3:
        raise CalibrationError(f"{camera}: the board was found in only {len(views)} of {len(images)} views; "
                               "check it is the board printed by 'python -m perception.calibrate board'")
    height, width = images[0][1].shape[:2]
    solution = solve_intrinsics([v.object_points for v in views], [v.image_points for v in views],
                                (width, height), budget_px=budget_px)
    reach = coverage(views, width, height)
    warnings = list(solution.warnings)
    if reach.fraction < MIN_COVERAGE:
        warnings.append(f"the board's corners reached only {reach.fraction:.0%} of the picture; "
                        "move it through every part of the view")
    if reach.empty_corners:
        warnings.append(f"no board corner was seen in the {', '.join(reach.empty_corners)} of the picture, "
                        "where the lens bends most; hold the board there")
    typical = float(np.median(solution.per_view_rms_px))
    for label, rms in zip(used, solution.per_view_rms_px):
        if rms > max(3.0 * typical, 1.0):
            warnings.append(f"{label} fits badly ({rms:.2f} px against a typical {typical:.2f}); "
                            "blurred, or the board bent? Delete it and solve again")
    return LensCalibration(camera, solution, reach, board, tuple(used), tuple(unusable), tuple(warnings))


def save_lens(path, calibration: LensCalibration) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibration.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def load_lens(path) -> CameraIntrinsics:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no lens calibration at {path}; run 'python -m perception.calibrate intrinsics' first")
    return CameraIntrinsics.from_dict(json.loads(path.read_text(encoding="utf-8"))["intrinsics"])


def load_images(directory) -> list[tuple[str, np.ndarray]]:
    import cv2

    images = []
    for path in sorted(Path(directory).iterdir()):
        if path.suffix.lower() in IMAGE_SUFFIXES:
            image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                images.append((path.name, image))
    return images


def capture_board_views(source, board: BoardSpec, out_dir, *, window: str = "calibrate: board views",
                        sleep=time.sleep) -> bool:
    """Show the stream; save a view on space. Returns False if the operator quit.

    Corners found in the current frame are drawn, and the parts of the picture
    already covered by saved views are shaded, so it is obvious where the board
    still has to go.
    """
    import cv2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = [view for _, image in load_images(out_dir) if (view := detect_board(image, board)) is not None]
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            frame, _ = source.read()
            if frame is None:
                cv2.waitKey(50)
                continue
            view = detect_board(frame, board)
            height, width = frame.shape[:2]
            shown = frame.copy()
            if saved:
                reach = coverage(saved, width, height)
                rows, cols = reach.counts.shape
                overlay = shown.copy()
                for row in range(rows):
                    for col in range(cols):
                        if reach.counts[row, col]:
                            x0, y0 = col * width // cols, row * height // rows
                            cv2.rectangle(overlay, (x0, y0), (x0 + width // cols, y0 + height // rows), (0, 160, 0), -1)
                shown = cv2.addWeighted(overlay, 0.25, shown, 0.75, 0)
            if view is not None:
                for x, y in view.image_points:
                    cv2.circle(shown, (int(x), int(y)), 4, (0, 255, 255), -1)
            status = f"{len(saved)} saved | SPACE save   C solve   Q quit"
            if view is None:
                status += "   (board not found)"
            cv2.putText(shown, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow(window, shown)
            key = cv2.waitKey(30) & 0xFF
            if key == ord(" ") and view is not None:
                name = out_dir / f"view_{datetime.now():%Y%m%d-%H%M%S}_{len(saved):03d}.png"
                cv2.imwrite(str(name), frame)
                saved.append(view)
            elif key in (ord("c"), 13):
                return True
            elif key in (ord("q"), 27):
                return False
    finally:
        cv2.destroyWindow(window)


# -- where the camera is ----------------------------------------------------


@dataclass(frozen=True)
class PoseCalibration:
    camera: Camera
    result: CalibrationResult
    marker_px: dict[int, float]
    """Marker id -> RMS distance, in pixels, between where it was seen and where the solved camera puts it."""
    frames_used: int
    moved_m: float | None
    turned_deg: float | None
    """How far the camera moved and turned since the calibration it replaces, if any."""
    warnings: tuple[str, ...]

    def summary(self) -> str:
        lines = [self.result.summary().splitlines()[0]]
        lines.append("  markers: " + ", ".join(f"#{m} {px:.2f} px" for m, px in sorted(self.marker_px.items())))
        if self.moved_m is not None:
            lines.append(f"  since the last calibration: moved {self.moved_m * 100:.1f} cm, turned {self.turned_deg:.2f} degrees")
        lines += [f"  warning: {warning}" for warning in self.warnings]
        return "\n".join(lines)


def grab_frames(source, count: int, *, timeout_s: float = 20.0, clock=time.monotonic, sleep=time.sleep) -> list:
    """``count`` distinct frames from a source, or as many as arrived before ``timeout_s``."""
    frames, last_stamp, deadline = [], None, clock() + timeout_s
    while len(frames) < count and clock() < deadline:
        frame, stamp = source.read()
        if frame is None:
            if isinstance(source, VideoFileSource):
                break
        elif stamp != last_stamp or isinstance(source, VideoFileSource):
            frames.append(frame.copy())
            last_stamp = stamp
        sleep(0.1)
    if not frames:
        raise OSError(f"no frames from {getattr(source, 'name', 'the camera')} within {timeout_s:g} s")
    return frames


def average_marker_corners(frames, dictionary=DEFAULT_DICTIONARY, min_fraction: float = 0.5) -> dict[int, np.ndarray]:
    """Each marker's corners averaged over the frames it was found in.

    A marker found in fewer than ``min_fraction`` of the frames is left out: it
    is flickering in and out of detection, and its corners with it.
    """
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    for frame in frames:
        for marker_id, corners in detect_markers(frame, dictionary).items():
            sums[marker_id] = sums.get(marker_id, 0.0) + corners
            counts[marker_id] = counts.get(marker_id, 0) + 1
    needed = max(1, int(np.ceil(min_fraction * len(frames))))
    return {marker_id: sums[marker_id] / counts[marker_id] for marker_id in sums if counts[marker_id] >= needed}


def calibrate_pose(config: RoomConfig, camera_name: str, intrinsics: CameraIntrinsics, frames, *,
                   budget_px: float = DEFAULT_REPROJECTION_BUDGET_PX) -> PoseCalibration:
    """Where the camera that took ``frames`` is, from the markers in the layout."""
    layout = config.marker_layout
    if layout is None:
        raise CalibrationError("the configuration has no marker_layout; place the markers, measure them, "
                               "and write their positions in first")
    frames = list(frames)
    height, width = frames[0].shape[:2]
    if (width, height) != (intrinsics.width, intrinsics.height):
        raise CalibrationError(f"{camera_name}: frames are {width}x{height} but the lens was calibrated at "
                               f"{intrinsics.width}x{intrinsics.height}; calibrate it at the stream's resolution")
    dictionary = config.runtime.aruco_dictionary if config.runtime is not None else DEFAULT_DICTIONARY
    seen = average_marker_corners(frames, dictionary)
    placed = {marker_id: corners for marker_id, corners in seen.items() if marker_id in layout.placements}
    if not placed:
        raise CalibrationError(f"{camera_name}: no marker from the layout {sorted(layout.placements)} is in view "
                               f"(saw {sorted(seen)}); check the markers are down and the dictionary matches")
    world, image = layout.correspondences(placed)
    try:
        result = solve_camera_pose(world, image, intrinsics, camera_name=camera_name, budget_px=budget_px)
    except CalibrationError as error:
        suspects = _suspect_markers(layout, placed, intrinsics, camera_name, budget_px)
        if suspects:
            which = "it" if len(suspects) == 1 else "them"
            raise CalibrationError(f"{error} Without marker(s) {suspects} the others agree: re-measure {which}.") from error
        raise

    camera = result.to_camera(intrinsics)
    x, y, z = camera.position_world
    if not (-ROOM_MARGIN_M <= x <= config.width_m + ROOM_MARGIN_M
            and -ROOM_MARGIN_M <= y <= config.depth_m + ROOM_MARGIN_M
            and 0.0 < z <= config.height_m + ROOM_MARGIN_M):
        raise CalibrationError(
            f"{camera_name}: the solved camera is at ({x:.2f}, {y:.2f}, {z:.2f}) m, outside the "
            f"{config.width_m:g} x {config.depth_m:g} x {config.height_m:g} m room. The layout's positions are "
            "probably wrong: in centimetres rather than metres, or not measured from the origin marker."
        )
    marker_px = {
        marker_id: float(np.sqrt(np.mean(np.sum((camera.project(layout.corners_world(marker_id))[0] - corners) ** 2,
                                                axis=1))))
        for marker_id, corners in placed.items()
    }
    warnings = list(result.warnings)
    for marker_id, px in sorted(marker_px.items()):
        if px > 2.0 * budget_px:
            warnings.append(f"marker {marker_id} is {px:.1f} px from where its measured position puts it; re-measure it")
    permanent = config.permanent_marker_ids()
    if permanent and not set(permanent) & set(placed):
        warnings.append(f"no permanent marker {permanent} is in view, so a knock to this camera will go unnoticed")
    moved = turned = None
    previous = config.cameras.get(camera_name)
    if previous is not None:
        moved = float(np.linalg.norm(camera.position_world - previous.position_world))
        relative = camera.pose.R_cam_from_world @ previous.pose.R_cam_from_world.T
        turned = float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))))
    return PoseCalibration(camera, result, marker_px, len(frames), moved, turned, tuple(warnings))


def _suspect_markers(layout, placed, intrinsics, camera_name, budget_px) -> list[int]:
    """Markers without which the rest solve: the likely mis-measured ones."""
    if len(placed) < 3:
        return []
    suspects = []
    for marker_id in sorted(placed):
        rest = {other: corners for other, corners in placed.items() if other != marker_id}
        world, image = layout.correspondences(rest)
        try:
            solve_camera_pose(world, image, intrinsics, camera_name=camera_name, budget_px=budget_px)
        except CalibrationError:
            continue
        suspects.append(marker_id)
    return suspects


def save_camera(config_path, camera: Camera) -> Path:
    """Write ``camera`` into the configuration, keeping a dated copy of the file it replaces."""
    path = Path(config_path)
    config = RoomConfig.load(path)
    backup = path.with_name(f"{path.name}.{datetime.now():%Y%m%d-%H%M%S}.bak")
    shutil.copy2(path, backup)
    config.cameras[camera.name] = camera
    config.save(path)
    return backup


def check_cameras(config: RoomConfig, frames_by_camera: dict, *, all_markers: bool = False) -> dict[str, DriftCheck]:
    """Each camera's markers against where its calibration expects them."""
    if config.marker_layout is None:
        raise CalibrationError("the configuration has no marker_layout to check against")
    markers = sorted(config.marker_layout.placements) if all_markers else config.permanent_marker_ids()
    runtime = config.runtime
    monitor = DriftMonitor(config.cameras, config.marker_layout, markers,
                           budget_px=runtime.drift_budget_px if runtime else DEFAULT_DRIFT_BUDGET_PX,
                           dictionary=runtime.aruco_dictionary if runtime else DEFAULT_DICTIONARY)
    return {name: monitor.check(name, frame) for name, frame in frames_by_camera.items() if name in config.cameras}


# -- command line -----------------------------------------------------------


def _stream_for(options, config: RoomConfig | None):
    if options.stream is not None:
        return int(options.stream) if options.stream.isdigit() else options.stream
    if config is not None and config.runtime is not None and options.camera in config.runtime.streams:
        return config.runtime.streams[options.camera]
    return None


def _load_config(path) -> RoomConfig | None:
    return RoomConfig.load(path) if path else None


def _read_image(path):
    import cv2

    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read an image from {path}")
    return image


def _command_markers(options) -> int:
    for marker_id in parse_ids(options.ids):
        page = marker_page(marker_id, options.size_mm, dictionary=options.dictionary, paper=options.paper)
        print(write_png(Path(options.out) / f"marker_{marker_id:02d}.png", page))
    print(f"Print at actual size (100%) on matte paper, then measure a black square and set marker_size_m to it.")
    return 0


def _command_board(options) -> int:
    squares_x, squares_y = (int(v) for v in options.squares.lower().split("x"))
    spec = BoardSpec(squares_x, squares_y, options.square_mm / 1000.0, options.marker_mm / 1000.0)
    print(write_png(options.out, board_page(spec, paper=options.paper)))
    print("Print it, and fix it to something flat and rigid. Its exact size does not matter.")
    return 0


def _command_intrinsics(options) -> int:
    config = _load_config(options.config)
    squares_x, squares_y = (int(v) for v in options.squares.lower().split("x"))
    board = BoardSpec(squares_x, squares_y, options.square_mm / 1000.0, options.marker_mm / 1000.0)
    frames_dir = Path(options.frames or Path("captures") / options.camera)
    stream = None if options.frames else _stream_for(options, config)
    if stream is not None:
        source = open_source(options.camera, stream)
        try:
            print(f"Showing {options.camera}. Hold the board close, tilted well away from facing the camera, in every "
                  "part of the picture; press space for each view, c to solve, q to quit.")
            if not capture_board_views(source, board, frames_dir):
                return 1
        finally:
            source.close()
    images = load_images(frames_dir) if frames_dir.is_dir() else []
    if not images:
        print(f"no views in {frames_dir}; give --frames a folder of saved views, or a stream to capture from",
              file=sys.stderr)
        return 2
    calibration = calibrate_lens(images, board, options.camera, budget_px=options.budget_px)
    print(calibration.summary())
    out = options.out or Path("config") / "intrinsics" / f"{options.camera}.json"
    print(f"saved {save_lens(out, calibration)}")
    return 0


def _command_pose(options) -> int:
    config = RoomConfig.load(options.config)
    intrinsics = load_lens(options.intrinsics or Path("config") / "intrinsics" / f"{options.camera}.json")
    if options.image:
        frames = [_read_image(path) for path in options.image]
    else:
        stream = _stream_for(options, config)
        if stream is None:
            print(f"no stream for {options.camera}: pass --stream, --image, or add it to runtime.streams",
                  file=sys.stderr)
            return 2
        source = open_source(options.camera, stream)
        try:
            frames = grab_frames(source, options.frames)
        finally:
            source.close()
    calibration = calibrate_pose(config, options.camera, intrinsics, frames, budget_px=options.budget_px)
    print(calibration.summary())
    if options.dry_run:
        print("dry run: configuration not changed")
    else:
        backup = save_camera(options.config, calibration.camera)
        print(f"saved {options.camera} into {options.config} (previous version kept as {backup.name})")
    return 0


def _command_check(options) -> int:
    config = RoomConfig.load(options.config)
    names = options.camera or sorted(config.cameras)
    if options.image and len(names) != 1:
        print("--image checks one camera: name it with --camera", file=sys.stderr)
        return 2
    frames = {}
    for name in names:
        if options.image:
            frames[name] = _read_image(options.image)
            continue
        stream = config.runtime.streams.get(name) if config.runtime else None
        if stream is None:
            print(f"{name}: no stream configured; skipped")
            continue
        source = open_source(name, stream)
        try:
            frames[name] = grab_frames(source, 1)[0]
        except OSError as error:
            print(f"{name}: {error}")
        finally:
            source.close()
    checks = check_cameras(config, frames, all_markers=options.all_markers)
    for check in checks.values():
        print(check.describe())
    return 1 if any(check.status == "drifted" for check in checks.values()) else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m perception.calibrate", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    markers = commands.add_parser("markers", help="printable pages for the room's markers")
    markers.add_argument("--ids", default="0-5", help="e.g. 0-5 or 0,1,2,7")
    markers.add_argument("--size-mm", type=float, default=150.0, help="side of the black square as printed")
    markers.add_argument("--dictionary", default=DEFAULT_DICTIONARY)
    markers.add_argument("--paper", default="A4", choices=sorted(PAGE_MM))
    markers.add_argument("--out", default="prints")

    board = commands.add_parser("board", help="a printable lens-calibration board")
    board.add_argument("--out", default="prints/board.png")
    board.add_argument("--paper", default="A4", choices=sorted(PAGE_MM))

    lens = commands.add_parser("intrinsics", help="calibrate one camera's lens")
    lens.add_argument("--camera", required=True)
    lens.add_argument("--config", help="room.json, to find the camera's stream")
    lens.add_argument("--stream", help="URL or device index, if not in the configuration")
    lens.add_argument("--frames", help="solve from saved views in this folder instead of capturing")
    lens.add_argument("--out", help="default config/intrinsics/<camera>.json")
    lens.add_argument("--budget-px", type=float, default=DEFAULT_REPROJECTION_BUDGET_PX)
    for command in (board, lens):
        command.add_argument("--squares", default="9x6")
        command.add_argument("--square-mm", type=float, default=30.0)
        command.add_argument("--marker-mm", type=float, default=22.0)

    pose = commands.add_parser("pose", help="solve where a camera is and save it")
    pose.add_argument("--camera", required=True)
    pose.add_argument("--config", required=True)
    pose.add_argument("--intrinsics", help="default config/intrinsics/<camera>.json")
    pose.add_argument("--stream", help="URL or device index, if not in the configuration")
    pose.add_argument("--image", action="append", help="use saved frame(s) instead of the stream")
    pose.add_argument("--frames", type=int, default=10, help="frames to average the markers over")
    pose.add_argument("--budget-px", type=float, default=DEFAULT_REPROJECTION_BUDGET_PX)
    pose.add_argument("--dry-run", action="store_true", help="report, but do not change the configuration")

    check = commands.add_parser("check", help="is each camera still where calibration put it?")
    check.add_argument("--config", required=True)
    check.add_argument("--camera", action="append", help="default: every calibrated camera")
    check.add_argument("--image", help="check this saved frame instead of the stream (one camera)")
    check.add_argument("--all-markers", action="store_true", help="every marker in the layout, not just permanent ones")

    options = parser.parse_args(argv)
    handlers = {"markers": _command_markers, "board": _command_board, "intrinsics": _command_intrinsics,
                "pose": _command_pose, "check": _command_check}
    try:
        return handlers[options.command](options)
    except CalibrationError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
