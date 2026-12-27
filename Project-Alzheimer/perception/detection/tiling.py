"""Running a detector at native resolution, in tiles -- the main lever.

The measurement this module exists for: folded reading glasses occupy about
32 px in a 1280x720 frame from a ceiling camera. A detector that resizes its
input to 640x640 halves that to 16 px, and expected recall falls from 0.44 to
0.16. Keys go from 0.19 to 0.09. Those are measured figures, from a recall
curve fitted to real detections. The object did not change and the camera did
not move -- the resize did all of it.

So the single most valuable thing that can be done to a detector in this
project is to stop shrinking the image. Tiling is how: cut the frame into
overlapping windows the size of the model's native input, detect in each, and
map the boxes back. Every object is then seen at full sensor resolution.

What it costs
-------------
Inference runs once per tile instead of once per frame. A 1280x720 frame at
640 px tiles with 128 px overlap is 6 tiles, so roughly 6x the compute.

That is affordable *here* specifically because of what this system watches.
The objects sit still for hours; nobody is harmed if a frame takes four
seconds. A system tracking people or vehicles could not make this trade, which
is why general-purpose detectors default to resizing and why the default is
wrong for this application.

The seam problem
----------------
An object straddling a tile boundary is cut into two partial boxes, each too
small and neither in the right place. Overlap is the defence: any object
smaller than the overlap falls wholly inside at least one tile. The overlap
therefore has to exceed the largest object being looked for, and
:func:`tile_grid` refuses a configuration where it does not.

Precisely: consecutive tiles advance by ``tile_px - overlap_px``, so an object
is guaranteed to fall wholly inside some tile exactly when it is no larger than
``overlap_px``. That is the contract, and it is why the overlap is chosen from
the size of the objects being hunted rather than by taste.

Overlap alone is not enough, though. An object straddling a boundary still
produces a *truncated* box in each of the tiles that clip it, alongside the
correct whole box from the tile that contains it. Merging those by
non-maximum suppression does not reliably keep the right one: the boxes carry
near-identical scores, so which survives comes down to sort order, and a
half-sized fragment can evict the whole object. :func:`is_edge_fragment`
discards them instead -- a box flush against a tile edge that is not also the
frame's edge has been cut off, and the overlap guarantees a better view of it
exists in another tile.

Objects *larger* than a tile cannot be helped by overlap at all -- a 700 px
sofa never fits in a 640 px window, and every tile sees only part of it.
``include_full_frame`` adds one resized whole-frame pass for those. That is
exactly the pass tiling was introduced to replace, kept for the case where it
is the right answer: a large object survives being shrunk, which is the whole
reason shrinking is only a problem for small ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import Detection, Detector, non_max_suppress


def tile_grid(
    width: int, height: int, tile_px: int, overlap_px: int
) -> list[tuple[int, int, int, int]]:
    """Overlapping windows covering a frame, as ``(x0, y0, x1, y1)``.

    Every pixel lands in at least one tile, and tiles are clamped to the frame
    rather than padded, so the detector never sees invented content at the
    edges.
    """
    if tile_px <= 0:
        raise ValueError(f"tile_px must be positive, got {tile_px}")
    if not 0 <= overlap_px < tile_px:
        raise ValueError(
            f"overlap_px must be in [0, tile_px), got {overlap_px} with "
            f"tile_px={tile_px}. An overlap at least as large as the tile "
            "would never advance."
        )

    def starts(extent: int) -> list[int]:
        if extent <= tile_px:
            return [0]
        stride = tile_px - overlap_px
        positions = list(range(0, extent - tile_px + 1, stride))
        # The last stride rarely divides evenly; anchor a final tile to the
        # far edge so the strip beyond the last regular tile is not simply
        # unsearched.
        if positions[-1] + tile_px < extent:
            positions.append(extent - tile_px)
        return positions

    return [
        (x, y, min(x + tile_px, width), min(y + tile_px, height))
        for y in starts(height)
        for x in starts(width)
    ]


def offset_detection(detection: Detection, dx: float, dy: float) -> Detection:
    """The same detection expressed in the full frame's coordinates."""
    x1, y1, x2, y2 = detection.bbox_px
    return Detection(
        camera_name=detection.camera_name,
        label=detection.label,
        score=detection.score,
        bbox_px=np.array([x1 + dx, y1 + dy, x2 + dx, y2 + dy]),
        timestamp=detection.timestamp,
        embedding=detection.embedding,
        metadata=detection.metadata,
    )


def is_edge_fragment(
    detection: Detection,
    tile: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    tolerance_px: float = 1.5,
) -> bool:
    """Whether a box looks cut off by its tile's border rather than complete.

    ``detection`` must already be in full-frame coordinates. A box pressed
    against a tile edge that is also the edge of the frame is not suspicious --
    objects really do sit at the edge of an image -- so only interior tile
    borders count.
    """
    x0, y0, x1, y1 = tile
    bx1, by1, bx2, by2 = detection.bbox_px
    return bool(
        (x0 > 0 and bx1 <= x0 + tolerance_px)
        or (y0 > 0 and by1 <= y0 + tolerance_px)
        or (x1 < frame_width and bx2 >= x1 - tolerance_px)
        or (y1 < frame_height and by2 >= y1 - tolerance_px)
    )


@dataclass
class TiledDetector:
    """Wraps any detector so it runs at native resolution over the whole frame.

    Implements :class:`~perception.detection.base.Detector` itself, so nothing
    above this layer can tell the difference -- which is the point of the
    interface.
    """

    inner: Detector
    tile_px: int = 640
    overlap_px: int = 192
    """Must exceed the largest object being searched for. See the seam problem."""
    include_full_frame: bool = True
    """One extra resized pass, for objects too large to fit in a tile."""
    drop_edge_fragments: bool = True
    """Discard boxes cut off by an interior tile border. See the seam problem."""
    merge_iou: float = 0.5

    @property
    def labels(self) -> tuple[str, ...]:
        return self.inner.labels

    def tiles_for(self, frame) -> list[tuple[int, int, int, int]]:
        height, width = frame.shape[:2]
        return tile_grid(width, height, self.tile_px, self.overlap_px)

    def detect(self, frame, camera_name: str, timestamp: float) -> list[Detection]:
        if frame is None:
            # Detectors that read ground truth rather than pixels (the mock)
            # have no tiles to speak of. Passing through keeps this wrapper
            # usable in tests of the layers above.
            return list(self.inner.detect(frame, camera_name, timestamp))

        return self.detect_windows(frame, camera_name, timestamp, self.tiles_for(frame))

    def detect_windows(self, frame, camera_name, timestamp, windows):
        """Run known pixel windows and map boxes into the original image."""
        height, width = frame.shape[:2]
        found: list[Detection] = []
        for tile in windows:
            x0, y0, x1, y1 = tile
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError(f"Invalid crop {tile} for {camera_name} at {width}x{height}")
            crop = frame[y0:y1, x0:x1]
            for detection in self.inner.detect(crop, camera_name, timestamp):
                moved = offset_detection(detection, x0, y0)
                if self.drop_edge_fragments and is_edge_fragment(
                    moved, tile, width, height
                ):
                    continue
                found.append(moved)

        if self.include_full_frame:
            found.extend(self.inner.detect(frame, camera_name, timestamp))

        # The same object seen in two overlapping tiles is two detections of
        # one thing, and a duplicate detection becomes a duplicate track.
        return non_max_suppress(found, iou_threshold=self.merge_iou)

    def cost_multiplier(self, width: int, height: int) -> float:
        """Inference passes per frame, relative to a single resized pass.

        Worth checking against a latency budget before deploying a tile size:
        this is the factor by which the detector's runtime is multiplied.
        """
        tiles = len(tile_grid(width, height, self.tile_px, self.overlap_px))
        return float(tiles + (1 if self.include_full_frame else 0))


class CameraCropDetector:
    """Add bounded native-resolution passes only on configured camera regions."""

    def __init__(self, detector, regions):
        self.detector = detector
        self.regions = {name: tuple(windows) for name, windows in regions.items()}
        self.windows = TiledDetector(detector)

    @property
    def labels(self):
        return self.detector.labels

    @property
    def miss_correlation_s(self):
        return getattr(self.detector, "miss_correlation_s", 0.)

    def detect(self, frame, camera_name, timestamp):
        crops = self.regions.get(camera_name, ())
        if not crops or frame is None:
            return self.detector.detect(frame, camera_name, timestamp)
        return self.windows.detect_windows(frame, camera_name, timestamp, crops)
