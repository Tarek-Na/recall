"""Tiled inference -- the lever that recovers small-object recall.

What this module is for: running a detector over overlapping native-resolution
windows so a large frame is not shrunk before inference.

How much that is worth turned out to be a question about the camera rather
than about the code -- measured at 1.11x recall at 1280 px and 1.30x at
2560 px, in ``experiments/tiling_benefit.py``. These tests are about the
mechanism being correct, which matters at either figure: boxes in the right
place, seams handled, duplicates merged.

These tests use a real pixel-reading detector rather than the mock, because the
mock reads ground truth and ignores its frame entirely -- it would report the
same objects for every tile and prove nothing about the geometry.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from perception.detection import Detection, Detector
from perception.detection.tiling import TiledDetector, offset_detection, tile_grid


class BlobDetector:
    """Finds bright rectangles. Small, real, and genuinely reads its input.

    Stands in for a neural network in tests about *plumbing* rather than about
    recognition: it has the one property that matters here, which is that what
    it returns depends on the pixels it was handed.
    """

    def __init__(self, label: str = "glasses", min_area_px: int = 9):
        self.label = label
        self.min_area_px = min_area_px

    @property
    def labels(self) -> tuple[str, ...]:
        return (self.label,)

    def detect(self, frame, camera_name: str, timestamp: float) -> list[Detection]:
        grey = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(grey, 127, 255, cv2.THRESH_BINARY)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        found = []
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area < self.min_area_px:
                continue
            found.append(
                Detection(
                    camera_name=camera_name,
                    label=self.label,
                    score=0.9,
                    bbox_px=np.array([x, y, x + w, y + h], dtype=float),
                    timestamp=timestamp,
                )
            )
        return found


def frame_with(*boxes, size=(720, 1280)):
    """A black frame with white rectangles at the given ``(x, y, w, h)``."""
    frame = np.zeros((*size, 3), dtype=np.uint8)
    for x, y, w, h in boxes:
        frame[y:y + h, x:x + w] = 255
    return frame


class TestTileGrid:
    def test_every_pixel_lands_in_some_tile(self):
        width, height = 1280, 720
        covered = np.zeros((height, width), dtype=bool)
        for x0, y0, x1, y1 in tile_grid(width, height, 640, 192):
            covered[y0:y1, x0:x1] = True
        assert covered.all(), f"{(~covered).sum()} pixels unsearched"

    def test_a_frame_smaller_than_a_tile_is_one_tile(self):
        assert tile_grid(400, 300, 640, 192) == [(0, 0, 400, 300)]

    def test_tiles_are_clamped_to_the_frame(self):
        for x0, y0, x1, y1 in tile_grid(1280, 720, 640, 192):
            assert 0 <= x0 < x1 <= 1280
            assert 0 <= y0 < y1 <= 720

    def test_consecutive_tiles_overlap_by_the_requested_amount(self):
        tiles = tile_grid(2000, 640, 640, 192)
        xs = sorted({(x0, x1) for x0, _, x1, _ in tiles})
        # Every neighbouring pair shares at least the requested overlap, so no
        # object smaller than that can fall between two tiles.
        for (a0, a1), (b0, _) in zip(xs, xs[1:]):
            assert a1 - b0 >= 192

    def test_an_overlap_as_large_as_the_tile_is_refused(self):
        # It would never advance, so the grid would be infinite.
        with pytest.raises(ValueError, match="overlap_px"):
            tile_grid(1280, 720, 640, 640)

    def test_a_nonpositive_tile_is_refused(self):
        with pytest.raises(ValueError, match="tile_px"):
            tile_grid(1280, 720, 0, 0)


class TestOffsetDetection:
    def test_the_box_moves_and_nothing_else_does(self):
        original = Detection(
            camera_name="cam_sw", label="glasses", score=0.7,
            bbox_px=np.array([10.0, 20.0, 30.0, 40.0]), timestamp=5.0,
            embedding=np.array([1.0, 0.0]), metadata={"tile": 3},
        )
        moved = offset_detection(original, 100, 200)
        assert np.allclose(moved.bbox_px, [110, 220, 130, 240])
        assert moved.label == original.label
        assert moved.score == original.score
        assert moved.timestamp == original.timestamp
        assert moved.metadata == original.metadata
        assert np.allclose(moved.embedding, original.embedding)


class TestTiledDetector:
    def test_boxes_come_back_in_full_frame_coordinates(self):
        # An object far from the origin is the case that catches a missing
        # offset: within its own tile it sits near (0, 0).
        frame = frame_with((1100, 600, 40, 30))
        tiled = TiledDetector(inner=BlobDetector(), tile_px=640, overlap_px=192)
        found = tiled.detect(frame, "cam_sw", 0.0)
        assert len(found) == 1
        assert np.allclose(found[0].bbox_px, [1100, 600, 1140, 630], atol=1.0)

    def test_an_object_in_an_overlap_is_reported_once(self):
        # Two tiles both see it. Without the merge it becomes two detections,
        # and two detections of one thing becomes two tracks.
        frame = frame_with((500, 300, 40, 40))
        tiled = TiledDetector(inner=BlobDetector(), tile_px=640, overlap_px=192)
        seen_by = sum(
            1 for x0, y0, x1, y1 in tiled.tiles_for(frame)
            if x0 <= 500 and 540 <= x1 and y0 <= 300 and 340 <= y1
        )
        assert seen_by >= 2, "the fixture does not exercise the overlap"
        assert len(tiled.detect(frame, "cam_sw", 0.0)) == 1

    def test_an_object_on_a_seam_is_found_whole(self):
        # The failure tiling would otherwise introduce. The first vertical
        # boundary is at x=640; an object straddling it is split in two by any
        # tiling without enough overlap, giving two half-sized boxes in the
        # wrong places. With overlap larger than the object, some tile contains
        # it entirely.
        frame = frame_with((620, 300, 40, 40))
        tiled = TiledDetector(inner=BlobDetector(), tile_px=640, overlap_px=192)
        found = tiled.detect(frame, "cam_sw", 0.0)
        assert len(found) == 1
        assert np.allclose(found[0].bbox_px, [620, 300, 660, 340], atol=1.0)

    def test_without_the_fragment_filter_a_seam_object_is_split(self):
        # Why drop_edge_fragments exists, pinned down. The tile that contains
        # the object whole and the two that clip it all report boxes with the
        # same score, so non-maximum suppression has nothing to choose by --
        # and a half-sized fragment can evict the correct box entirely.
        frame = frame_with((620, 300, 40, 40))
        unfiltered = TiledDetector(
            inner=BlobDetector(), tile_px=640, overlap_px=192,
            drop_edge_fragments=False,
        )
        found = unfiltered.detect(frame, "cam_sw", 0.0)
        assert len(found) > 1
        assert not any(np.isclose(d.width_px, 40, atol=1.0) for d in found), (
            "the whole-object box survived, so this no longer demonstrates the bug"
        )

    def test_a_box_at_the_frame_edge_is_not_mistaken_for_a_fragment(self):
        # Objects really do sit at the edge of an image. Only interior tile
        # borders indicate truncation.
        frame = frame_with((0, 0, 30, 30))
        tiled = TiledDetector(inner=BlobDetector(), tile_px=640, overlap_px=192)
        found = tiled.detect(frame, "cam_sw", 0.0)
        assert len(found) == 1
        assert np.allclose(found[0].bbox_px, [0, 0, 30, 30], atol=1.0)

    def test_several_objects_are_all_found(self):
        boxes = [(100, 100, 30, 30), (700, 200, 30, 30), (1150, 650, 30, 30)]
        frame = frame_with(*boxes)
        tiled = TiledDetector(inner=BlobDetector(), tile_px=640, overlap_px=192)
        found = tiled.detect(frame, "cam_sw", 0.0)
        assert len(found) == 3
        centres = sorted(tuple(np.round(d.centroid_px)) for d in found)
        expected = sorted((x + w / 2, y + h / 2) for x, y, w, h in boxes)
        assert np.allclose(centres, expected, atol=1.0)

    def test_it_satisfies_the_detector_protocol(self):
        assert isinstance(TiledDetector(inner=BlobDetector()), Detector)

    def test_labels_pass_through_from_the_inner_detector(self):
        assert TiledDetector(inner=BlobDetector(label="keys")).labels == ("keys",)

    def test_a_frameless_detector_passes_straight_through(self, room):
        # The mock reads ground truth rather than pixels, so there is nothing
        # to tile. Wrapping it must stay harmless.
        from perception.detection import MockDetector, SceneObject

        objects = [
            SceneObject("g", "glasses", room.point_on("dining_table", 0.5, 0.5), 0.14)
        ]
        mock = MockDetector(cameras=room.cameras, objects=objects, perfect=True)
        tiled = TiledDetector(inner=mock)
        assert len(tiled.detect(None, "cam_sw", 0.0)) == len(
            mock.detect(None, "cam_sw", 0.0)
        )

    def test_the_cost_is_reported_honestly(self):
        tiled = TiledDetector(inner=BlobDetector(), tile_px=640, overlap_px=192)
        frame = frame_with((10, 10, 5, 5))
        assert tiled.cost_multiplier(1280, 720) == len(tiled.tiles_for(frame)) + 1

    def test_the_full_frame_pass_can_be_turned_off(self):
        tiled = TiledDetector(
            inner=BlobDetector(), tile_px=640, overlap_px=192, include_full_frame=False
        )
        assert tiled.cost_multiplier(1280, 720) == 6

    def test_an_object_larger_than_a_tile_needs_the_full_frame_pass(self):
        # The case overlap cannot fix: a 700 px object never fits in a 640 px
        # window, so every tile sees only part of it. The whole-frame pass is
        # what catches it, and this pins down that it is actually needed.
        frame = frame_with((100, 10, 700, 700))
        tiles_only = TiledDetector(
            inner=BlobDetector(), tile_px=640, overlap_px=192, include_full_frame=False
        )
        partial = tiles_only.detect(frame, "cam_sw", 0.0)
        assert all(d.width_px < 700 for d in partial)

        with_full = TiledDetector(inner=BlobDetector(), tile_px=640, overlap_px=192)
        assert any(d.width_px >= 690 for d in with_full.detect(frame, "cam_sw", 0.0))
