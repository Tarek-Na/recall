"""The detector interface and the mock -- spec §3 stage 4.

The interface tests are mostly about one thing: which pixel of a bounding box
represents the object. Getting that wrong produces a small, consistent,
easily-overlooked positional bias, which is the worst kind of error to have.

The mock tests check that it reproduces the failure modes that matter, because
a mock that never misses would let everything above it pass its tests while
being unable to cope with a real detector.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.detection import (
    Detection,
    Detector,
    DetectorProfile,
    MockDetector,
    SceneObject,
    apparent_size_px,
    filter_by_score,
    non_max_suppress,
    random_embedding,
)


def make_detection(x1, y1, x2, y2, label="glasses", score=0.9, embedding=None):
    return Detection(
        camera_name="cam_sw", label=label, score=score,
        bbox_px=np.array([x1, y1, x2, y2]), timestamp=1_700_000_000.0,
        embedding=embedding,
    )


class TestDetectionGeometry:
    def test_centroid_is_the_middle_of_the_box(self):
        assert np.allclose(make_detection(10, 20, 30, 60).centroid_px, [20.0, 40.0])

    def test_support_point_is_the_bottom_centre(self):
        # Where the object meets its surface -- the correct input for a
        # single-view surface intersection.
        assert np.allclose(make_detection(10, 20, 30, 60).support_px, [20.0, 60.0])

    def test_centroid_and_support_differ_by_half_the_box_height(self):
        detection = make_detection(10, 20, 30, 60)
        assert detection.support_px[1] - detection.centroid_px[1] == pytest.approx(
            detection.height_px / 2
        )

    def test_apparent_size_is_the_geometric_mean(self):
        assert make_detection(0, 0, 16, 25).apparent_size_px == pytest.approx(20.0)

    def test_reversed_box_is_refused_with_a_diagnosis(self):
        # An (x, y, w, h) box passed through unconverted looks exactly like this.
        with pytest.raises(ValueError, match="x, y, w, h"):
            make_detection(30, 60, 10, 20)

    def test_non_finite_box_is_refused(self):
        with pytest.raises(ValueError, match="non-finite"):
            make_detection(0, 0, np.nan, 10)


class TestAppearance:
    def test_embeddings_are_stored_normalised(self):
        detection = make_detection(0, 0, 10, 10, embedding=np.array([3.0, 4.0]))
        assert np.linalg.norm(detection.embedding) == pytest.approx(1.0)

    def test_identical_appearance_scores_one(self):
        vector = np.array([1.0, 2.0, 3.0])
        a = make_detection(0, 0, 10, 10, embedding=vector)
        b = make_detection(5, 5, 15, 15, embedding=vector * 2.0)
        assert a.similarity(b) == pytest.approx(1.0)

    def test_missing_embedding_gives_none_not_zero(self):
        # None means "no evidence"; zero would mean "evidence of difference".
        # Spec §7 requires the former to leave a track unidentified.
        a = make_detection(0, 0, 10, 10, embedding=np.array([1.0, 0.0]))
        b = make_detection(0, 0, 10, 10)
        assert a.similarity(b) is None
        assert b.similarity(b) is None


class TestIoUAndNMS:
    def test_identical_boxes_overlap_completely(self):
        assert make_detection(0, 0, 10, 10).iou(make_detection(0, 0, 10, 10)) == pytest.approx(1.0)

    def test_disjoint_boxes_do_not_overlap(self):
        assert make_detection(0, 0, 10, 10).iou(make_detection(50, 50, 60, 60)) == 0.0

    def test_nms_keeps_the_highest_scoring_duplicate(self):
        kept = non_max_suppress([
            make_detection(0, 0, 10, 10, score=0.6),
            make_detection(1, 1, 11, 11, score=0.9),
        ])
        assert len(kept) == 1
        assert kept[0].score == pytest.approx(0.9)

    def test_nms_does_not_merge_across_labels(self):
        kept = non_max_suppress([
            make_detection(0, 0, 10, 10, label="glasses", score=0.9),
            make_detection(0, 0, 10, 10, label="keys", score=0.8),
        ])
        assert len(kept) == 2

    def test_filter_by_score(self):
        detections = [make_detection(0, 0, 10, 10, score=s) for s in (0.2, 0.5, 0.9)]
        assert len(filter_by_score(detections, 0.5)) == 2


class TestApparentSize:
    def test_size_halves_as_distance_doubles(self, ideal_room):
        camera = ideal_room.cameras["cam_sw"]
        # Two points along the same viewing direction, one twice as far.
        direction = camera.pose.optical_axis_world
        near = camera.position_world + 2.0 * direction
        far = camera.position_world + 4.0 * direction
        assert apparent_size_px(camera, near, 0.14) == pytest.approx(
            2.0 * apparent_size_px(camera, far, 0.14), rel=1e-9
        )

    def test_glasses_are_small_from_a_ceiling_camera(self, room):
        # The spec's central detection worry, checked against real geometry.
        camera = room.cameras["cam_sw"]
        size = apparent_size_px(camera, [3.5, 2.5, 0.75], 0.14)
        assert 10.0 < size < 45.0

    def test_a_point_behind_the_camera_has_no_apparent_size(self, ideal_room):
        camera = ideal_room.cameras["cam_sw"]
        behind = camera.position_world - 2.0 * camera.pose.optical_axis_world
        assert apparent_size_px(camera, behind, 0.14) == 0.0


class TestDetectorProfile:
    def test_recall_rises_with_size(self):
        profile = DetectorProfile()
        recalls = [profile.recall_at(size) for size in (8, 12, 18, 25, 40, 80)]
        assert recalls == sorted(recalls)

    def test_half_recall_at_the_stated_size(self):
        profile = DetectorProfile(size_at_half_recall_px=18.0, max_recall=0.98)
        assert profile.recall_at(18.0) == pytest.approx(0.49, abs=1e-6)

    def test_nothing_is_found_below_the_floor_size(self):
        assert DetectorProfile().recall_at(3.0) == 0.0

    def test_the_default_curve_is_the_measured_glasses_curve(self):
        # OWLv2 B/16 against LVIS labels: 50% recall at about 16 px, and
        # about half of folded glasses at 4.5 m (17 px) from a corner camera.
        profile = DetectorProfile()
        assert profile.recall_at(16.4) == pytest.approx(0.5, abs=0.01)
        assert profile.recall_at(17.0) == pytest.approx(0.53, abs=0.02)

    def test_each_item_gets_its_own_measured_curve(self):
        # The flat curve would claim keys 25 px across are found 73% of the
        # time. Measured, no size up to 75 px got above 17%.
        profile = DetectorProfile.measured_per_item()
        assert profile.recall_at(25.0, "glasses") > 0.7
        assert profile.recall_at(25.0, "keys") < 0.1
        assert profile.recall_at(25.0, "keys") < DetectorProfile().recall_at(25.0) / 5

    def test_a_label_without_a_measured_curve_falls_back_to_the_flat_one(self):
        profile = DetectorProfile.measured_per_item()
        assert profile.recall_at(30.0, "book") == DetectorProfile().recall_at(30.0)
        assert profile.recall_at(30.0) == DetectorProfile().recall_at(30.0)

    def test_setting_the_flat_fields_still_takes_detection_out_of_a_test(self):
        # Tests all over the suite rely on max_recall=1.0 meaning what it says;
        # per-item curves are opt-in so that keeps working.
        profile = DetectorProfile(max_recall=1.0, min_detectable_px=1.0)
        assert profile.recall_at(80.0, "glasses") == pytest.approx(1.0, abs=1e-6)

    def test_measured_false_alarms_match_the_operating_point_of_the_curves(self):
        # One per twenty images, per item, for five items.
        assert DetectorProfile.measured_per_item().false_positive_rate == pytest.approx(0.25)
        assert DetectorProfile.measured_per_item(false_positive_rate=0.0).false_positive_rate == 0.0

    def test_appearance_degrades_for_small_crops(self):
        # Spec §7's weak-signal path is only reachable if the mock can produce
        # weak signals. A 15 px crop carries almost no appearance information.
        profile = DetectorProfile()
        assert profile.embedding_noise_at(15.0) > profile.embedding_noise_at(60.0)


class TestMockDetector:
    def _scene(self, room):
        rng = np.random.default_rng(1)
        return [
            SceneObject("glasses_1", "glasses", room.point_on("dining_table", 0.5, 0.5),
                        size_m=0.14, embedding=random_embedding(rng)),
            SceneObject("keys_1", "keys", room.point_on("kitchen_counter", 0.5, 0.5),
                        size_m=0.08, embedding=random_embedding(rng)),
        ]

    def test_it_satisfies_the_detector_protocol(self, room):
        detector = MockDetector(cameras=room.cameras, objects=self._scene(room))
        assert isinstance(detector, Detector)

    def test_perfect_mode_finds_everything(self, room):
        detector = MockDetector(
            cameras=room.cameras, objects=self._scene(room), perfect=True
        )
        found = detector.detect(None, "cam_sw", 1_700_000_000.0)
        assert {d.label for d in found} == {"glasses", "keys"}

    def test_the_support_point_row_is_exact(self, ideal_room):
        # The bottom edge of the box is the object's contact point with its
        # surface. This is what makes single-view surface intersection
        # correct, so it must hold exactly.
        objects = self._scene(ideal_room)
        detector = MockDetector(
            cameras=ideal_room.cameras, objects=objects, perfect=True
        )
        camera = ideal_room.cameras["cam_sw"]
        for detection in detector.detect(None, "cam_sw", 0.0):
            truth = detection.metadata["truth_position_world"]
            expected, visible = camera.project_one(truth)
            assert visible
            assert detection.support_px[1] == pytest.approx(expected[1], abs=1e-6)

    def test_the_support_point_column_carries_a_small_known_bias(self, ideal_room):
        # A bounding box is the axis-aligned hull of the silhouette, so for an
        # object with height seen obliquely, the hull's horizontal centre sits
        # between the object's base and its top. The bias is real and does not
        # average away -- see Detection.support_px. It must stay small.
        objects = self._scene(ideal_room)
        detector = MockDetector(
            cameras=ideal_room.cameras, objects=objects, perfect=True
        )
        camera = ideal_room.cameras["cam_sw"]
        for detection in detector.detect(None, "cam_sw", 0.0):
            truth = detection.metadata["truth_position_world"]
            expected, _ = camera.project_one(truth)
            bias_px = abs(detection.support_px[0] - expected[0])
            assert bias_px < 5.0, f"{detection.label}: {bias_px:.1f} px"

    def test_a_full_pipeline_from_mock_detections_to_a_position(self, ideal_room):
        # Detection -> geometry, with no model and no camera anywhere.
        objects = self._scene(ideal_room)
        detector = MockDetector(
            cameras=ideal_room.cameras, objects=objects, perfect=True
        )
        estimator = ideal_room.estimator()

        observations = []
        for name in ideal_room.cameras:
            for detection in detector.detect(None, name, 0.0):
                if detection.metadata["truth_item_id"] == "glasses_1":
                    observations.append((name, detection.centroid_px))

        assert len(observations) >= 2
        fix = estimator.estimate(observations)
        truth = objects[0].centre_world
        assert np.linalg.norm(fix.point_world - truth) < 0.02

    def test_small_objects_are_missed_more_often(self, room):
        # The failure mode that dominates this project.
        rng = np.random.default_rng(4)
        big = SceneObject("book_1", "book", room.point_on("dining_table", 0.5, 0.5), size_m=0.30)
        small = SceneObject("aid_1", "hearing_aid", room.point_on("dining_table", 0.5, 0.5),
                            size_m=0.03)
        detector = MockDetector(cameras=room.cameras, objects=[big, small], rng=rng)

        found = {"book": 0, "hearing_aid": 0}
        for frame in range(200):
            for detection in detector.detect(None, "cam_sw", float(frame)):
                if detection.metadata["truth_item_id"] is not None:
                    found[detection.label] += 1
        assert found["book"] > found["hearing_aid"] * 5

    def test_the_mock_applies_each_items_own_curve(self, room):
        # Same place, same physical size: only the label differs, and the
        # measured profile knows keys are far harder than glasses.
        rng = np.random.default_rng(5)
        point = room.point_on("dining_table", 0.5, 0.5)
        glasses = SceneObject("glasses_1", "glasses", point, size_m=0.14)
        keys = SceneObject("keys_1", "keys", point, size_m=0.14)
        detector = MockDetector(cameras=room.cameras, objects=[glasses, keys], rng=rng,
                                profile=DetectorProfile.measured_per_item(false_positive_rate=0.0))
        found = {"glasses": 0, "keys": 0}
        for frame in range(200):
            for detection in detector.detect(None, "cam_sw", float(frame)):
                found[detection.label] += 1
        assert found["glasses"] > 4 * max(found["keys"], 1)

    def test_objects_can_be_moved_and_removed(self, room):
        detector = MockDetector(
            cameras=room.cameras, objects=self._scene(room), perfect=True
        )
        detector.move("glasses_1", room.point_on("coffee_table", 0.5, 0.5))
        moved = [
            d for d in detector.detect(None, "cam_sw", 0.0)
            if d.metadata["truth_item_id"] == "glasses_1"
        ]
        assert moved
        assert np.allclose(
            moved[0].metadata["truth_position_world"],
            room.point_on("coffee_table", 0.5, 0.5),
        )

        detector.remove("glasses_1")
        assert not [
            d for d in detector.detect(None, "cam_sw", 0.0)
            if d.metadata["truth_item_id"] == "glasses_1"
        ]

    def test_false_positives_appear_at_the_configured_rate(self, room):
        detector = MockDetector(
            cameras=room.cameras,
            objects=self._scene(room),
            profile=DetectorProfile(false_positive_rate=2.0),
            rng=np.random.default_rng(2),
        )
        spurious = sum(
            1
            for frame in range(50)
            for detection in detector.detect(None, "cam_sw", float(frame))
            if detection.metadata["truth_item_id"] is None
        )
        assert spurious > 10

    def test_results_are_reproducible_for_a_given_seed(self, room):
        scene = self._scene(room)
        first = MockDetector(cameras=room.cameras, objects=scene,
                             rng=np.random.default_rng(9)).detect(None, "cam_sw", 0.0)
        second = MockDetector(cameras=room.cameras, objects=scene,
                              rng=np.random.default_rng(9)).detect(None, "cam_sw", 0.0)
        assert len(first) == len(second)
        for a, b in zip(first, second):
            assert np.allclose(a.bbox_px, b.bbox_px)

    def test_unknown_camera_is_refused(self, room):
        detector = MockDetector(cameras=room.cameras, objects=self._scene(room))
        with pytest.raises(KeyError, match="no camera named"):
            detector.detect(None, "cam_attic", 0.0)

    def test_detect_all_covers_every_camera(self, room):
        detector = MockDetector(
            cameras=room.cameras, objects=self._scene(room), perfect=True
        )
        assert set(detector.detect_all(0.0)) == set(room.cameras)
