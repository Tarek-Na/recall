"""The scoring logic of the GPU benchmark, verified before any GPU time is spent.

Every figure the Colab run produces passes through these functions. A mistake in
matching, in the federated false-positive rules, or in threshold calibration
would not crash -- it would rank eight detectors wrongly, with numbers that look
perfectly reasonable. Each test pins down one rule that has to hold.
"""

from __future__ import annotations

import json
import math

import pytest

import experiments.colab.open_vocab_lvis as benchmark
from experiments.colab.open_vocab_lvis import (
    CONFUSER_DRINKING_GLASS,
    GLASSES_ID,
    LOW_SCORE,
    PADDING_FACTORS,
    PROMPTS,
    TARGET_IDS,
    Stopped,
    box_size_px,
    build_selection,
    camera_frame,
    camera_frame_geometry,
    canvas_geometry,
    confusion_scores,
    equivalent_size_px,
    evaluate_model,
    federated_false_positives,
    frame_box,
    greedy_match,
    headline,
    iou_xyxy,
    load_image,
    prefetch_images,
    progress,
    prompt_token_spans,
    recall_by_size,
    request_stop,
    run,
    start_in_background,
    summarise,
    threshold_for_fp_rate,
)


@pytest.fixture(autouse=True)
def _no_stop_left_behind():
    yield
    benchmark._STOP.clear()


class TestCanvas:
    def test_the_canvas_is_always_the_cameras_16_by_9(self):
        # The point of the fix: every model then resizes the canvas exactly as
        # it would resize a real camera frame.
        for width, height in ((640, 480), (480, 640), (1280, 720), (500, 500)):
            for factor in (1.0, 2.2, 7.5):
                canvas_w, canvas_h, _, _ = canvas_geometry(width, height, factor)
                assert abs(canvas_w / canvas_h - 16 / 9) < 0.01

    def test_the_image_always_fits_and_is_centred(self):
        for width, height in ((640, 480), (480, 640), (333, 500)):
            canvas_w, canvas_h, x0, y0 = canvas_geometry(width, height, 1.0)
            assert canvas_w >= width and canvas_h >= height
            assert abs(x0 - (canvas_w - width - x0)) <= 1
            assert abs(y0 - (canvas_h - height - y0)) <= 1

    def test_a_4_by_3_photo_is_letterboxed_even_at_factor_one(self):
        # 640x480 needs an 853 px-wide 16:9 frame to fit its height, which is
        # itself a shrink: objects already read 1.5x their pixel size.
        canvas_w, _, _, _ = canvas_geometry(640, 480, 1.0)
        assert canvas_w == 853
        assert equivalent_size_px(30, canvas_w) == pytest.approx(45, abs=0.2)

    def test_a_factor_below_one_is_refused(self):
        with pytest.raises(ValueError):
            canvas_geometry(640, 480, 0.5)


class TestCameraFrame:
    PHOTO = (640, 480)
    GLASSES = [200, 150, 300, 210]

    def test_a_canvas_wider_than_the_reference_becomes_a_1280_by_720_frame(self):
        for factor in (2.2, 3.3, 5.0, 7.5):
            frame_w, frame_h, image_w, image_h, x0, y0 = camera_frame_geometry(*self.PHOTO, factor)
            assert (frame_w, frame_h) == (1280, 720)
            assert x0 + image_w <= frame_w and y0 + image_h <= frame_h

    def test_a_narrow_canvas_is_left_at_native_size(self):
        # Enlarging a small canvas to 1280 would only interpolate.
        assert camera_frame_geometry(*self.PHOTO, 1.0) == (853, 480, 640, 480, 106, 0)

    def test_framing_leaves_every_equivalent_size_unchanged(self):
        # The size axis of every recall curve must not move because frames
        # replaced canvases -- only the pixels the model is given change.
        for factor in PADDING_FACTORS:
            canvas_w, _, _, _ = canvas_geometry(*self.PHOTO, factor)
            geometry = camera_frame_geometry(*self.PHOTO, factor)
            before = equivalent_size_px(box_size_px(self.GLASSES), canvas_w)
            after = equivalent_size_px(box_size_px(frame_box(self.GLASSES, *self.PHOTO, geometry)),
                                       geometry[0])
            assert after == pytest.approx(before, rel=0.01), factor

    def test_the_pixels_of_the_frame_agree_with_the_mapped_box(self):
        np = pytest.importorskip("numpy")
        pytest.importorskip("cv2")
        for factor in PADDING_FACTORS:
            frame, geometry = camera_frame(_photo_with_glasses(self.GLASSES), factor)
            assert frame.size == geometry[:2]
            found = _bright_box(np.asarray(frame))
            assert iou_xyxy(found, frame_box(self.GLASSES, *self.PHOTO, geometry)) > 0.8, factor

    def test_the_border_repeats_the_photographs_edge_rather_than_black(self):
        np = pytest.importorskip("numpy")
        pytest.importorskip("cv2")
        frame, _ = camera_frame(_photo_with_glasses(self.GLASSES), 7.5)
        assert np.asarray(frame)[0, 0, 0] == 30


def _photo_with_glasses(box, size=(640, 480)):
    import numpy as np
    from PIL import Image

    array = np.full((size[1], size[0], 3), 30, np.uint8)
    array[box[1]:box[3], box[0]:box[2]] = 230
    return Image.fromarray(array)


def _bright_box(array, level=130):
    import numpy as np

    ys, xs = np.nonzero(array[..., 0] > level)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


class _BrightnessDetector:
    """Stands in for a model: reports whatever is bright as glasses.

    Lets the whole evaluation loop -- framing, box mapping, matching, sizes,
    false-positive bookkeeping -- run end to end without a GPU or weights.
    """

    stop_after_first_image = False

    def __init__(self, name, device="cpu", dtype="float32"):
        self.device = "cpu"  # run() asks for cuda; there is none to synchronise here

    def detect(self, image, prompts):
        import numpy as np

        if self.stop_after_first_image:
            request_stop()
        return [(0, 0.9, _bright_box(np.asarray(image)))]


class TestEvaluationEndToEnd:
    GLASSES = [200, 150, 300, 210]

    def _entry(self, image_id=1):
        return {
            "id": image_id, "url": "unused", "width": 640, "height": 480,
            "present": [GLASSES_ID], "neg": [605], "not_exhaustive": [],
            "gts": {str(GLASSES_ID): [self.GLASSES]}, "positive": True, "confuser_boxes": [],
        }

    @pytest.fixture
    def fake_model(self, monkeypatch):
        pytest.importorskip("cv2")
        monkeypatch.setitem(benchmark.ADAPTERS, "fake", _BrightnessDetector)
        monkeypatch.setattr(benchmark, "load_image", lambda entry: _photo_with_glasses(self.GLASSES))
        monkeypatch.setattr(benchmark, "prefetch_images", lambda selection, log=print: [])
        return benchmark

    def test_a_perfect_detector_finds_the_glasses_at_every_size(self, fake_model):
        record = evaluate_model("fake/model", "fake", [self._entry()], device="cpu")
        instances = record["categories"][str(GLASSES_ID)]["instances"]
        assert [factor for factor, _, _ in instances] == list(PADDING_FACTORS)
        assert all(score == 0.9 for _, _, score in instances)
        sizes = [size for _, size, _ in instances]
        assert sizes == sorted(sizes, reverse=True)
        assert sizes[0] == pytest.approx(77.46 * 1280 / 853, rel=0.01)
        assert sizes[-1] < 16

    def test_false_positive_bookkeeping_follows_the_federated_rules(self, fake_model):
        record = evaluate_model("fake/model", "fake", [self._entry()], device="cpu")
        categories = record["categories"]
        assert categories[str(GLASSES_ID)]["fp_images"] == 1  # present, exhaustive
        assert categories[str(GLASSES_ID)]["fp_scores"] == []  # its one detection matched
        assert categories["605"]["fp_images"] == 1  # keys verified absent
        assert categories["1156"]["fp_images"] == 0  # wallet: the image says nothing

    def test_a_stop_request_halts_before_the_next_image_and_is_logged(self, fake_model, tmp_path,
                                                                     monkeypatch):
        monkeypatch.setattr(_BrightnessDetector, "stop_after_first_image", True)
        out, log = tmp_path / "results.json", tmp_path / "progress.log"
        thread = start_in_background([self._entry(1), self._entry(2)], models=(("fake/model", "fake"),),
                                     out=str(out), log_path=str(log))
        thread.join(timeout=30)
        assert not thread.is_alive()
        assert "STOPPED" in progress(str(log)) and "image 1" in progress(str(log))
        assert not out.exists()  # a half-measured model is never saved as if complete

    def test_a_stopped_model_is_not_recorded_as_a_failure(self, fake_model, tmp_path):
        request_stop()
        with pytest.raises(Stopped):
            run([self._entry()], models=(("fake/model", "fake"),), out=str(tmp_path / "r.json"),
                log=lambda message: None)


def _logistic_instances(half=30.0, steepness=0.1, ceiling=0.9, n=4000, seed=1):
    """Instances whose true recall curve is known, drawn as a detector would miss them."""
    import numpy as np

    rng = np.random.default_rng(seed)
    sizes = rng.uniform(4, 160, n)
    found = rng.random(n) < ceiling / (1 + np.exp(-steepness * (sizes - half)))
    return [(float(size), 0.9 if hit else 0.0) for size, hit in zip(sizes, found)]


class TestRecallCurveFit:
    def test_a_known_curve_is_recovered(self):
        pytest.importorskip("scipy")
        from experiments.colab.open_vocab_lvis import fit_recall_curve

        fit = fit_recall_curve(_logistic_instances(), threshold=0.5)
        assert fit["size_at_half_recall_px"] == pytest.approx(30, abs=3)
        assert fit["recall_steepness"] == pytest.approx(0.1, abs=0.03)
        assert fit["max_recall"] == pytest.approx(0.9, abs=0.04)
        assert not fit["at_bound"]

    def test_the_parameters_are_the_ones_detector_profile_takes(self):
        pytest.importorskip("scipy")
        from experiments.colab.open_vocab_lvis import fit_recall_curve
        from perception.detection.mock import DetectorProfile

        fit = fit_recall_curve(_logistic_instances(), threshold=0.5)
        DetectorProfile(**{k: v for k, v in fit.items() if k != "at_bound"})

    def test_a_model_that_never_reaches_half_recall_is_flagged(self):
        # Found only when enormous: the fitted midpoint runs into the 200 px
        # bound, and must not be read as a measured 200 px.
        pytest.importorskip("scipy")
        from experiments.colab.open_vocab_lvis import fit_recall_curve

        instances = _logistic_instances(half=400.0, steepness=0.02, ceiling=0.95)
        fit = fit_recall_curve(instances, threshold=0.5)
        assert fit is None or fit["at_bound"]

    def test_too_little_data_is_not_fitted(self):
        from experiments.colab.open_vocab_lvis import fit_recall_curve

        assert fit_recall_curve([(10.0, 0.9), (20.0, 0.0)], threshold=0.5) is None
        assert fit_recall_curve([(float(s), 0.0) for s in range(20)], threshold=0.5) is None


class TestExport:
    def _results(self):
        categories = {str(c): {"instances": [], "fp_scores": [], "fp_images": 10} for c in TARGET_IDS}
        categories[str(GLASSES_ID)]["instances"] = [(1.0, size, score) for size, score in _logistic_instances(n=300)]
        categories[str(GLASSES_ID)]["fp_scores"] = [0.95, 0.7, 0.4]
        record = {"model": "fake", "seconds_per_pass": 0.12345678, "categories": categories,
                  "confuser": {"instance_scores": [0.99, 0.1]}}
        return {
            "fake/model": {"raw": record, "summary": summarise(record), "wall_seconds": 61.7},
            "broken/model": {"error": "OSError: gone", "wall_seconds": 3.2},
        }

    def test_the_export_is_compact_json_with_every_operating_point(self):
        pytest.importorskip("scipy")
        from experiments.colab.open_vocab_lvis import FP_PER_IMAGE_TARGETS, export_for_repo

        exported = export_for_repo(self._results(), meta={"gpu": "Tesla T4"})
        text = json.dumps(exported)
        assert len(text) < 20_000  # no raw scores
        glasses = exported["models"]["fake/model"]["categories"]["glasses"]
        assert [p["fp_per_image"] for p in glasses["points"]] == list(FP_PER_IMAGE_TARGETS)
        assert sum(n for _, _, n, _ in glasses["points"][0]["bins"]) == glasses["n_instances"] == 300
        assert exported["models"]["fake/model"]["confuser"]["drinking_glasses"] == 2
        assert exported["meta"] == {"gpu": "Tesla T4"}

    def test_a_failed_model_is_carried_through_as_a_failure(self):
        from experiments.colab.open_vocab_lvis import export_for_repo

        exported = export_for_repo(self._results(), meta={})
        assert exported["models"]["broken/model"] == {"error": "OSError: gone", "wall_seconds": 3}


class TestDownloads:
    @pytest.fixture
    def fake_web(self, monkeypatch):
        import io
        import urllib.request

        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGB", (32, 24), (200, 10, 10)).save(buffer, format="JPEG")
        jpeg = buffer.getvalue()
        calls = []

        def urlretrieve(url, filename):
            calls.append(url)
            if url == "broken":
                raise OSError("connection reset")
            with open(filename, "wb") as handle:
                handle.write(jpeg)

        monkeypatch.setattr(urllib.request, "urlretrieve", urlretrieve)
        return jpeg, calls

    def test_prefetch_downloads_everything_and_reports_failures(self, fake_web, tmp_path):
        selection = [{"id": 1, "url": "a"}, {"id": 2, "url": "broken"}, {"id": 3, "url": "c"}]
        messages = []
        failures = prefetch_images(selection, cache_dir=str(tmp_path), workers=3, log=messages.append)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["1.jpg", "3.jpg"]
        assert len(failures) == 1 and failures[0].startswith("2:")
        assert "1 of 3 images failed" in messages[0]

    def test_a_cached_image_is_not_downloaded_again(self, fake_web, tmp_path):
        _, calls = fake_web
        entry = {"id": 7, "url": "a"}
        load_image(entry, cache_dir=str(tmp_path))
        load_image(entry, cache_dir=str(tmp_path))
        assert calls == ["a"]

    def test_a_truncated_cached_image_is_fetched_again(self, fake_web, tmp_path):
        # Left behind by the first Colab run, which wrote downloads in place.
        jpeg, calls = fake_web
        (tmp_path / "7.jpg").write_bytes(jpeg[: len(jpeg) // 2])
        image = load_image({"id": 7, "url": "a"}, cache_dir=str(tmp_path))
        assert image.size == (32, 24) and calls == ["a"]


class TestEquivalentSize:
    def test_a_1280_wide_canvas_is_the_reference_frame(self):
        assert equivalent_size_px(40, 1280) == 40

    def test_doubling_the_canvas_halves_the_object(self):
        assert equivalent_size_px(40, 2560) == pytest.approx(20)


class TestGreedyMatch:
    def test_one_detection_cannot_claim_two_objects(self):
        # Two keys side by side and one box over both. Counting it as finding
        # both would inflate recall on exactly the cluttered small objects this
        # benchmark exists to measure.
        keys = [[0, 0, 10, 10], [1, 0, 11, 10]]
        gt_scores, matched = greedy_match(keys, [(0.9, [0, 0, 10.5, 10])])
        assert sorted(gt_scores) == [0.0, 0.9]
        assert matched == [True]

    def test_the_higher_score_claims_first(self):
        gt = [[0, 0, 10, 10]]
        gt_scores, matched = greedy_match(gt, [(0.3, [0, 0, 10, 10]), (0.8, [0, 0, 10, 10])])
        assert gt_scores == [0.8]
        assert matched == [False, True]

    def test_weak_overlap_is_not_a_match(self):
        gt_scores, matched = greedy_match([[0, 0, 10, 10]], [(0.9, [6, 6, 16, 16])])
        assert gt_scores == [0.0] and matched == [False]

    def test_one_pass_serves_every_threshold(self):
        # A ground truth matched at score s is found at any threshold <= s.
        gt_scores, _ = greedy_match([[0, 0, 10, 10]], [(0.42, [0, 0, 10, 10])])
        assert gt_scores[0] >= 0.4 and not gt_scores[0] >= 0.5

    def test_iou_of_identical_boxes_is_one(self):
        assert iou_xyxy([0, 0, 4, 4], [0, 0, 4, 4]) == pytest.approx(1.0)


class TestFederatedFalsePositives:
    """The official LVIS rules. Getting these wrong penalises models for finding
    real glasses that were simply never labelled."""

    def _image(self, present=(), neg=(), not_exhaustive=()):
        return {"present": set(present), "neg": set(neg), "not_exhaustive": set(not_exhaustive)}

    def test_verified_absent_means_every_detection_is_false(self):
        detections = [(0.7, [0, 0, 5, 5]), (0.2, [9, 9, 12, 12])]
        fps = federated_false_positives(self._image(neg={GLASSES_ID}), GLASSES_ID, detections, [False, False])
        assert sorted(fps) == [0.2, 0.7]

    def test_exhaustively_labelled_means_unmatched_are_false(self):
        detections = [(0.9, [0, 0, 5, 5]), (0.4, [9, 9, 12, 12])]
        fps = federated_false_positives(
            self._image(present={GLASSES_ID}), GLASSES_ID, detections, [True, False]
        )
        assert fps == [0.4]

    def test_not_exhaustive_means_unmatched_are_ignored_entirely(self):
        # There may be real, unlabelled glasses. The image leaves the
        # false-positive rate altogether rather than counting as clean.
        fps = federated_false_positives(
            self._image(present={GLASSES_ID}, not_exhaustive={GLASSES_ID}),
            GLASSES_ID, [(0.9, [0, 0, 5, 5])], [False],
        )
        assert fps is None

    def test_an_image_silent_about_the_category_is_not_evaluated(self):
        fps = federated_false_positives(self._image(), GLASSES_ID, [(0.9, [0, 0, 5, 5])], [False])
        assert fps is None


class TestThresholdCalibration:
    def test_the_budget_is_respected_exactly(self):
        fp_scores = [0.9, 0.8, 0.7, 0.6, 0.5]
        threshold = threshold_for_fp_rate(fp_scores, n_images=40, target=0.05)  # 2 allowed
        assert sum(1 for s in fp_scores if s >= threshold) == 2

    def test_the_threshold_is_the_lowest_that_fits(self):
        fp_scores = [0.9, 0.8, 0.7]
        threshold = threshold_for_fp_rate(fp_scores, n_images=40, target=0.05)
        assert threshold == pytest.approx(0.7, abs=1e-6)

    def test_a_model_quieter_than_the_budget_gets_the_floor(self):
        assert threshold_for_fp_rate([0.3], n_images=100, target=0.05) == LOW_SCORE

    def test_ties_err_on_the_side_of_fewer_false_positives(self):
        fp_scores = [0.8, 0.8, 0.8]
        threshold = threshold_for_fp_rate(fp_scores, n_images=40, target=0.05)
        assert sum(1 for s in fp_scores if s >= threshold) <= 2

    def test_no_evaluable_images_means_no_operating_point(self):
        assert threshold_for_fp_rate([0.5], n_images=0, target=0.05) is None


class TestRecallBySize:
    def test_objects_land_in_the_right_bins(self):
        rows = recall_by_size([(14.0, 0.9), (15.9, 0.1), (16.0, 0.9)], threshold=0.5)
        bin_12_16 = next(r for r in rows if r["low_px"] == 12)
        bin_16_22 = next(r for r in rows if r["low_px"] == 16)
        assert (bin_12_16["n"], bin_12_16["found"]) == (2, 1)
        assert (bin_16_22["n"], bin_16_22["found"]) == (1, 1)

    def test_an_empty_bin_has_no_recall_rather_than_zero(self):
        rows = recall_by_size([(50.0, 0.9)], threshold=0.5)
        assert next(r for r in rows if r["low_px"] == 12)["recall"] is None


class TestPromptSpans:
    CLS, SEP, DOT = 101, 102, 1012

    def test_spans_are_the_runs_between_full_stops(self):
        # [CLS] eye glasses . keys . remote control . [SEP]
        ids = [self.CLS, 5, 6, self.DOT, 7, self.DOT, 8, 9, self.DOT, self.SEP]
        spans = prompt_token_spans(ids, self.DOT, {self.CLS, self.SEP}, 3)
        assert spans == [(1, 3), (4, 5), (6, 8)]

    def test_a_miscount_is_refused_rather_than_misassigned(self):
        # Assigning scores to the wrong prompt would report "keys" recall
        # measured on wallets.
        ids = [self.CLS, 5, self.DOT, 6, self.DOT, self.SEP]
        with pytest.raises(ValueError, match="expected 3"):
            prompt_token_spans(ids, self.DOT, {self.CLS, self.SEP}, 3)


class TestSummary:
    def _record(self):
        categories = {str(c): {"instances": [], "fp_scores": [], "fp_images": 0} for c in TARGET_IDS}
        glasses = categories[str(GLASSES_ID)]
        glasses["instances"] = [(1.0, 60.0, 0.9), (5.0, 12.0, 0.3), (5.0, 13.0, 0.0)]
        glasses["fp_scores"] = [0.8, 0.5, 0.2]
        glasses["fp_images"] = 20
        return {
            "model": "fake", "seconds_per_pass": 0.1, "categories": categories,
            "confuser": {"instance_scores": [0.85, 0.1, 0.0, 0.3]},
        }

    def test_recall_is_reported_at_each_false_alarm_budget(self):
        summary = summarise(self._record())
        points = summary["categories"]["glasses"]["operating_points"]
        strict = next(p for p in points if p["fp_per_image"] == 0.05)  # 1 FP allowed of 20
        assert strict["threshold"] == pytest.approx(0.5, abs=1e-6)
        assert strict["recall"] == pytest.approx(1 / 3)

    def test_the_progress_line_renders(self):
        # Printed after every model on Colab; a crash here would come right
        # after the expensive part had finished.
        record = self._record()
        line = headline("fake", {"summary": summarise(record)})
        assert "glasses recall 0.33" in line and "100 ms/pass" in line
        assert "FAILED" in headline("fake", {"error": "RuntimeError: boom"})

    def test_the_drinking_glass_confusion_is_measured_at_the_same_threshold(self):
        # Threshold at 0.05 FP/image is 0.5; one of four tumblers scored above it.
        summary = summarise(self._record())
        assert summary["confuser"]["drinking_glasses"] == 4
        assert summary["confuser"]["called_eyeglasses"] == pytest.approx(0.25)


class TestConfusion:
    def test_an_eyeglass_detection_on_a_tumbler_counts_as_confusion(self):
        tumbler = [0, 0, 20, 40]
        assert confusion_scores([tumbler], [(0.6, [1, 1, 20, 40])], [False]) == [0.6]

    def test_a_detection_that_matched_real_glasses_is_not_confusion(self):
        # Glasses resting against a tumbler: the box found real glasses, so
        # it must not also be charged as a confusion.
        tumbler = [0, 0, 20, 40]
        assert confusion_scores([tumbler], [(0.9, [1, 1, 20, 40])], [True]) == [0.0]

    def test_a_detection_elsewhere_is_not_confusion_with_this_tumbler(self):
        assert confusion_scores([[0, 0, 20, 40]], [(0.9, [100, 100, 130, 120])], [False]) == [0.0]

    def test_the_strongest_confusion_is_kept(self):
        tumbler = [0, 0, 20, 40]
        detections = [(0.3, [0, 0, 20, 40]), (0.7, [1, 0, 20, 40])]
        assert confusion_scores([tumbler], detections, [False, False]) == [0.7]


class TestSelection:
    def _lvis(self, tmp_path):
        keys_id = 605
        data = {
            "images": [
                {"id": 1, "coco_url": "u1", "width": 640, "height": 480,
                 "neg_category_ids": [], "not_exhaustive_category_ids": []},
                {"id": 2, "coco_url": "u2", "width": 640, "height": 480,
                 "neg_category_ids": [GLASSES_ID], "not_exhaustive_category_ids": []},
                {"id": 3, "coco_url": "u3", "width": 640, "height": 480,
                 "neg_category_ids": [keys_id], "not_exhaustive_category_ids": []},
                {"id": 4, "coco_url": "u4", "width": 640, "height": 480,
                 "neg_category_ids": [], "not_exhaustive_category_ids": [GLASSES_ID]},
                {"id": 5, "coco_url": "u5", "width": 640, "height": 480,
                 "neg_category_ids": [], "not_exhaustive_category_ids": []},
            ],
            "annotations": [
                {"image_id": 1, "category_id": GLASSES_ID, "bbox": [10, 10, 40, 20]},
                {"image_id": 1, "category_id": GLASSES_ID, "bbox": [100, 100, 2, 2]},
                {"image_id": 2, "category_id": CONFUSER_DRINKING_GLASS, "bbox": [5, 5, 30, 60]},
                # A tumbler where glasses are not exhaustively labelled: unusable.
                {"image_id": 4, "category_id": CONFUSER_DRINKING_GLASS, "bbox": [5, 5, 30, 60]},
                {"image_id": 4, "category_id": GLASSES_ID, "bbox": [200, 200, 30, 12]},
                # A tumbler with glasses verified absent: usable as a confuser.
                {"image_id": 5, "category_id": CONFUSER_DRINKING_GLASS, "bbox": [9, 9, 30, 60]},
            ],
        }
        data["images"][4]["neg_category_ids"] = [GLASSES_ID]
        path = tmp_path / "lvis.json"
        path.write_text(json.dumps(data))
        return path

    def _select(self, tmp_path, **kwargs):
        options = {"n_positive": {GLASSES_ID: 1}, "n_negative_per_item": 5, "n_confuser": 5}
        options.update(kwargs)
        return {s["id"]: s for s in build_selection(str(self._lvis(tmp_path)), **options)}

    def test_positive_images_are_the_ones_swept_through_sizes(self, tmp_path):
        by_id = self._select(tmp_path)
        assert by_id[1]["positive"]
        assert not any(by_id[i]["positive"] for i in by_id if i != 1)

    def test_negatives_are_drawn_for_every_item_not_just_glasses(self, tmp_path):
        # The flaw measured on real LVIS: sampling glasses-absent images only
        # left the other items with too few images to set a false-alarm rate.
        by_id = self._select(tmp_path)
        assert 2 in by_id and GLASSES_ID in by_id[2]["neg"]
        assert 3 in by_id and 605 in by_id[3]["neg"]

    def test_tumblers_are_only_used_where_glasses_are_evaluable(self, tmp_path):
        by_id = self._select(tmp_path)
        assert by_id[5]["confuser_boxes"] == [[9, 9, 39, 69]]
        assert 4 not in by_id

    def test_federated_fields_are_carried_through(self, tmp_path):
        by_id = self._select(tmp_path)
        assert GLASSES_ID in by_id[2]["neg"]
        assert by_id[1]["not_exhaustive"] == []

    def test_annotations_too_small_to_be_fair_are_dropped(self, tmp_path):
        glasses = self._select(tmp_path)[1]["gts"][str(GLASSES_ID)]
        assert glasses == [[10, 10, 50, 30]]

    def test_the_prompt_list_covers_every_target(self):
        assert len(PROMPTS) == len(TARGET_IDS)


class TestBackgroundRun:
    def test_a_background_run_finishes_and_says_so(self, tmp_path):
        # With no models it has nothing to measure, which isolates the
        # threading and logging from any GPU work.
        out, log = tmp_path / "results.json", tmp_path / "progress.log"
        thread = start_in_background([], models=(), out=str(out), log_path=str(log))
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert "ALL DONE" in progress(str(log))

    def test_a_crash_is_written_to_the_log_not_lost_with_the_thread(self, tmp_path, monkeypatch):
        # A failure that escapes run() -- here, results that cannot be saved --
        # must reach the log. A thread that dies silently looks exactly like
        # one still working. The evaluator is replaced so nothing touches the
        # network.
        import experiments.colab.open_vocab_lvis as benchmark

        def failing_evaluator(*args, **kwargs):
            raise RuntimeError("no GPU here")

        monkeypatch.setattr(benchmark, "evaluate_model", failing_evaluator)
        log = tmp_path / "progress.log"
        unwritable = tmp_path / "missing_dir" / "results.json"
        thread = start_in_background([], models=(("fake/model", "owl"),), out=str(unwritable),
                                     log_path=str(log))
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert "CRASHED" in progress(str(log))

    def test_progress_before_any_run_is_explicit(self, tmp_path):
        assert "no progress log" in progress(str(tmp_path / "absent.log"))

    def test_models_already_measured_are_skipped(self, tmp_path):
        # A dropped session resumes rather than starting over.
        out = tmp_path / "results.json"
        out.write_text(json.dumps({"fake/model": {"error": "earlier"}}))
        messages = []
        run([], models=(("fake/model", "owl"),), out=str(out), log=messages.append)
        assert any("skip fake/model" in m for m in messages)

