"""The kit for measuring the detector on photographs of the real room.

Its output will be used to decide whether the tracker's timings can be trusted
in someone's home, and a mistake in it would not crash: labels drawn on a
different photograph, a detection charged twice, a scale applied once too
often would each produce a confident, wrong table. These tests use synthetic
photographs and a stand-in detector, so they need neither weights nor photos.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from experiments import room_photos  # noqa: E402
from perception.detection.base import Detection  # noqa: E402
from perception.detection.mock import DetectorProfile  # noqa: E402
from perception.evaluation.labeller import LabelSession, fit_scale  # noqa: E402
from perception.evaluation.labels import (  # noqa: E402
    ITEMS,
    LabelError,
    LabelledBox,
    PhotoLabels,
    StaleLabelsError,
    camera_for,
    find_photos,
    labels_path,
    load_labels,
    load_photo,
    new_labels,
    save_labels,
)
from perception.evaluation.scoring import (  # noqa: E402
    at_most_probability,
    frame_scale,
    greedy_match,
    score_photo,
    summarise,
    wilson_interval,
)


def _write_photo(path, size=(2560, 1440), rectangles=(), seed=0):
    """A textured photograph with bright rectangles standing in for items."""
    rng = np.random.default_rng(seed)
    width, height = size
    image = np.clip(rng.normal(60, 8, (height, width, 3)), 0, 255).astype(np.uint8)
    for x1, y1, x2, y2 in rectangles:
        image[y1:y2, x1:x2] = 235
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    encoded.tofile(str(path))
    return path


def _detection(label, score, xyxy):
    return Detection(camera_name="", label=label, score=score, bbox_px=np.asarray(xyxy, float), timestamp=0.0)


class TestLabelFiles:
    def test_labels_survive_a_round_trip(self, tmp_path):
        photo = _write_photo(tmp_path / "IMG_1.png", size=(400, 300))
        labels = new_labels(photo)
        labels.boxes.append(LabelledBox("glasses", (10.0, 20.0, 60.0, 45.0)))
        labels.notes = "folded, lamp on"
        save_labels(labels, photo)
        again = load_labels(photo)
        assert again.boxes == labels.boxes and again.notes == "folded, lamp on"
        assert (again.width, again.height) == (400, 300)

    def test_a_replaced_photograph_is_refused_rather_than_scored_with_old_boxes(self, tmp_path):
        photo = _write_photo(tmp_path / "IMG_1.png", size=(400, 300))
        labels = new_labels(photo)
        labels.boxes.append(LabelledBox("keys", (10.0, 20.0, 60.0, 45.0)))
        save_labels(labels, photo)
        _write_photo(photo, size=(400, 300), seed=1)  # retaken under the same name
        with pytest.raises(StaleLabelsError, match="changed since it was labelled"):
            load_labels(photo)

    def test_two_photos_with_one_stem_do_not_share_a_labels_file(self, tmp_path):
        assert labels_path(tmp_path / "IMG_1.jpg") != labels_path(tmp_path / "IMG_1.png")

    def test_an_unknown_item_is_refused(self):
        labels = PhotoLabels("a.png", 100, 100, "0" * 64, [LabelledBox("sock", (1, 1, 5, 5))])
        with pytest.raises(LabelError, match="unknown item"):
            save_labels(labels, "a.png")

    def test_a_box_outside_the_photograph_is_refused(self):
        labels = PhotoLabels("a.png", 100, 100, "0" * 64, [LabelledBox("keys", (90, 90, 140, 99))])
        with pytest.raises(LabelError, match="outside"):
            save_labels(labels, "a.png")

    def test_photos_are_found_recursively_with_their_camera_position(self, tmp_path):
        _write_photo(tmp_path / "cam_sw" / "b.png", size=(64, 48))
        _write_photo(tmp_path / "cam_ne" / "a.png", size=(64, 48))
        (tmp_path / "cam_ne" / "notes.txt").write_text("not a photo")
        photos = find_photos(tmp_path)
        assert [p.name for p in photos] == ["a.png", "b.png"]
        assert [camera_for(p, tmp_path) for p in photos] == ["cam_ne", "cam_sw"]

    def test_paths_with_non_ascii_characters_load(self, tmp_path):
        # cv2.imread fails on these under Windows; a home's folders may well have them.
        photo = _write_photo(tmp_path / "Wohnzimmer_Brille_ü.png", size=(64, 48))
        assert load_photo(photo).shape == (48, 64, 3)


class TestLabelSession:
    def _session(self, scale=0.5):
        return LabelSession(PhotoLabels("a.png", 2000, 1000, "0" * 64), display_scale=scale)

    def test_boxes_are_stored_in_photograph_pixels_whatever_the_screen(self):
        session = self._session(scale=0.5)
        box = session.add_box((10, 20), (60, 45))
        assert box.xyxy == (20.0, 40.0, 120.0, 90.0)

    def test_dragging_backwards_still_makes_a_valid_box(self):
        box = self._session().add_box((60, 45), (10, 20))
        assert box.xyxy[0] < box.xyxy[2] and box.xyxy[1] < box.xyxy[3]

    def test_a_stray_click_is_not_a_box(self):
        session = self._session()
        assert session.add_box((10, 10), (11, 12)) is None and session.labels.boxes == []

    def test_a_drag_off_the_edge_is_clipped_to_the_photograph(self):
        box = self._session(scale=0.5).add_box((900, 400), (1200, 700))
        assert box.xyxy[2] == 2000 and box.xyxy[3] == 1000

    def test_the_item_follows_the_number_keys(self):
        session = self._session()
        assert session.select_item("2") and session.item == "keys"
        assert not session.select_item("9") and session.item == "keys"
        assert session.add_box((0, 0), (40, 40)).label == "keys"

    def test_right_click_deletes_the_innermost_box(self):
        session = self._session(scale=1.0)
        big = session.add_box((0, 0), (100, 100))
        small = session.add_box((40, 40), (60, 60))
        assert session.delete_at((50, 50)) == small
        assert session.labels.boxes == [big]
        assert session.delete_at((500, 500)) is None

    def test_undo_and_the_complete_flag(self):
        session = self._session()
        session.add_box((0, 0), (40, 40))
        assert session.undo() is not None and session.undo() is None
        assert session.toggle_complete() is False and session.toggle_complete() is True

    def test_large_photographs_are_shrunk_to_fit_and_small_ones_are_not_enlarged(self):
        assert fit_scale(4032, 3024) == pytest.approx(900 / 3024)
        assert fit_scale(800, 600) == 1.0


class TestLabellerWindow:
    """The interactive loop, driven by a script instead of a person."""

    def _drive(self, monkeypatch, script):
        """Replace OpenCV's window calls; ``script`` yields (mouse events, key) per frame."""
        from perception.evaluation import labeller

        state = {"callback": None, "frames": iter(script)}
        monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
        monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
        monkeypatch.setattr(cv2, "destroyAllWindows", lambda *a, **k: None)
        monkeypatch.setattr(cv2, "getWindowProperty", lambda *a, **k: 1.0)
        monkeypatch.setattr(cv2, "setMouseCallback", lambda window, callback: state.update(callback=callback))

        def wait_key(delay):
            events, key = next(state["frames"])
            for event, x, y in events:
                state["callback"](event, x, y, 0, None)
            return key

        monkeypatch.setattr(cv2, "waitKey", wait_key)
        return labeller

    def test_a_drawn_box_is_saved_and_moving_on_saves_empty_photos_too(self, tmp_path, monkeypatch):
        first = _write_photo(tmp_path / "cam_sw" / "a.png", size=(800, 600))
        second = _write_photo(tmp_path / "cam_sw" / "b.png", size=(800, 600), seed=1)
        drag = [(cv2.EVENT_LBUTTONDOWN, 100, 100), (cv2.EVENT_MOUSEMOVE, 150, 130),
                (cv2.EVENT_LBUTTONUP, 160, 140)]
        script = [
            ([], ord("2")),        # choose keys
            (drag, 255),           # draw one box
            ([], ord("n")),        # next photo: saves a.png
            ([], ord("q")),        # quit on b.png: saves it with no boxes
        ]
        labeller = self._drive(monkeypatch, script)
        assert labeller.run_labeller([first, second], tmp_path) == 2
        saved = load_labels(first)
        assert [(b.label, b.xyxy) for b in saved.boxes] == [("keys", (100.0, 100.0, 160.0, 140.0))]
        assert load_labels(second).boxes == [] and load_labels(second).complete

    def test_closing_the_window_saves_and_stops(self, tmp_path, monkeypatch):
        photo = _write_photo(tmp_path / "a.png", size=(400, 300))
        labeller = self._drive(monkeypatch, [([], 255)])
        monkeypatch.setattr(cv2, "getWindowProperty", lambda *a, **k: 0.0)
        assert labeller.run_labeller([photo], tmp_path) == 1
        assert load_labels(photo) is not None


class TestScoring:
    def test_frames_are_shrunk_to_the_camera_width_but_never_enlarged(self):
        assert frame_scale(4032, 1280) == pytest.approx(1280 / 4032)
        assert frame_scale(640, 1280) == 1.0

    def test_one_detection_cannot_find_two_objects(self):
        truths = [_detection("keys", 1.0, (0, 0, 10, 10)), _detection("keys", 1.0, (1, 0, 11, 10))]
        scores, matched = greedy_match(truths, [_detection("keys", 0.9, (0, 0, 10.5, 10))])
        assert sorted(scores) == [0.0, 0.9] and matched == [True]

    def test_sizes_are_measured_in_the_camera_frame(self):
        # A 200x50 box in a 2560-wide photo is 100x25 in a 1280 px frame: 50 px across.
        labels = PhotoLabels("a.png", 2560, 1440, "0" * 64, [LabelledBox("remote", (100, 100, 300, 150))])
        outcome = score_photo(labels, [], scale=0.5)
        assert outcome.objects[0].size_px == pytest.approx(50.0)

    def test_false_alarms_are_only_counted_on_complete_photos(self):
        # On an incomplete photo an unboxed phone the detector finds is not its fault.
        stray = [_detection("phone", 0.8, (500, 500, 540, 580))]
        complete = score_photo(PhotoLabels("a.png", 1280, 720, "0" * 64), stray, 1.0)
        incomplete = score_photo(PhotoLabels("b.png", 1280, 720, "0" * 64, complete=False), stray, 1.0)
        assert complete.false_alarm_scores["phone"] == [0.8]
        assert incomplete.false_alarm_scores == {}

    def test_wilson_interval_behaves_at_the_extremes(self):
        low, high = wilson_interval(0, 3)
        assert low == 0.0 and 0.5 < high < 0.6
        low, high = wilson_interval(3, 3)
        assert 0.4 < low < 0.5 and high == 1.0
        assert wilson_interval(0, 0) == (0.0, 1.0)

    def test_the_prediction_check_is_the_exact_binomial_when_chances_are_equal(self):
        from math import comb

        expected = sum(comb(10, k) * 0.7 ** k * 0.3 ** (10 - k) for k in range(4))
        assert at_most_probability([0.7] * 10, 3) == pytest.approx(expected)
        assert at_most_probability([0.2, 0.9], 2) == pytest.approx(1.0)

    def test_summary_uses_each_items_own_curve_for_the_prediction(self):
        # Glasses and keys of the same apparent size: the benchmark expects
        # most of the glasses and almost none of the keys.
        labels = PhotoLabels("a.png", 1280, 720, "0" * 64, [
            LabelledBox("glasses", (100, 100, 140, 130)),
            LabelledBox("keys", (300, 100, 340, 130)),
        ])
        outcome = score_photo(labels, [], 1.0)
        summary = summarise([outcome], {"glasses": 0.3, "keys": 0.47})
        profile = DetectorProfile.measured_per_item()
        size = np.sqrt(40 * 30)
        assert summary["items"]["glasses"]["predicted_found"] == pytest.approx(profile.recall_at(size, "glasses"))
        assert summary["items"]["keys"]["predicted_found"] < 0.2 < summary["items"]["glasses"]["predicted_found"]

    def test_recall_is_counted_at_the_threshold_and_misses_are_listed_largest_first(self):
        labels = PhotoLabels("a.png", 1280, 720, "0" * 64, [
            LabelledBox("glasses", (0, 0, 20, 20)),
            LabelledBox("glasses", (100, 100, 160, 160)),
            LabelledBox("glasses", (300, 300, 330, 330)),
        ])
        detections = [
            _detection("glasses", 0.50, (0, 0, 20, 20)),       # found
            _detection("glasses", 0.10, (100, 100, 160, 160)),  # below threshold: missed
            _detection("glasses", 0.40, (700, 400, 740, 430)),  # matches nothing
        ]
        summary = summarise([score_photo(labels, detections, 1.0)], {"glasses": 0.3})
        glasses = summary["items"]["glasses"]
        assert (glasses["n_objects"], glasses["n_found"]) == (3, 1)
        assert glasses["false_alarms"] == 1 and glasses["false_alarms_per_photo"] == 1.0
        assert [row["size_px"] for row in glasses["missed"]] == [60.0, 30.0]
        assert glasses["missed"][0]["best_score"] == pytest.approx(0.10)
        assert sum(row["n"] for row in glasses["by_size"]) == 3


class _BrightBoxDetector:
    """Reports every bright blob as glasses, and counts how often it is asked."""

    labels = ("glasses",)

    def __init__(self):
        self.calls = 0
        self.frame_widths = []

    def detect(self, frame, camera_name, timestamp):
        self.calls += 1
        self.frame_widths.append(frame.shape[1])
        mask = (frame[..., 0] > 200).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        return [
            _detection("glasses", 0.9, (x, y, x + w, y + h))
            for x, y, w, h, area in stats[1:] if area > 4
        ]


class TestWorkflow:
    @pytest.fixture
    def room(self, tmp_path):
        photos = tmp_path / "photos"
        with_glasses = _write_photo(photos / "cam_sw" / "table.png", rectangles=[(1000, 600, 1100, 660)])
        empty = _write_photo(photos / "cam_ne" / "empty.png", seed=2)
        unlabelled = _write_photo(photos / "cam_ne" / "later.png", seed=3)
        labels = new_labels(with_glasses)
        labels.boxes.append(LabelledBox("glasses", (1000.0, 600.0, 1100.0, 660.0)))
        save_labels(labels, with_glasses)
        save_labels(new_labels(empty), empty)
        return {"photos": photos, "cache": tmp_path / "cache", "unlabelled": unlabelled}

    def _benchmark(self, tmp_path, threshold=0.3):
        path = tmp_path / "lvis.json"
        points = [{"fp_per_image": fp, "threshold": threshold} for fp in (0.01, 0.05, 0.2)]
        path.write_text(json.dumps({"models": {room_photos.BENCHMARK_MODEL: {
            "categories": {item: {"points": points} for item in ITEMS}}}}))
        return path

    def test_nothing_is_reported_before_there_is_anything_to_report(self, tmp_path):
        result = room_photos.run(tmp_path / "none", cache_dir=tmp_path / "cache")
        assert result["available"] is False and "no photographs" in result["reason"]
        assert "Not measured yet" in room_photos.format_markdown(result)

    def test_detect_then_report_end_to_end(self, room, tmp_path):
        detector = _BrightBoxDetector()
        ran = room_photos.detect(room["photos"], model="stand-in", detector=detector,
                                 cache_dir=room["cache"], log=lambda message: None)
        assert ran == 2 and detector.calls == 2  # the unlabelled photo is skipped
        assert detector.frame_widths == [1280, 1280]  # 2560 px photos, framed as the camera would

        result = room_photos.run(room["photos"], model="stand-in", cache_dir=room["cache"],
                                 benchmark_file=self._benchmark(tmp_path))
        glasses = result["items"]["glasses"]
        assert result["available"] and result["photos"] == 2 and result["complete_photos"] == 2
        assert (glasses["n_objects"], glasses["n_found"], glasses["false_alarms"]) == (1, 1, 0)
        assert result["left_out"] == [{"photo": "later.png", "reason": "not labelled"}]
        assert sorted(result["cameras"]) == ["cam_ne", "cam_sw"]
        text = room_photos.format_markdown(result)
        assert "| glasses | 1 | 1 |" in text

    def test_cached_detections_are_reused(self, room):
        detector = _BrightBoxDetector()
        for _ in range(2):
            room_photos.detect(room["photos"], model="stand-in", detector=detector,
                               cache_dir=room["cache"], log=lambda message: None)
        assert detector.calls == 2

    def test_a_retaken_photo_is_left_out_until_it_is_labelled_again(self, room, tmp_path):
        room_photos.detect(room["photos"], model="stand-in", detector=_BrightBoxDetector(),
                           cache_dir=room["cache"], log=lambda message: None)
        _write_photo(room["photos"] / "cam_sw" / "table.png", rectangles=[(10, 10, 60, 60)], seed=9)
        result = room_photos.run(room["photos"], model="stand-in", cache_dir=room["cache"],
                                 benchmark_file=self._benchmark(tmp_path))
        reasons = {row["photo"]: row["reason"] for row in result["left_out"]}
        assert "changed since it was labelled" in reasons["table.png"]
        assert result["items"]["glasses"]["n_objects"] == 0

    def test_a_shortfall_against_the_benchmark_is_called_out(self, room, tmp_path):
        class BlindDetector(_BrightBoxDetector):
            def detect(self, frame, camera_name, timestamp):
                return []

        room_photos.detect(room["photos"], model="stand-in", detector=BlindDetector(),
                           cache_dir=room["cache"], log=lambda message: None)
        result = room_photos.run(room["photos"], model="stand-in", cache_dir=room["cache"],
                                 benchmark_file=self._benchmark(tmp_path))
        glasses = result["items"]["glasses"]
        assert glasses["n_found"] == 0 and glasses["missed"][0]["photo"] == "table.png"
        # One 39 px pair missed: the curve predicted it found about 77% of the
        # time, so a lone miss is not yet evidence -- the report must not claim it is.
        assert glasses["p_this_few_or_fewer"] > 0.05
        assert "fewer found than the benchmark predicts" not in room_photos.format_markdown(result)

    def test_the_benchmark_thresholds_are_read_for_the_right_model(self):
        thresholds = room_photos.benchmark_thresholds()
        if not thresholds:
            pytest.skip("results/open_vocab_lvis.json not present")
        assert thresholds["glasses"] == pytest.approx(0.29507)
        assert set(thresholds) == set(ITEMS)

    def test_the_prompts_are_the_benchmarks_word_for_word(self):
        # Its thresholds were calibrated on these phrasings and no others.
        from experiments.colab.open_vocab_lvis import TARGETS

        assert room_photos.PROMPTS == {prompt: label for label, prompt in TARGETS.values()}

    def test_review_images_are_written_for_scored_photos(self, room, tmp_path, monkeypatch):
        monkeypatch.setattr(room_photos, "benchmark_thresholds", lambda *a, **k: {"glasses": 0.3})
        room_photos.detect(room["photos"], model="stand-in", detector=_BrightBoxDetector(),
                           cache_dir=room["cache"], log=lambda message: None)
        written = room_photos.render_review(room["photos"], tmp_path / "review", model="stand-in",
                                            cache_dir=room["cache"])
        assert written == 2
        assert load_photo(tmp_path / "review" / "cam_sw_table.jpg").shape[1] == 1280
