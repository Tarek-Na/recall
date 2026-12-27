"""The report tables built from the exported LVIS benchmark results."""

from __future__ import annotations

import pytest

from experiments import open_vocab_benchmark as report
from experiments.colab.open_vocab_lvis import FP_PER_IMAGE_TARGETS, SIZE_BINS_PX


def _bins(found_share=0.5, n=10):
    return [[low, high, n, int(n * found_share)] for low, high in zip(SIZE_BINS_PX[:-1], SIZE_BINS_PX[1:])]


def _category(recall=0.5, fit=None, n_bins=10):
    return {
        "n_instances": n_bins * (len(SIZE_BINS_PX) - 1),
        "fp_images": 100,
        "points": [
            {"fp_per_image": fp, "threshold": 0.3, "recall": recall, "bins": _bins(recall, n_bins), "fit": fit}
            for fp in FP_PER_IMAGE_TARGETS
        ],
    }


def _export():
    fit = {"size_at_half_recall_px": 27.4, "recall_steepness": 0.1, "max_recall": 0.9, "at_bound": False}
    return {
        "available": True,
        "meta": {"gpu": "Tesla T4", "dtype": "float32"},
        "models": {
            "google/owlv2-base-patch16-ensemble": {
                "seconds_per_pass": 0.401, "wall_seconds": 1100,
                "confuser": {"drinking_glasses": 46, "called_eyeglasses": 0.087, "at_threshold": 0.2},
                "categories": {item: _category(fit=fit) for item in report.ITEMS},
            },
            "google/owlvit-base-patch32": {
                "seconds_per_pass": 0.05, "wall_seconds": 200, "confuser": None,
                "categories": {item: _category(recall=0.2, fit={**fit, "at_bound": True})
                               for item in report.ITEMS},
            },
            "iSEE-Laboratory/llmdet_tiny": {"error": "OSError: weights missing", "wall_seconds": 4},
        },
    }


class TestMergedRecall:
    def test_bins_inside_the_range_are_pooled(self):
        point = {"bins": [[0, 12, 4, 0], [12, 16, 6, 3], [16, 22, 10, 10]]}
        assert report.merged_recall(point, 0, 16) == (pytest.approx(0.3), 10)

    def test_a_range_with_no_instances_has_no_recall(self):
        point = {"bins": [[0, 12, 0, 0], [12, 16, 0, 0]]}
        assert report.merged_recall(point, 0, 16) == (None, 0)

    def test_the_merged_columns_cover_every_bin_exactly_once(self):
        # A gap or overlap would silently drop or double-count instances.
        point = {"bins": _bins()}
        total = sum(report.merged_recall(point, low, high)[1] for low, high in report.SIZE_COLUMNS)
        assert total == 10 * (len(SIZE_BINS_PX) - 1)


class TestFormat:
    def test_every_model_and_failure_appears(self):
        text = report.format_markdown(_export())
        assert "OWLv2 B/16" in text and "OWL-ViT B/32" in text
        assert "LLMDet T: OSError: weights missing" in text

    def test_a_fit_pinned_to_its_bound_is_not_reported_as_a_size(self):
        text = report.format_markdown(_export())
        owlvit_row = next(line for line in text.splitlines() if line.startswith("| OWL-ViT B/32 | 20%"))
        assert "not fitted" in owlvit_row
        owlv2_row = next(line for line in text.splitlines() if line.startswith("| OWLv2 B/16 | 50%"))
        # 50% recall with a 0.9 ceiling sits above the curve's midpoint:
        # 27.4 - ln(0.9 / 0.5 - 1) / 0.1 = 29.6 px.
        assert "| 30 px | 90% | 401 |" in owlv2_row


class TestRoomGeometry:
    def test_folded_glasses_sizes_match_the_documented_table(self):
        # docs/DETECTOR_SELECTION.md: 38, 25 and 17 px at 2, 3 and 4.5 m.
        sizes = [round(report.apparent_size_px(0.14, d)) for d in (2.0, 3.0, 4.5)]
        assert sizes == [38, 25, 17]

    def test_the_fitted_curve_is_half_its_ceiling_at_the_midpoint(self):
        fit = {"size_at_half_recall_px": 20.0, "recall_steepness": 0.3, "max_recall": 0.8}
        assert report.fitted_recall(fit, 20.0) == pytest.approx(0.4)
        assert report.fitted_recall(fit, -1e6) == pytest.approx(0.0)


class TestSizeAtRecall:
    def test_it_is_not_the_logistic_midpoint(self):
        # The midpoint is where recall reaches half the ceiling: 0.45 here.
        fit = {"size_at_half_recall_px": 30.0, "recall_steepness": 0.2, "max_recall": 0.9}
        size = report.size_at_recall(fit)
        assert size > 30.0
        assert 0.9 / (1 + __import__("math").exp(-0.2 * (size - 30.0))) == pytest.approx(0.5)

    def test_a_ceiling_below_the_level_never_gets_there(self):
        fit = {"size_at_half_recall_px": 34.0, "recall_steepness": 0.2, "max_recall": 0.31}
        assert report.size_at_recall(fit) is None

    def test_the_confusion_table_uses_its_own_sample_size(self):
        text = report.format_markdown(_export())
        assert "46 labelled drinking glasses" in text and "| OWLv2 B/16 | 9% |" in text

    def test_models_measured_on_another_library_version_are_marked(self):
        export = _export()
        export["meta"]["transformers_4.57.1_for"] = ["google/owlvit-base-patch32"]
        export["meta"]["why_4.57.1"] = "a regression"
        text = report.format_markdown(export)
        assert "| OWL-ViT B/32 † |" in text and "† Measured with transformers 4.57.1. a regression." in text

    def test_the_room_table_uses_each_fit_and_skips_unfitted_models(self):
        text = report.format_markdown(_export())
        room = text[text.index("### Read against this room"):text.index("### Every item")]
        assert "OWLv2 B/16" in room and "OWL-ViT B/32" not in room  # its fit is pinned to a bound
        assert "2 m (38 px)" in room and "4.5 m (17 px)" in room

    def test_the_half_precision_check_is_reported_per_item_and_budget(self):
        rows = {"fp32": [[fp, 0.35, 0.3, None] for fp in FP_PER_IMAGE_TARGETS],
                "fp16": [[fp, 0.34, 0.3, None] for fp in FP_PER_IMAGE_TARGETS]}
        export = {**_export(), "fp16": {
            "model": "google/owlv2-base-patch16-ensemble",
            "seconds_per_pass": {"fp32": 0.4, "fp16": 0.1},
            "items": {item: rows for item in report.ITEMS},
        }}
        text = report.format_markdown(export)
        assert "### Half precision: OWLv2 B/16" in text and "(4.0x)" in text
        assert "| glasses | 35% → 34% | 35% → 34% | 35% → 34% |" in text

    def test_missing_results_say_how_to_produce_them(self):
        text = report.format_markdown({"available": False, "reason": "run it on a GPU"})
        assert "Not measured: run it on a GPU" in text

    def test_run_reports_unavailable_without_the_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr(report, "RESULTS_FILE", tmp_path / "absent.json")
        assert report.run()["available"] is False
