"""The statistics of the miss-persistence measurement, checked before any GPU time is spent.

A wrong correlation would not crash: it would hand the simulation a plausible
number that sets how hard the tracker is tested. So each step is checked against
data whose answer is known.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import experiments.colab.miss_persistence as mp
from experiments.colab import open_vocab_lvis as base

RESULTS = Path(__file__).resolve().parent.parent / "results" / "open_vocab_lvis.json"


def _equicorrelated_hits(p, rho, looks, n, seed=0):
    """Histogram of hits for ``n`` items under exactly the model being estimated."""
    rng = np.random.default_rng(seed)
    shared = rng.standard_normal((n, 1))
    own = rng.standard_normal((n, looks))
    latent = math.sqrt(rho) * shared + math.sqrt(1 - rho) * own
    hits = (latent < mp.normal_quantile(p)).sum(axis=1)
    values, counts = np.unique(hits, return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(values, counts)}


def test_thresholds_are_the_benchmark_operating_point():
    owl = json.loads(RESULTS.read_text(encoding="utf-8"))["models"][mp.MODEL]["categories"]
    for item, threshold in mp.THRESHOLDS.items():
        point = min(owl[item]["points"], key=lambda pt: abs(pt["fp_per_image"] - 0.05))
        assert point["threshold"] == pytest.approx(threshold, abs=1e-5)


def test_normal_quantile_inverts_the_cdf():
    for p in (0.01, 0.2, 0.5, 0.77, 0.99):
        assert mp.normal_cdf(mp.normal_quantile(p)) == pytest.approx(p, abs=1e-9)


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.6, 0.9, 0.99])
@pytest.mark.parametrize("h", [-1.5, 0.0, 0.8])
def test_bivariate_normal_matches_scipy(h, rho):
    from scipy.stats import multivariate_normal
    expected = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([h, h])
    assert mp.bivariate_normal_both_below(h, rho) == pytest.approx(expected, abs=2e-4)


@pytest.mark.parametrize("p, rho", [(0.4, 0.7), (0.15, 0.5), (0.7, 0.9)])
def test_correlation_is_recovered_from_simulated_looks(p, rho):
    stats = mp.persistence_stats(_equicorrelated_hits(p, rho, looks=6, n=4000), looks=6)
    assert stats["p"] == pytest.approx(p, abs=0.03)
    assert stats["rho"] == pytest.approx(rho, abs=0.06)


def test_independent_looks_give_no_correlation():
    stats = mp.persistence_stats(_equicorrelated_hits(0.4, 0.0, looks=6, n=4000), looks=6)
    assert stats["rho"] < 0.05
    assert stats["never_found"] == pytest.approx(stats["never_found_if_independent"], abs=0.02)


def test_correlation_maps_to_the_mocks_time_constant():
    tau = mp.implied_correlation_s(0.8, interval_s=2.0)
    assert math.exp(-2.0 / tau) == pytest.approx(0.8)
    assert mp.implied_correlation_s(0.0) == 0.0
    assert mp.implied_correlation_s(None) is None


def test_items_are_not_pooled_across_sizes():
    """Two sizes, each independent, at very different recall: the item must still read as independent."""
    result = {"looks": 6, "histograms": {
        "phone|12-16": _equicorrelated_hits(0.05, 0.0, 6, 3000, seed=1),
        "phone|40-55": _equicorrelated_hits(0.7, 0.0, 6, 3000, seed=2),
    }}
    assert mp.summarise(result)["by_item"]["phone"]["rho"] < 0.05


def test_size_bins():
    assert mp.size_bin(7.9) is None
    assert mp.size_bin(8.0) == (8, 12)
    assert mp.size_bin(79.9) == (55, 80)
    assert mp.size_bin(80.0) is None


def test_perturbations_are_reproducible_and_in_range():
    specs = mp.perturbation_specs(50, seed=3)
    assert specs == mp.perturbation_specs(50, seed=3)
    for spec in specs:
        assert mp.NOISE_SIGMA[0] <= spec["noise_sigma"] <= mp.NOISE_SIGMA[1]
        assert mp.BRIGHTNESS[0] <= spec["brightness"] <= mp.BRIGHTNESS[1]
        assert mp.JPEG_QUALITY[0] <= spec["jpeg_quality"] <= mp.JPEG_QUALITY[1]
        assert all(abs(s) <= mp.MAX_SHIFT_PX for s in spec["shift"])


def test_perturb_shifts_content_and_keeps_the_frame():
    array = np.full((72, 128, 3), 128, np.uint8)
    array[30:40, 60:70] = 255
    spec = {"noise_sigma": 0.0, "brightness": 1.0, "jpeg_quality": 95, "shift": (1, 0), "noise_seed": 0}
    out = np.asarray(mp.perturb(Image.fromarray(array), spec))
    assert out.shape == array.shape
    assert out[35, 70, 0] > 200 and out[35, 60, 0] < 170  # moved one pixel right


def test_measure_end_to_end_with_a_fake_detector(monkeypatch):
    """Boxes go through framing, shifting and matching; a detector that always finds the
    glasses must give hits in every look, one that never does in none."""
    entry = {"id": 1, "url": "", "width": 640, "height": 480, "positive": True,
             "gts": {"995": [[300.0, 200.0, 340.0, 230.0]]}}
    last, original = {}, base.camera_frame

    def framing(source, factor):
        frame, geometry = original(source, factor)
        last["geometry"] = geometry
        return frame, geometry

    class Fake:
        torch = None

        def __init__(self, name, device, dtype, finds=True):
            pass

        def detect(self, image, prompts):
            if not Fake.finds:
                return []
            box = base.frame_box(entry["gts"]["995"][0], 640, 480, last["geometry"])
            return [(0, 0.9, box)]

    monkeypatch.setattr(base, "load_image", lambda e: Image.new("RGB", (640, 480), (90, 90, 90)))
    monkeypatch.setattr(base, "camera_frame", framing)
    monkeypatch.setattr(base, "OwlAdapter", Fake)
    for finds, expected in ((True, "6"), (False, "0")):
        Fake.finds = finds
        result = mp.measure([entry], looks=6, device="cpu")
        assert result["histograms"], "some framing must put the glasses in the measured size range"
        assert all(set(h) == {expected} for h in result["histograms"].values())
