"""Does OWLv2 miss the same object the same way, frame after frame? Measured on a GPU.

The tracker's absence arithmetic assumes every sweep is an independent chance to
find an object. ``experiments/correlated_misses.py`` showed that if misses
persist for even 10-30 s, phones and wallets sitting still are reported gone
many times an hour -- but how long a real detector's misses persist was never
measured. This measures the part of it that can be measured without a camera.

A fixed camera looking at an unchanged scene does not see the same image twice:
sensor noise, video compression, a flicker of auto-exposure and a pixel of
vibration differ from frame to frame. So each LVIS photograph, framed as a
1280x720 camera would record it (as in ``open_vocab_lvis.py``), is shown to
OWLv2 B/16 ``K`` times, each with an independent random draw of those
differences, and every labelled item records whether it was found in each.

If misses were independent, an item found in half the frames would be found in
about half of *each* item's ``K`` looks. If they are correlated, items split
into ones found almost every time and ones almost never found. The statistic is
the **tetrachoric correlation** between two looks at one item -- the latent
correlation of the very model ``MockDetector`` uses for ``miss_correlation_s``,
so the result plugs straight into the simulation.

What it cannot measure, stated up front
---------------------------------------
- **How fast the correlation decays.** The perturbations stand for frames a few
  seconds apart. Over hours the light moves and the scene changes; that is only
  visible in recorded video of the real room. Mapping the correlation to a time
  assumes exponential decay from one sweep to the next, and if part of the
  correlation is permanent (an object that is simply hard from that view), the
  real persistence is longer than the mapped time -- so the time is a lower
  bound on what the tracker faces.
- **Whether the perturbation sizes are right.** They are assumptions about
  consecutive frames of a consumer IP camera indoors, not measurements of one.
- LVIS photographs are eye-level; the cameras are ceiling corners.

Run on Colab next to ``open_vocab_lvis.py`` (written to the same directory); the
pure logic has no heavy imports and is unit-tested locally in
``tests/test_miss_persistence.py``.
"""

from __future__ import annotations

import json
import math
import random
import threading
import time

try:  # the benchmark sits next to this file on Colab, and in experiments.colab locally
    import open_vocab_lvis as base
except ImportError:  # pragma: no cover - exercised by whichever path is not current
    from experiments.colab import open_vocab_lvis as base

MODEL = "google/owlv2-base-patch16-ensemble"
LOOKS = 6
"""Perturbed looks per framed photograph."""
SWEEP_S = 2.0
"""What one look apart stands for: one sweep of the live system."""
SIZE_BINS_PX = (8, 12, 16, 22, 30, 40, 55, 80)
"""Equivalent sizes in a 1280 px frame worth measuring; outside them, recall is ~0 or ~saturated."""

THRESHOLDS = {
    # From results/open_vocab_lvis.json, OWLv2 B/16 at 0.05 false alarms per image
    # per item -- the operating point MockDetector's recall curves assume.
    "glasses": 0.29507,
    "keys": 0.4656,
    "wallet": 0.38369,
    "remote": 0.33437,
    "phone": 0.31402,
}

# Assumed frame-to-frame differences of a consumer IP camera indoors.
NOISE_SIGMA = (1.0, 4.0)
"""Gaussian sensor noise, in 8-bit levels, drawn per look."""
BRIGHTNESS = (0.97, 1.03)
"""Auto-exposure flicker, as a gain."""
JPEG_QUALITY = (70, 95)
"""Stands in for H.264 re-encoding, which differs every frame."""
MAX_SHIFT_PX = 1
"""Vibration and sub-pixel jitter of the mount."""


# ---------------------------------------------------------------------------
# Pure logic: no heavy imports, unit-tested locally.
# ---------------------------------------------------------------------------


def perturbation_specs(n: int, seed: int) -> list[dict]:
    """``n`` independent draws of the frame-to-frame differences."""
    rng = random.Random(seed)
    return [{
        "noise_sigma": rng.uniform(*NOISE_SIGMA),
        "brightness": rng.uniform(*BRIGHTNESS),
        "jpeg_quality": rng.randint(*JPEG_QUALITY),
        "shift": (rng.randint(-MAX_SHIFT_PX, MAX_SHIFT_PX), rng.randint(-MAX_SHIFT_PX, MAX_SHIFT_PX)),
        "noise_seed": rng.randrange(2**31),
    } for _ in range(n)]


def size_bin(size_px: float, bins=SIZE_BINS_PX):
    """The ``(low, high)`` bin a size falls in, or ``None`` outside the measured range."""
    for low, high in zip(bins, bins[1:]):
        if low <= size_px < high:
            return (low, high)
    return None


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def normal_quantile(p: float) -> float:
    """Inverse of :func:`normal_cdf`, by bisection: exact enough and dependency-free."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    low, high = -10.0, 10.0
    for _ in range(100):
        mid = (low + high) / 2.0
        if normal_cdf(mid) < p:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def bivariate_normal_both_below(h: float, rho: float, steps: int = 2000) -> float:
    """``P(X < h, Y < h)`` for standard normals with correlation ``rho``.

    By integrating the conditional over X: ``∫ φ(x) Φ((h - ρx)/√(1-ρ²)) dx`` on
    ``(-8, h)``, with Simpson's rule. Accurate to well under 1e-4 for |ρ| ≤ 0.995,
    which is far finer than the sampling error of any estimate it feeds.
    """
    if abs(rho) >= 1.0:
        raise ValueError("rho must be strictly between -1 and 1")
    lower = -8.0
    if h <= lower:
        return 0.0
    scale = math.sqrt(1.0 - rho * rho)
    n = steps if steps % 2 == 0 else steps + 1
    width = (h - lower) / n

    def f(x):
        return math.exp(-x * x / 2.0) / math.sqrt(2.0 * math.pi) * normal_cdf((h - rho * x) / scale)

    total = f(lower) + f(h)
    for i in range(1, n):
        total += (4 if i % 2 else 2) * f(lower + i * width)
    return total * width / 3.0


def tetrachoric(p: float, p_both: float) -> float | None:
    """Latent correlation of two looks, given ``P(hit)`` and ``P(both hit)``.

    The model ``MockDetector`` uses: a look hits when a standard normal falls
    below ``h = Φ⁻¹(p)``; two looks' normals have correlation ρ. Solved by
    bisection on ρ in [0, 0.995]; ``None`` when ``p`` is 0 or 1 (no information).
    Clipped at the ends: independent or worse gives 0, near-certain agreement 0.995.
    """
    if not 0.0 < p < 1.0:
        return None
    h = normal_quantile(p)
    if p_both <= p * p:
        return 0.0
    low, high = 0.0, 0.995
    if p_both >= bivariate_normal_both_below(h, high):
        return high
    for _ in range(40):
        mid = (low + high) / 2.0
        if bivariate_normal_both_below(h, mid) < p_both:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def implied_correlation_s(rho: float | None, interval_s: float = SWEEP_S) -> float | None:
    """The ``miss_correlation_s`` that gives correlation ``rho`` between looks ``interval_s`` apart."""
    if rho is None:
        return None
    if rho <= 0.0:
        return 0.0
    if rho >= 1.0:
        return math.inf
    return -interval_s / math.log(rho)


def persistence_stats(hit_counts: dict, looks: int) -> dict:
    """Statistics from a histogram ``{n_hits: n_instances}`` of items each looked at ``looks`` times.

    ``p`` is the fraction of looks that hit; ``p_both`` the fraction of ordered
    pairs of distinct looks at one item that both hit. Under independence the
    share of items never found would be about ``(1 - p)^looks``; the measured
    share beside it is the plainest sign of correlation.
    """
    counts = {int(k): int(v) for k, v in hit_counts.items() if int(v) > 0}
    n = sum(counts.values())
    if n == 0 or looks < 2:
        return {"instances": n, "p": None, "p_both": None, "rho": None, "correlation_s": None,
                "never_found": None, "never_found_if_independent": None}
    p = sum(k * v for k, v in counts.items()) / (n * looks)
    p_both = sum(v * k * (k - 1) for k, v in counts.items()) / (n * looks * (looks - 1))
    rho = tetrachoric(p, p_both)
    return {
        "instances": n,
        "p": p,
        "p_both": p_both,
        "rho": rho,
        "correlation_s": implied_correlation_s(rho),
        "never_found": counts.get(0, 0) / n,
        "never_found_if_independent": (1.0 - p) ** looks,
        "always_found": counts.get(looks, 0) / n,
        "always_found_if_independent": p ** looks,
    }


# ---------------------------------------------------------------------------
# GPU part: runs on Colab.
# ---------------------------------------------------------------------------


def perturb(frame, spec):
    """``frame`` (PIL, RGB) with one draw of frame-to-frame differences applied. Returns PIL."""
    import cv2
    import numpy as np
    from PIL import Image

    array = np.asarray(frame.convert("RGB"), dtype=np.float32)
    array = array * spec["brightness"]
    rng = np.random.default_rng(spec["noise_seed"])
    array = array + rng.normal(0.0, spec["noise_sigma"], size=array.shape)
    array = np.clip(array, 0, 255).astype(np.uint8)
    dx, dy = spec["shift"]
    if dx or dy:
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        array = cv2.warpAffine(array, matrix, (array.shape[1], array.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    ok, encoded = cv2.imencode(".jpg", array[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(spec["jpeg_quality"])])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return Image.fromarray(cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1])


def _shifted(box, shift):
    dx, dy = shift
    return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]


def measure(selection, looks=LOOKS, device="cuda", dtype="float16", seed=0, log=print) -> dict:
    """Hit histograms per item and size bin, over the positive images of ``selection``."""
    adapter = base.OwlAdapter(MODEL, device=device, dtype=dtype)
    labels = {category_id: base.TARGETS[category_id][0] for category_id in base.TARGET_IDS}
    histograms: dict = {}
    passes, timings, framed = 0, [], 0
    positives = [entry for entry in selection if entry["positive"]]
    for n, entry in enumerate(positives):
        if base._STOP.is_set():
            raise base.Stopped(f"stopped at image {n}")
        source = base.load_image(entry)
        for f_index, factor in enumerate(base.PADDING_FACTORS):
            frame, geometry = base.camera_frame(source, factor)
            frame_w = geometry[0]
            wanted = {}
            for category_id in base.TARGET_IDS:
                boxes = [base.frame_box(b, entry["width"], entry["height"], geometry)
                         for b in entry["gts"].get(str(category_id), [])]
                sized = [(box, size_bin(base.equivalent_size_px(base.box_size_px(box), frame_w))) for box in boxes]
                if any(bin_ is not None for _, bin_ in sized):
                    wanted[category_id] = sized
            if not wanted:
                continue
            framed += 1
            hits = {category_id: [0] * len(sized) for category_id, sized in wanted.items()}
            for spec in perturbation_specs(looks, seed=hash((seed, entry["id"], f_index)) & 0x7FFFFFFF):
                started = time.perf_counter()
                detections = adapter.detect(perturb(frame, spec), base.PROMPTS)
                if device == "cuda":
                    adapter.torch.cuda.synchronize()
                timings.append(time.perf_counter() - started)
                passes += 1
                for index, category_id in enumerate(base.TARGET_IDS):
                    if category_id not in wanted:
                        continue
                    mine = [(score, box) for label, score, box in detections if label == index]
                    gts = [_shifted(box, spec["shift"]) for box, _ in wanted[category_id]]
                    scores, _ = base.greedy_match(gts, mine)
                    threshold = THRESHOLDS[labels[category_id]]
                    for i, score in enumerate(scores):
                        if score is not None and score >= threshold:
                            hits[category_id][i] += 1
            for category_id, sized in wanted.items():
                for (_, bin_), count in zip(sized, hits[category_id]):
                    if bin_ is None:
                        continue
                    key = f"{labels[category_id]}|{bin_[0]}-{bin_[1]}"
                    bucket = histograms.setdefault(key, {})
                    bucket[str(count)] = bucket.get(str(count), 0) + 1
        if (n + 1) % 25 == 0:
            log(f"  {n + 1}/{len(positives)} images, {passes} passes")
    ordered = sorted(timings)
    return {"model": MODEL, "dtype": dtype, "looks": looks, "framed_photographs": framed, "passes": passes,
            "seconds_per_pass": ordered[len(ordered) // 2] if ordered else None, "histograms": histograms}


def start_in_background(selection, out="/content/miss_persistence.json",
                        log_path="/content/miss_persistence.log", **kwargs):
    """Run :func:`measure` on a thread, logging to ``log_path``; poll with :func:`base.progress`."""
    base._STOP.clear()

    def log(message):
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%H:%M:%S')} {message}\n")

    def work():
        try:
            log("started")
            result = measure(selection, log=log, **kwargs)
            with open(out, "w", encoding="utf-8") as handle:
                json.dump(result, handle)
            log("done")
        except base.Stopped as stop:
            log(f"stopped: {stop}")
        except Exception as error:  # noqa: BLE001 - the thread must report, not vanish
            log(f"failed: {type(error).__name__}: {error}")

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


def summarise(result: dict) -> dict:
    """Per item and size bin, and per item the instance-weighted mean of its bins' correlation.

    Not the correlation of the item's histograms pooled across bins: pooling
    mixes sizes found 70% of the time with sizes found 5% of the time, and that
    spread alone looks like correlation even when every look is independent.
    """
    looks = result["looks"]
    rows = {key: persistence_stats(histogram, looks) for key, histogram in sorted(result["histograms"].items())}
    by_item: dict = {}
    for key, stats in rows.items():
        if stats["rho"] is None:
            continue
        item = key.split("|")[0]
        weight, total = by_item.get(item, (0, 0.0))
        by_item[item] = (weight + stats["instances"], total + stats["instances"] * stats["rho"])
    items = {}
    for item, (weight, total) in sorted(by_item.items()):
        rho = total / weight
        items[item] = {"instances": weight, "rho": rho, "correlation_s": implied_correlation_s(rho)}
    return {"looks": looks, "by_bin": rows, "by_item": items}
