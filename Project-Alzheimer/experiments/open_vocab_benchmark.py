"""Open-vocabulary detectors measured against human labels.

The measurement runs on a GPU, in ``experiments/colab/open_vocab_lvis.py``:
eight models at 2,503 forward passes each are beyond the development laptop.
That run exports summaries and fitted recall curves, which are saved in
``results/open_vocab_lvis.json``; this module only reads that file and turns it
into the report's tables, the same way every other experiment feeds
``run_all``. It cannot regenerate the file -- only the Colab run can.
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS_FILE = Path(__file__).resolve().parent.parent / "results" / "open_vocab_lvis.json"
FP16_FILE = RESULTS_FILE.with_name("open_vocab_lvis_fp16.json")
"""The leading model re-run in half precision, on the same images."""

HEADLINE_FP_PER_IMAGE = 0.05
"""The operating point the tables use: one false alarm in twenty images."""

ITEMS = ("glasses", "keys", "wallet", "remote", "phone")

SIZE_COLUMNS = ((0, 16), (16, 22), (22, 30), (30, 40), (40, 55), (55, 100), (100, 100_000))
"""Merged size bins for the glasses table. The project's own geometry puts
folded glasses at 17-38 px from a corner camera, so the columns are finest
there."""

FOCAL_PX = 537.0
"""The synthetic room's camera: 1280 px wide with a 100 degree horizontal field of view."""
FOLDED_GLASSES_M = 0.14
ROOM_DISTANCES_M = (2.0, 3.0, 4.5)
"""A corner camera in a 5 x 4 m room is 2-6 m from anything; these are the
distances ``docs/DETECTOR_SELECTION.md`` tabulates."""

DISPLAY_NAMES = {
    "omlab/omdet-turbo-swin-tiny-hf": "OmDet-Turbo (Swin-T)",
    "google/owlvit-base-patch32": "OWL-ViT B/32",
    "google/owlv2-base-patch16-ensemble": "OWLv2 B/16",
    "IDEA-Research/grounding-dino-tiny": "Grounding DINO T",
    "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg": "MM-Grounding DINO T",
    "iSEE-Laboratory/llmdet_tiny": "LLMDet T",
    "IDEA-Research/grounding-dino-base": "Grounding DINO B",
    "google/owlv2-large-patch14-ensemble": "OWLv2 L/14",
}


def run() -> dict:
    if not RESULTS_FILE.exists():
        return {
            "available": False,
            "reason": "no results/open_vocab_lvis.json yet; run experiments/colab/open_vocab_lvis.py on a GPU",
        }
    data = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    data["available"] = True
    if FP16_FILE.exists():
        data["fp16"] = json.loads(FP16_FILE.read_text(encoding="utf-8"))
    return data


def format_fp16(check: dict) -> list[str]:
    """FP32 against FP16 recall, per item and false-alarm budget."""
    budgets = [row[0] for row in check["items"]["glasses"]["fp32"]]
    speed = check["seconds_per_pass"]
    lines = [
        "",
        f"### Half precision: {_name(check['model'])}",
        "",
        f"FP16 took {speed['fp16'] * 1000:.0f} ms per pass against {speed['fp32'] * 1000:.0f} ms in FP32 "
        f"({speed['fp32'] / speed['fp16']:.1f}x). Recall, FP32 → FP16:",
        "",
        "| Item | " + " | ".join(f"{b:g} false alarms/image" for b in budgets) + " |",
        "|---|" + "---|" * len(budgets),
    ]
    for item in ITEMS:
        rows = check["items"][item]
        cells = [f"{_percent(a[1])} → {_percent(b[1])}" for a, b in zip(rows["fp32"], rows["fp16"])]
        lines.append(f"| {item} | " + " | ".join(cells) + " |")
    return lines


def operating_point(category: dict, fp_per_image: float = HEADLINE_FP_PER_IMAGE):
    return next((p for p in category["points"] if p["fp_per_image"] == fp_per_image), None)


def merged_recall(point: dict, low: float, high: float):
    """Recall over the size bins lying inside ``[low, high)``, and how many instances."""
    inside = [(n, found) for bin_low, bin_high, n, found in point["bins"]
              if bin_low >= low and bin_high <= high]
    total = sum(n for n, _ in inside)
    return (sum(found for _, found in inside) / total if total else None), total


def size_at_recall(fit: dict, level: float = 0.5):
    """Apparent size where the fitted curve reaches ``level`` recall, or ``None``.

    Not ``fit["size_at_half_recall_px"]``: in ``DetectorProfile``'s logistic
    that parameter is where recall reaches half of the *ceiling*. For OWL-ViT,
    whose ceiling here is 0.31, it marks 16% recall -- reading it as 50% would
    flatter the weakest model most. ``None`` when the ceiling never gets there.
    """
    import math

    ceiling = fit["max_recall"]
    if ceiling <= level:
        return None
    return fit["size_at_half_recall_px"] - math.log(ceiling / level - 1.0) / fit["recall_steepness"]


def fitted_recall(fit: dict, size_px: float) -> float:
    """Recall the fitted curve predicts at ``size_px``."""
    import math

    exponent = -fit["recall_steepness"] * (size_px - fit["size_at_half_recall_px"])
    return fit["max_recall"] / (1.0 + math.exp(min(exponent, 700.0)))


def apparent_size_px(size_m: float, distance_m: float) -> float:
    return FOCAL_PX * size_m / distance_m


def _percent(value) -> str:
    return "--" if value is None else f"{value * 100:.0f}%"


def _name(model_id: str) -> str:
    return DISPLAY_NAMES.get(model_id, model_id)


def format_markdown(results: dict) -> str:
    lines = ["## Open-vocabulary detectors against human labels (LVIS)", ""]
    if not results.get("available"):
        lines += [f"Not measured: {results.get('reason', 'unavailable')}.", ""]
        return "\n".join(lines)

    meta = results.get("meta", {})
    models = results["models"]
    measured = {name: m for name, m in models.items() if "error" not in m}
    failed = {name: m for name, m in models.items() if "error" in m}

    lines += [
        "Human-annotated LVIS validation photographs; each object shrunk through six",
        "sizes by embedding it in a larger scene, then framed as a 1280x720 camera",
        "would record it. Sizes are in that frame. Every model's threshold is set to",
        f"produce {HEADLINE_FP_PER_IMAGE} false alarms per image under the official",
        "federated LVIS rules, so recall is compared at equal false-alarm cost.",
        "",
    ]
    if meta:
        lines += [
            f"Run on a {meta.get('gpu', '?')} in {meta.get('dtype', '?')}, torch {meta.get('torch', '?')}, "
            f"transformers {meta.get('transformers', '?')}; {meta.get('dataset', '?')}, "
            f"{meta.get('images', '?')} images, {meta.get('passes_per_model', '?')} passes per model.",
            "",
        ]
    older = set(meta.get("transformers_4.57.1_for", []))

    def label(model_id):
        return _name(model_id) + (" †" if model_id in older else "")

    if not measured:
        lines += ["No model completed.", ""]
    else:
        glasses_points = {name: operating_point(m["categories"]["glasses"]) for name, m in measured.items()}
        any_point = next(p for p in glasses_points.values() if p)
        counts = [merged_recall(any_point, low, high)[1] for low, high in SIZE_COLUMNS]
        headers = [f"{low}-{high} px" if high < 1000 else f">={low} px" for low, high in SIZE_COLUMNS]
        headers[0] = "<16 px"
        lines += [
            "### Glasses, by apparent size",
            "",
            "| Model | All sizes | " + " | ".join(headers)
            + " | 50% recall at | Ceiling | ms/pass (T4) |",
            "|---|---|" + "---|" * len(SIZE_COLUMNS) + "---|---|---|",
            "| *instances* | *%d* | " % sum(counts) + " | ".join(f"*{n}*" for n in counts) + " | | | |",
        ]
        for model_id, model in measured.items():
            point = glasses_points[model_id]
            if point is None:
                continue
            cells = [_percent(merged_recall(point, low, high)[0]) for low, high in SIZE_COLUMNS]
            fit = point.get("fit")
            if fit is None:
                at_half, ceiling = "--", "--"
            elif fit["at_bound"]:
                at_half, ceiling = "not fitted", "--"
            else:
                size = size_at_recall(fit)
                at_half = "never" if size is None else f"{size:.0f} px"
                ceiling = _percent(fit["max_recall"])
            lines.append(
                f"| {label(model_id)} | {_percent(point['recall'])} | " + " | ".join(cells)
                + f" | {at_half} | {ceiling} | {model['seconds_per_pass'] * 1000:.0f} |"
            )

        from perception.tracking.tracker import frames_for_confident_absence

        sizes = [apparent_size_px(FOLDED_GLASSES_M, d) for d in ROOM_DISTANCES_M]
        lines += [
            "",
            "### Read against this room",
            "",
            "Folded glasses from a corner camera, recall from each model's fitted curve,",
            "and the consecutive missed frames the tracker needs before it believes they",
            "are gone at 4.5 m (99% confidence, `frames_for_confident_absence`).",
            "",
            "| Model | " + " | ".join(f"{d:g} m ({s:.0f} px)" for d, s in zip(ROOM_DISTANCES_M, sizes))
            + " | Frames to believe absence at 4.5 m |",
            "|---|" + "---|" * len(sizes) + "---|",
        ]
        for model_id in measured:
            fit = (glasses_points[model_id] or {}).get("fit")
            if fit is None or fit["at_bound"]:
                continue
            recalls = [fitted_recall(fit, s) for s in sizes]
            frames = frames_for_confident_absence(recalls[-1])
            lines.append(f"| {label(model_id)} | " + " | ".join(_percent(r) for r in recalls)
                         + f" | {frames:.0f} |")

        lines += [
            "",
            "### Every item, all sizes",
            "",
            "| Model | " + " | ".join(ITEMS) + " |",
            "|---|" + "---|" * len(ITEMS),
        ]
        first = next(iter(measured.values()))
        lines.append("| *instances* | " + " | ".join(
            f"*{first['categories'][item]['n_instances']}*" for item in ITEMS) + " |")
        for model_id, model in measured.items():
            cells = []
            for item in ITEMS:
                point = operating_point(model["categories"][item])
                cells.append(_percent(point["recall"] if point else None))
            lines.append(f"| {label(model_id)} | " + " | ".join(cells) + " |")

        confused = {name: m["confuser"] for name, m in measured.items() if m.get("confuser")}
        if confused:
            tumblers = next(iter(confused.values()))["drinking_glasses"]
            lines += [
                "",
                "### Does \"eyeglasses\" fire on a drinking glass?",
                "",
                f"Share of {tumblers} labelled drinking glasses given an unmatched",
                "\"eyeglasses\" box at the glasses operating point above. A small",
                "sample: indicative only.",
                "",
                "| Model | Drinking glasses called eyeglasses |",
                "|---|---|",
            ]
            for model_id, confuser in confused.items():
                lines.append(f"| {label(model_id)} | {_percent(confuser['called_eyeglasses'])} |")

    if results.get("fp16"):
        lines += format_fp16(results["fp16"])

    if failed:
        lines += ["", "### Did not complete", ""]
        for name, model in failed.items():
            lines.append(f"- {_name(name)}: {model['error'][:160]}")

    if older:
        lines += [
            "",
            f"† Measured with transformers 4.57.1. {meta.get('why_4.57.1', '')}.",
        ]
    if meta.get("timing_note"):
        lines += ["", f"Timings: {meta['timing_note']}."]
    lines += [
        "",
        "Caveats: COCO photographs are not ceiling-camera views of a living room;",
        "wallets have only 29 labelled instances; T4 timings indicate the direction",
        "of an RTX 4060/4070's, not its magnitude.",
        "",
    ]
    return "\n".join(lines)
