"""What the Iris Xe integrated GPU actually buys -- measured, not assumed.

Every inference figure so far in this project was taken on the CPU through
PyTorch, which is the slowest sensible way to run these models on this machine.
This experiment exports the detector to ONNX and times the same forward pass
through each runtime this machine can offer, including Intel's OpenVINO on the
Iris Xe iGPU.

Two things are measured for every runtime, and the first gates the second:

1. **Does it still find the same objects?** An exported or lower-precision model
   can drift. The check is on decoded *detections*, not raw tensors -- a logit
   that moves by 1e-3 is irrelevant unless it moves a detection across the
   threshold. It is summed over many real tiles, because a single tile holds
   too few objects to support a claim that nothing changed.
2. **How long does one pass take?** Forward pass only. Preprocessing is the
   same NumPy work on every runtime, so including it would dilute the
   difference being measured.

Two failures found while building this are worth keeping in mind when reading
the numbers, because both produced plausible output rather than errors: an
export that passed the ONNX checker while the *reference* model had been left
in training mode by the exporter, and a YOLOS embedding lookup that returned
image-patch states instead of the object's own. See
:mod:`perception.detection.export` and ``_query_states`` in
:mod:`perception.detection.huggingface`.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXPORT_DIR = ROOT / ".cache" / "onnx"
HIGHRES = ROOT / ".cache" / "highres"

INPUT_PX = 640
N_AGREEMENT_TILES = 16
"""Agreement is summed over this many tiles. A single tile held four objects,
which is far too few to support a claim that FP16 changes nothing."""
REPEATS = 7
WARMUP = 3
"""iGPU kernels compile lazily on the first passes; timing those would
measure compilation, not inference."""

LARGE_OR_ILL_DEFINED = frozenset({
    "dining table", "chair", "couch", "bed", "bench", "keyboard", "laptop", "tv",
    "potted plant", "refrigerator", "oven", "sink", "toilet",
})
"""COCO classes with large or ambiguous extents, where a box that moves a little
says nothing about precision on the small, crisp objects this system tracks."""

MODELS = (
    ("hustvl/yolos-tiny", "YOLOS-tiny"),
    ("facebook/detr-resnet-50", "DETR-R50"),
)


def _tiles(limit: int = N_AGREEMENT_TILES) -> list[np.ndarray]:
    """Real 640x640 tiles, cut exactly as the tiled pipeline would cut them.

    Each photograph is scaled to a 1280 px camera frame and divided into the
    same grid TiledDetector uses, so these are the inputs the model really sees.
    """
    import cv2

    from perception.detection.tiling import tile_grid

    tiles: list[np.ndarray] = []
    for photo in sorted(HIGHRES.glob("*.jpg")):
        image = cv2.imread(str(photo))
        if image is None:
            continue
        width = 1280
        height = int(round(image.shape[0] * width / image.shape[1]))
        frame = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        for x0, y0, x1, y1 in tile_grid(width, height, INPUT_PX, 192):
            tile = frame[y0:y1, x0:x1]
            if tile.shape[:2] == (INPUT_PX, INPUT_PX):
                tiles.append(np.ascontiguousarray(tile))
            if len(tiles) >= limit:
                return tiles

    if not tiles:
        import matplotlib
        from PIL import Image

        path = (
            Path(matplotlib.__file__).parent / "mpl-data" / "sample_data" / "grace_hopper.jpg"
        )
        image = np.array(Image.open(path).convert("RGB").resize((INPUT_PX, INPUT_PX)))
        tiles.append(np.ascontiguousarray(image[:, :, ::-1]))
    return tiles


def _median_seconds(run_once) -> float:
    for _ in range(WARMUP):
        run_once()
    timings = []
    for _ in range(REPEATS):
        started = time.perf_counter()
        run_once()
        timings.append(time.perf_counter() - started)
    return float(np.median(timings))


def _runtimes(model, onnx_path):
    """Yield ``(name, device, infer)`` for every runtime available here.

    Each ``infer(pixel_values)`` returns ``{"logits", "pred_boxes"}`` as NumPy.
    Unavailable runtimes are yielded as exceptions, not skipped silently.
    """
    import torch

    def pytorch(pixel_values):
        out = model(pixel_values=torch.from_numpy(pixel_values))
        return {"logits": out.logits.numpy(), "pred_boxes": out.pred_boxes.numpy()}

    yield "PyTorch", "CPU", pytorch

    try:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(onnx_path), options, providers=["CPUExecutionProvider"]
        )

        def onnxruntime_cpu(pixel_values):
            logits, boxes = session.run(
                ["logits", "pred_boxes"], {"pixel_values": pixel_values}
            )
            return {"logits": logits, "pred_boxes": boxes}

        yield "ONNX Runtime", "CPU", onnxruntime_cpu
    except Exception as error:
        yield "ONNX Runtime", "CPU", error

    try:
        import openvino as ov
    except Exception as error:
        yield "OpenVINO", "CPU", error
        yield "OpenVINO", "GPU", error
        return

    core = ov.Core()
    graph = core.read_model(str(onnx_path))
    targets = [("CPU", {}, "CPU")]
    if "GPU" in core.available_devices:
        # The iGPU defaults to FP16. Measure that and FP32 separately: FP16 is
        # usually where the speed is, and also where any accuracy loss would be.
        targets += [
            ("GPU", {"INFERENCE_PRECISION_HINT": "f16"}, "GPU (Iris Xe), FP16"),
            ("GPU", {"INFERENCE_PRECISION_HINT": "f32"}, "GPU (Iris Xe), FP32"),
        ]
    else:
        yield "OpenVINO", "GPU", RuntimeError(
            f"no GPU device visible to OpenVINO; devices: {core.available_devices}"
        )

    cache_dir = EXPORT_DIR / "openvino_cache"
    for device, config, label in targets:
        try:
            # Cold: compiled from scratch, as on the first start after install.
            started = time.perf_counter()
            compiled = core.compile_model(graph, device, config)
            cold_seconds = time.perf_counter() - started

            # Warm: OpenVINO can persist compiled GPU kernels to disk, so later
            # starts skip compilation. Measured because the cold figure alone
            # would overstate the start-up cost of every restart.
            warm_seconds = None
            if device == "GPU":
                cache_dir.mkdir(parents=True, exist_ok=True)
                cached_config = {**config, "CACHE_DIR": str(cache_dir)}
                core.compile_model(graph, device, cached_config)  # populate the cache
                started = time.perf_counter()
                compiled = core.compile_model(graph, device, cached_config)
                warm_seconds = time.perf_counter() - started

            request = compiled.create_infer_request()
            logits_port = compiled.output("logits")
            boxes_port = compiled.output("pred_boxes")

            def openvino_run(pixel_values, request=request, lp=logits_port, bp=boxes_port):
                result = request.infer({"pixel_values": pixel_values})
                return {"logits": result[lp].copy(), "pred_boxes": result[bp].copy()}

            openvino_run.compile_seconds = cold_seconds
            openvino_run.cached_compile_seconds = warm_seconds
            yield "OpenVINO", label, openvino_run
        except Exception as error:
            yield "OpenVINO", label, error


def _measure_model(model_name, short, tiles):
    from perception.detection.export import (
        compare_outputs,
        export_to_onnx,
        load_detr_style,
        pixel_values_for,
    )

    try:
        model, processor = load_detr_style(model_name)
    except Exception as error:
        return {"model": short, "error": f"load failed: {error}"}

    onnx_path = EXPORT_DIR / f"{short.lower()}-{INPUT_PX}.onnx"
    started = time.perf_counter()
    try:
        if not onnx_path.exists():
            export_to_onnx(model, onnx_path, input_px=INPUT_PX)
    except Exception as error:
        return {"model": short, "error": f"export failed: {type(error).__name__}: {error}"}
    export_seconds = time.perf_counter() - started
    if model.training:
        return {"model": short, "error": "export left the reference model in training mode"}

    inputs = [pixel_values_for(processor, tile, INPUT_PX) for tile in tiles]
    references = None
    rows = []
    for runtime, device, infer in _runtimes(model, onnx_path):
        if isinstance(infer, Exception):
            rows.append({"runtime": runtime, "device": device,
                         "error": f"{type(infer).__name__}: {str(infer)[:160]}"})
            continue
        try:
            outputs = [infer(x) for x in inputs]
            seconds = _median_seconds(lambda: infer(inputs[0]))
        except Exception as error:
            rows.append({"runtime": runtime, "device": device,
                         "error": f"{type(error).__name__}: {str(error)[:160]}"})
            continue

        if references is None:
            references = outputs
        wanted = found = exact = 0
        logit_diff = box_diff = 0.0
        weakest = None
        moved_names = []
        for reference, candidate in zip(references, outputs):
            agreement = compare_outputs(reference, candidate, width=INPUT_PX, height=INPUT_PX)
            wanted += agreement.detections_reference
            found += agreement.detections_found
            exact += agreement.detections_exact
            logit_diff = max(logit_diff, agreement.max_abs_logit_diff)
            box_diff = max(box_diff, agreement.max_abs_box_diff)
            if agreement.min_found_iou is not None:
                weakest = agreement.min_found_iou if weakest is None else min(weakest, agreement.min_found_iou)
            moved_names += [model.config.id2label[int(c)] for c in agreement.moved_classes]

        rows.append(
            {
                "runtime": runtime,
                "device": device,
                "seconds": seconds,
                "compile_seconds": getattr(infer, "compile_seconds", None),
                "cached_compile_seconds": getattr(infer, "cached_compile_seconds", None),
                "max_abs_logit_diff": logit_diff,
                "max_abs_box_diff": box_diff,
                "detections_reference": wanted,
                "detections_found": found,
                "detections_exact": exact,
                "min_found_iou": weakest,
                "detection_agreement": (found / wanted) if wanted else 1.0,
                "box_agreement": (exact / wanted) if wanted else 1.0,
                "moved_classes": sorted(moved_names),
            }
        )

    return {
        "model": short,
        "model_name": model_name,
        "onnx_mb": onnx_path.stat().st_size / 1e6,
        "export_seconds": export_seconds,
        "rows": rows,
    }


CACHE_FILE = ROOT / "results" / "accelerator.json"
"""A completed run, reused by ``run_all``.

Takes about twenty minutes -- two cold GPU compilations per model, sixteen
tiles through five runtimes -- and needs OpenVINO with a GPU device, which most
machines that run this suite will not have. Set PERCEPTION_FORCE_ACCELERATOR=1
or delete this file to measure again. Timings are only meaningful on an
otherwise idle machine.
"""


def run() -> dict:
    import json

    if CACHE_FILE.exists() and not os.environ.get("PERCEPTION_FORCE_ACCELERATOR"):
        cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    os.environ["HF_HUB_OFFLINE"] = "1"
    tiles = _tiles()
    result = {
        "input_px": INPUT_PX,
        "repeats": REPEATS,
        "warmup": WARMUP,
        "n_tiles": len(tiles),
        "models": [_measure_model(name, short, tiles) for name, short in MODELS],
    }
    CACHE_FILE.parent.mkdir(exist_ok=True)
    CACHE_FILE.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    return result


def format_markdown(results: dict) -> str:
    lines = [
        "## What the integrated GPU buys",
        "",
        "The same forward pass on every runtime this machine offers. Timing is the",
        f"median of {results['repeats']} passes after {results['warmup']} warm-up passes, "
        f"forward pass only, on {results['input_px']}x{results['input_px']} tiles.",
        "",
        f"Agreement is summed over {results.get('n_tiles', 1)} real tiles cut from desk "
        "photographs exactly as",
        "the tiled pipeline cuts them, and split in two because only one half matters:",
        "",
        "- **Found** -- the PyTorch model's objects the runtime still detects, same class,",
        "  IoU at least 0.5. The gate. An object that vanishes is a real change.",
        "- **Exact box** -- the stricter IoU 0.9. Reported, not gated on: see below for why.",
        "",
    ]
    for model in results["models"]:
        lines += [f"### {model['model']}", ""]
        if "error" in model:
            lines += [f"Not measured: {model['error']}", ""]
            continue

        baseline = next((r["seconds"] for r in model["rows"] if "seconds" in r), None)
        lines += [
            "| Runtime | Device | Per pass | Speed-up | Tiled frame | Found | Exact box |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in model["rows"]:
            if "error" in row:
                lines.append(
                    f"| {row['runtime']} | {row['device']} | -- | -- | -- | -- | "
                    f"unavailable: {row['error'][:60]} |"
                )
                continue
            speedup = baseline / row["seconds"] if baseline else 1.0
            lines.append(
                f"| {row['runtime']} | {row['device']} | "
                f"{row['seconds'] * 1000:.0f} ms | {speedup:.1f}x | "
                f"{row['seconds'] * 7:.1f} s | "
                f"{row['detections_found']}/{row['detections_reference']} | "
                f"{row['box_agreement'] * 100:.0f}% |"
            )

        usable = [
            r for r in model["rows"]
            if "seconds" in r and r["detection_agreement"] >= 0.99
        ]
        if usable and baseline:
            best = min(usable, key=lambda r: r["seconds"])
            lines += [
                "",
                f"Fastest runtime that finds every object: **{best['runtime']} on "
                f"{best['device']}**, at {baseline / best['seconds']:.1f}x PyTorch. A tiled frame "
                f"drops from {baseline * 7:.1f} s to {best['seconds'] * 7:.1f} s, and a four-camera "
                f"sweep from {baseline * 28:.0f} s to {best['seconds'] * 28:.0f} s.",
            ]

        drifted = [
            r for r in model["rows"]
            if "seconds" in r and r["detection_agreement"] < 0.99
        ]
        for row in drifted:
            lines += [
                "",
                f"**{row['runtime']} on {row['device']} loses objects**: it finds "
                f"{row['detections_found']} of {row['detections_reference']}. Whatever its speed, "
                "it is not a substitute.",
            ]
        jittered = [
            r for r in model["rows"]
            if "seconds" in r and r["detection_agreement"] >= 0.99 and r["box_agreement"] < 0.99
        ]
        for row in jittered:
            from collections import Counter

            counts = Counter(row.get("moved_classes", []))
            named = ", ".join(f"{name} x{n}" if n > 1 else name for name, n in counts.most_common())
            lines += [
                "",
                f"{row['runtime']} on {row['device']} finds every object, but "
                f"{row['detections_reference'] - row['detections_exact']} boxes moved "
                f"(weakest overlap IoU {row['min_found_iou']:.2f}). The objects whose boxes moved: "
                f"{named}.",
            ]
            if set(counts) <= LARGE_OR_ILL_DEFINED:
                lines += [
                    "",
                    "That is why the shipped detector still defaults to FP32. Every moved box",
                    "belongs to a large object with no crisp edge, which is encouraging -- and these",
                    "tiles contain very few small, well-defined items like glasses or keys, which is",
                    "where a few pixels of drift would matter most. FP16 is one argument away once it",
                    "has been measured on the objects this system actually tracks.",
                ]
            else:
                small = sorted(set(counts) - LARGE_OR_ILL_DEFINED)
                lines += [
                    "",
                    f"**Some moved boxes are on small, well-defined objects ({', '.join(small)}).** "
                    "That is the case that matters for this system. Keep FP32.",
                ]

        gpu = [r for r in model["rows"] if "GPU" in r.get("device", "") and "seconds" in r]
        if gpu:
            cold = max((r.get("compile_seconds") or 0) for r in gpu)
            warm = max((r.get("cached_compile_seconds") or 0) for r in gpu)
            lines += [
                "",
                f"Start-up: the GPU spends **{cold:.1f} s** compiling the model from scratch. "
                f"With OpenVINO's on-disk kernel cache that falls to **{warm:.1f} s** on later "
                "starts. The cold cost is paid once per install rather than once per run, which "
                "matters for a device that may be power-cycled in a home.",
            ]
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(format_markdown(run()))
