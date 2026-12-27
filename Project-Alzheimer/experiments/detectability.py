"""How many pixels across is a pair of glasses, and where does that fail?

Spec §9: "Detection recall as a function of apparent object size. Small-object
performance is the known weak point of current detectors, and folded glasses
seen from a 3 m ceiling occupy only 15-20 pixels. **Measure this early -- it
may dictate camera placement.**"

This is the experiment to run *before* choosing a detector, because no model
rescues a camera placement that renders the target nine pixels wide. It needs
no model: apparent size is ``f * size / distance``, pure geometry, available
today.

The recall columns come from :meth:`DetectorProfile.measured_per_item`: OWLv2
B/16's recall for each item, measured against human labels on a GPU
(``experiments/colab/open_vocab_lvis.py``). Items without a measured curve --
books, mugs, hearing aids -- borrow the glasses curve, which flatters them.
Swapping in another detector's numbers changes these tables and nothing else.
"""

from __future__ import annotations

import numpy as np

from perception.detection.mock import (
    OWLV2_B16_RECALL,
    TYPICAL_OBJECT_SIZES_M,
    DetectorProfile,
    apparent_size_px,
)
from perception.simulation import default_room


def apparent_size_over_room(room, object_size_m: float, step_m: float = 0.25) -> dict:
    """Apparent size of an object across the floor, per camera and combined.

    "Combined" is the size in the camera that sees it *best*, because one good
    view is enough to detect the object even if the others are hopeless.
    """
    xs = np.arange(step_m / 2, room.width_m, step_m)
    ys = np.arange(step_m / 2, room.depth_m, step_m)

    per_camera: dict[str, np.ndarray] = {}
    for name, camera in room.cameras.items():
        grid = np.full((ys.size, xs.size), np.nan)
        for row, y in enumerate(ys):
            for column, x in enumerate(xs):
                point = np.array([x, y, 0.75])  # table height: the common case
                if camera.sees(point):
                    grid[row, column] = apparent_size_px(camera, point, object_size_m)
        per_camera[name] = grid

    stacked = np.stack(list(per_camera.values()))
    with np.errstate(invalid="ignore"):
        best = np.nanmax(stacked, axis=0)

    visible = best[np.isfinite(best)]
    return {
        "per_camera": per_camera,
        "best_view": best,
        "median_px": float(np.median(visible)) if visible.size else float("nan"),
        "min_px": float(np.min(visible)) if visible.size else float("nan"),
        "max_px": float(np.max(visible)) if visible.size else float("nan"),
        "fraction_below_15px": float(np.mean(visible < 15.0)) if visible.size else float("nan"),
        "fraction_below_20px": float(np.mean(visible < 20.0)) if visible.size else float("nan"),
    }


def run(step_m: float = 0.25) -> dict:
    """Apparent size and expected recall for every target object."""
    room = default_room()
    profile = DetectorProfile.measured_per_item()

    # Distance from each camera to the furthest point it must cover.
    distances = []
    for camera in room.cameras.values():
        for corner in ((0.0, 0.0), (room.width_m, 0.0), (0.0, room.depth_m),
                       (room.width_m, room.depth_m)):
            distances.append(
                float(np.linalg.norm(camera.position_world - np.array([*corner, 0.75])))
            )

    objects: dict[str, dict] = {}
    for label, size_m in sorted(TYPICAL_OBJECT_SIZES_M.items(), key=lambda kv: -kv[1]):
        coverage = apparent_size_over_room(room, size_m, step_m=step_m)
        best = coverage["best_view"]
        visible = best[np.isfinite(best)]
        recall = np.array([profile.recall_at(size, label) for size in visible])
        objects[label] = {
            "size_m": size_m,
            "median_apparent_px": coverage["median_px"],
            "min_apparent_px": coverage["min_px"],
            "max_apparent_px": coverage["max_px"],
            "fraction_of_room_below_15px": coverage["fraction_below_15px"],
            "fraction_of_room_below_20px": coverage["fraction_below_20px"],
            "mean_expected_recall": float(np.mean(recall)) if recall.size else float("nan"),
            "min_expected_recall": float(np.min(recall)) if recall.size else float("nan"),
        }

    # What a lower or closer camera would buy, since spec §9 warns that this
    # measurement "may dictate camera placement".
    placement: dict[str, dict] = {}
    for height in (1.6, 2.0, 2.3, 2.6):
        variant = default_room(camera_height_m=height)
        coverage = apparent_size_over_room(variant, TYPICAL_OBJECT_SIZES_M["glasses"],
                                           step_m=0.5)
        best = coverage["best_view"]
        visible = best[np.isfinite(best)]
        placement[f"camera_height_{height:.1f}m"] = {
            "median_apparent_px_glasses": coverage["median_px"],
            "fraction_below_15px": coverage["fraction_below_15px"],
            "mean_expected_recall": float(
                np.mean([profile.recall_at(size, "glasses") for size in visible])
            ) if visible.size else float("nan"),
            "multi_view_fraction": variant.coverage_map(0.75, 0.5)["fraction_multi_view"],
        }

    # The factor that undoes everything above: a detector run at 640x640 on a
    # 1280x720 frame has already halved every object before it starts. This is
    # where the spec's "15-20 px" figure actually bites -- not in the frame,
    # but at the model's input.
    native_width = next(iter(room.cameras.values())).intrinsics.width
    glasses_median = objects["glasses"]["median_apparent_px"]
    keys_median = objects["keys"]["median_apparent_px"]
    input_resolution: dict[str, dict] = {}
    for input_width in (416, 640, 960, 1280):
        scale = input_width / native_width
        input_resolution[f"{input_width}px"] = {
            "scale": scale,
            "glasses_median_px": glasses_median * scale,
            "keys_median_px": keys_median * scale,
            "glasses_expected_recall": profile.recall_at(glasses_median * scale, "glasses"),
            "keys_expected_recall": profile.recall_at(keys_median * scale, "keys"),
        }

    return {
        "camera": {
            "width_px": next(iter(room.cameras.values())).intrinsics.width,
            "horizontal_fov_deg": next(iter(room.cameras.values())).intrinsics.horizontal_fov_deg,
            "focal_length_px": next(iter(room.cameras.values())).intrinsics.fx,
            "mounting_height_m": float(next(iter(room.cameras.values())).position_world[2]),
        },
        "sightline_distance_m": {
            "min": float(np.min(distances)),
            "max": float(np.max(distances)),
            "median": float(np.median(distances)),
        },
        "objects": objects,
        "placement_sweep": placement,
        "detector_input_resolution": input_resolution,
        "profile_note": (
            "Recall figures are OWLv2 B/16's per-item curves, measured against "
            "LVIS human labels at one false alarm per twenty images; items with "
            "no measured curve use the glasses curve. Apparent sizes are exact "
            "geometry and do not depend on any model."
        ),
    }


def format_markdown(results: dict) -> str:
    lines = [
        "## Detectability: apparent object size",
        "",
        f"Camera: {results['camera']['width_px']} px wide, "
        f"{results['camera']['horizontal_fov_deg']:.0f}° horizontal FOV "
        f"(f = {results['camera']['focal_length_px']:.0f} px), mounted at "
        f"{results['camera']['mounting_height_m']:.2f} m.",
        "",
        f"Sightlines run {results['sightline_distance_m']['min']:.1f}–"
        f"{results['sightline_distance_m']['max']:.1f} m "
        f"(median {results['sightline_distance_m']['median']:.1f} m).",
        "",
        "Apparent size at 0.75 m height, in the camera with the best view of each point:",
        "",
        "| Object | Size | Median px | Min px | % of room < 15 px | Mean expected recall |",
        "|---|---|---|---|---|---|",
    ]
    for label, data in results["objects"].items():
        marker = "" if label in OWLV2_B16_RECALL else " *"
        lines.append(
            f"| {label}{marker} | {data['size_m']:.2f} m | "
            f"{data['median_apparent_px']:.0f} | {data['min_apparent_px']:.0f} | "
            f"{data['fraction_of_room_below_15px'] * 100:.0f}% | "
            f"{data['mean_expected_recall']:.2f} |"
        )
    lines += [
        "",
        "\\* No measured curve for this item; the glasses curve stands in, and",
        "flatters it. A 7 px hearing aid is not found 7% of the time.",
        "",
        "### The factor that undoes all of the above: shrinking the frame",
        "",
        "The sizes above are sizes **in the 1280 px frame**, and so are the",
        "measured curves -- which therefore already include whatever the model",
        "does to the frame internally (OWLv2 resizes it to 960 px). What they do",
        "not include is a frame shrunk *before* it reaches the model: a",
        "lower-resolution camera stream, or a resize to save compute. That",
        "discards detail no model can recover. Median sizes in a frame",
        "downscaled that way:",
        "",
        "| Frame given to the detector | Scale | Glasses | Keys | Glasses recall | Keys recall |",
        "|---|---|---|---|---|---|",
    ]
    for name, data in results["detector_input_resolution"].items():
        lines.append(
            f"| {name} | {data['scale']:.2f}× | "
            f"{data['glasses_median_px']:.0f} px | {data['keys_median_px']:.0f} px | "
            f"{data['glasses_expected_recall']:.2f} | {data['keys_expected_recall']:.2f} |"
        )
    lines += [
        "",
        "Hand the detector the full frame. Halving it to 640 px costs glasses",
        "nearly 40% of their recall, because it lands them on the steepest part",
        "of the curve. Keys have nothing to lose: they are unfindable at every",
        "resolution here. Tiled inference over a higher-resolution camera is what",
        "adds detail beyond the frame.",
        "",
        "### What camera height buys",
        "",
        "| Mounting height | Median glasses px | % room < 15 px | Mean recall | Multi-view coverage |",
        "|---|---|---|---|---|",
    ]
    for name, data in results["placement_sweep"].items():
        height = name.replace("camera_height_", "").replace("m", " m")
        lines.append(
            f"| {height} | {data['median_apparent_px_glasses']:.0f} | "
            f"{data['fraction_below_15px'] * 100:.0f}% | "
            f"{data['mean_expected_recall']:.2f} | "
            f"{data['multi_view_fraction'] * 100:.0f}% |"
        )
    lines += [
        "",
        "Lowering the cameras enlarges every object, and in this model it costs",
        "nothing in coverage -- the cameras are aimed at the room centre with a",
        "wide field of view, so overlap survives. That is a genuine result, but",
        "note what the model does **not** include: occlusion by furniture and by",
        "people. Mounting high is what buys sightlines over a sofa back and past",
        "someone standing at the counter, and none of that appears in these",
        "numbers. Treat the height column as an upper bound on what lowering the",
        "cameras would gain.",
        "",
        "For glasses it gains almost nothing: at 32 px and above, the measured",
        "curve is already near its ceiling. The items that would benefit are the",
        "small, hard ones -- keys and wallets -- and their curves are so low that",
        "no mounting height in this range rescues them.",
        "",
        f"_{results['profile_note']}_",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(format_markdown(run()))
