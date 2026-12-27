"""Positional error under realistic pixel noise, and what surfaces cost.

Spec §9, "must be measured and reported, with no pass/fail threshold":

* "Positional error distribution under realistic pixel noise (median and 95th
  percentile)"
* "The error produced when an object's supporting surface is misidentified.
  Expect this to be large. **This number is the justification for overlapping
  camera coverage** and is one of the more defensible findings the project can
  produce."

Both are measured over points spread across every surface in the room rather
than at one convenient spot, because the error varies by a factor of several
depending on where in the room the object is and which camera sees it.
"""

from __future__ import annotations

import numpy as np

from perception.geometry.errors import GeometryError
from perception.geometry.surfaces import intersect_ray_with_plane
from perception.geometry.triangulation import triangulate_rays
from perception.simulation import default_room

PIXEL_NOISE_LEVELS_PX = (1.0, 2.0, 4.0)
"""Detector centroid error. 2 px is a reasonable expectation for a
well-localised box; 4 px is realistic for a 17 px object whose box edges are
themselves uncertain."""


def _percentiles(errors: list[float]) -> dict:
    if not errors:
        return {"n": 0, "median_m": float("nan"), "p95_m": float("nan"),
                "mean_m": float("nan"), "max_m": float("nan")}
    array = np.asarray(errors)
    return {
        "n": int(array.size),
        "median_m": float(np.median(array)),
        "p95_m": float(np.percentile(array, 95)),
        "mean_m": float(np.mean(array)),
        "max_m": float(np.max(array)),
    }


def positional_error(noise_px: float, trials: int = 40, per_surface: int = 20,
                     seed: int = 7) -> dict:
    """Horizontal error of both estimation paths over the whole room."""
    room = default_room()
    rng = np.random.default_rng(seed)

    single_errors: list[float] = []
    multi_errors: list[float] = []
    single_by_surface: dict[str, list[float]] = {}
    refusals = {"single": 0, "multi": 0}

    for surface_name, truth in room.sample_points_on_surfaces(
        per_surface=per_surface, rng=rng
    ):
        surface = room.surface_model[surface_name]
        clean = room.observe(truth)
        if not clean:
            continue

        for _ in range(trials):
            noisy = [
                (name, pixel + rng.normal(0.0, noise_px, size=2))
                for name, pixel in clean
            ]

            # Single view: the camera with the steepest ray, given the correct
            # surface. Deliberately generous -- this is the best the
            # single-view path can do, before any misidentification.
            best_name, best_pixel = max(
                noisy,
                key=lambda pair: abs(
                    room.cameras[pair[0]].pixel_to_ray(pair[1]).elevation_deg
                ),
            )
            try:
                ray = room.cameras[best_name].pixel_to_ray(best_pixel)
                point, _ = intersect_ray_with_plane(ray, surface.height_m)
                error = float(np.linalg.norm(point[:2] - truth[:2]))
                single_errors.append(error)
                single_by_surface.setdefault(surface_name, []).append(error)
            except GeometryError:
                refusals["single"] += 1

            if len(noisy) >= 2:
                try:
                    rays = [
                        room.cameras[name].pixel_to_ray(pixel) for name, pixel in noisy
                    ]
                    point = triangulate_rays(rays).point_world
                    multi_errors.append(float(np.linalg.norm(point[:2] - truth[:2])))
                except GeometryError:
                    refusals["multi"] += 1

    return {
        "pixel_noise_px": float(noise_px),
        "single_view": _percentiles(single_errors),
        "multi_view": _percentiles(multi_errors),
        "single_view_by_surface": {
            name: _percentiles(errors) for name, errors in sorted(single_by_surface.items())
        },
        "refusals": refusals,
    }


def surface_misidentification(per_surface: int = 40, seed: int = 11) -> dict:
    """Error when a single view assumes the wrong supporting surface.

    For every point on every raised surface, resolve it against each *other*
    surface's height and record how far the answer moves. This is the number
    that justifies overlapping camera coverage.
    """
    room = default_room()
    rng = np.random.default_rng(seed)

    by_confusion: dict[str, list[float]] = {}
    all_errors: list[float] = []

    for surface_name, truth in room.sample_points_on_surfaces(
        per_surface=per_surface, rng=rng
    ):
        for camera_name, pixel in room.observe(truth):
            camera = room.cameras[camera_name]
            ray = camera.pixel_to_ray(pixel)
            for other in room.surface_model:
                if other.name == surface_name:
                    continue
                try:
                    point, _ = intersect_ray_with_plane(ray, other.height_m)
                except GeometryError:
                    continue
                error = float(np.linalg.norm(point[:2] - truth[:2]))
                key = f"{surface_name} -> {other.name}"
                by_confusion.setdefault(key, []).append(error)
                all_errors.append(error)

    ranked = sorted(
        ((key, _percentiles(errors)) for key, errors in by_confusion.items()),
        key=lambda item: -item[1]["median_m"],
    )
    return {
        "overall": _percentiles(all_errors),
        "by_confusion": dict(ranked),
        "worst_confusion": ranked[0][0] if ranked else None,
    }


def run() -> dict:
    return {
        "positional_error": {
            f"noise_{noise:g}px": positional_error(noise)
            for noise in PIXEL_NOISE_LEVELS_PX
        },
        "surface_misidentification": surface_misidentification(),
    }


def format_markdown(results: dict) -> str:
    lines = [
        "## Positional accuracy under pixel noise",
        "",
        "Horizontal error over points spread across every surface in the room.",
        "The single-view column is given the **correct** surface, so it is the",
        "best that path can do before any misidentification is counted.",
        "",
        "| Pixel noise | Single view median | Single view p95 | Multi view median | Multi view p95 |",
        "|---|---|---|---|---|",
    ]
    for data in results["positional_error"].values():
        single, multi = data["single_view"], data["multi_view"]
        lines.append(
            f"| {data['pixel_noise_px']:.0f} px | "
            f"{single['median_m'] * 100:.1f} cm | {single['p95_m'] * 100:.1f} cm | "
            f"{multi['median_m'] * 100:.1f} cm | {multi['p95_m'] * 100:.1f} cm |"
        )

    misidentification = results["surface_misidentification"]
    overall = misidentification["overall"]
    lines += [
        "",
        "## Error when the supporting surface is misidentified",
        "",
        f"Median **{overall['median_m']:.2f} m**, 95th percentile "
        f"**{overall['p95_m']:.2f} m**, worst {overall['max_m']:.2f} m, "
        f"over {overall['n']} camera-point-surface combinations.",
        "",
        "This dwarfs the pixel-noise error above by an order of magnitude, and it",
        "is systematic rather than random, so averaging over frames does not",
        "reduce it. It is the justification for overlapping camera coverage:",
        "a second camera removes the height assumption entirely.",
        "",
        "Worst confusions, by median error:",
        "",
        "| Confusion | Median | p95 | Max |",
        "|---|---|---|---|",
    ]
    for key, data in list(misidentification["by_confusion"].items())[:8]:
        lines.append(
            f"| {key} | {data['median_m']:.2f} m | {data['p95_m']:.2f} m | "
            f"{data['max_m']:.2f} m |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(format_markdown(run()))
