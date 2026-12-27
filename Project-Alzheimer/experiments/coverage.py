"""How much of the room gets the multi-camera path?

Spec §5: overlapping coverage is what removes the support-plane error, and the
design "should make the multi-camera path the default rather than a fallback".
Whether that is achievable is a property of where the cameras are, so it is
worth measuring rather than assuming.

Reported at several heights because coverage at floor level and coverage at
counter height are different problems, and the objects this system looks for
live on the counters.
"""

from __future__ import annotations

import numpy as np

from perception.simulation import default_room

HEIGHTS_M = (0.0, 0.42, 0.75, 0.92)


def run(step_m: float = 0.2) -> dict:
    by_count: dict[str, dict] = {}

    for n_cameras in (1, 2, 3, 4):
        room = default_room(n_cameras=n_cameras)
        heights = {}
        for height in HEIGHTS_M:
            coverage = room.coverage_map(height_m=height, step_m=step_m)
            heights[f"{height:.2f}m"] = {
                "fraction_multi_view": coverage["fraction_multi_view"],
                "fraction_single_view_only": coverage["fraction_single_view_only"],
                "fraction_unseen": coverage["fraction_seen_by_none"],
                "mean_cameras": coverage["mean_cameras"],
            }
        by_count[f"{n_cameras}_cameras"] = heights

    return {"by_camera_count": by_count, "step_m": step_m, "heights_m": list(HEIGHTS_M)}


def format_markdown(results: dict) -> str:
    lines = [
        "## Camera coverage",
        "",
        "Fraction of the floor plan seen by two or more cameras -- that is, the",
        "fraction where the system can triangulate and needs no height assumption.",
        "Measured at 0.75 m, the height most objects in this room actually sit at.",
        "",
        "| Cameras | Multi-view | Single-view only | Unseen |",
        "|---|---|---|---|",
    ]
    for name, heights in results["by_camera_count"].items():
        data = heights["0.75m"]
        count = name.split("_")[0]
        lines.append(
            f"| {count} | {data['fraction_multi_view'] * 100:.0f}% | "
            f"{data['fraction_single_view_only'] * 100:.0f}% | "
            f"{data['fraction_unseen'] * 100:.0f}% |"
        )
    lines += [
        "",
        "Anywhere in the single-view column is somewhere the system inherits the",
        "support-plane error measured in the accuracy section. That is what the",
        "extra cameras are buying.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(format_markdown(run()))
