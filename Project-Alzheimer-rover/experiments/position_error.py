"""Play with the error: how wrong can the reported position be before "around here" stops working?

Run:  python -m experiments.position_error

SIMULATED. The true item spot T is placed at random on every surface of the
example room (and on open floor). The rover is given a reported spot
R = T + Gaussian error (sigma per axis) and a search radius r, plans its
stand-off goal from R, and faces R. A run counts as **pointed right** when the
true spot T is within 1.0 m of where the rover stops and within 30 degrees of
the way it faces: a person told "around here" should then see the item.
Refusals (no reachable spot near R, or r too wide) are counted separately; a
refusal is not a wrong answer.

Nothing here models real camera error, real lidar, wheel slip or furniture
the room file does not list.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from rover import Mission, load_room

SIGMAS_M = (0.0, 0.03, 0.05, 0.10, 0.20)
RADII_M = (0.15, 0.20, 0.30, 0.50)
ITEMS_PER_SURFACE = 25
DOCK = (3.2, 2.4)
SEE_DISTANCE_M = 1.0
SEE_ANGLE_DEG = 30.0
OUT = Path(__file__).resolve().parents[1] / "results"


def true_spots(room, rng):
    spots = []
    for piece in room.furniture:
        for _ in range(ITEMS_PER_SURFACE):
            x = rng.uniform(piece.x_bounds[0] + 0.05, piece.x_bounds[1] - 0.05)
            y = rng.uniform(piece.y_bounds[0] + 0.05, piece.y_bounds[1] - 0.05)
            spots.append((piece.name, (x, y)))
    n = 0
    while n < ITEMS_PER_SURFACE:  # open floor, away from walls and not under furniture
        x, y = rng.uniform(0.1, room.width_m - 0.1), rng.uniform(0.1, room.depth_m - 0.1)
        if room.furniture_at(x, y) is None:
            spots.append(("floor", (x, y)))
            n += 1
    return spots


def run(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    room = load_room()
    mission = Mission(room)
    spots = true_spots(room, rng)
    surfaces = sorted({name for name, _ in spots})
    table = {}
    for sigma in SIGMAS_M:
        errors = rng.normal(0.0, sigma, size=(len(spots), 2)) if sigma else np.zeros((len(spots), 2))
        for radius in RADII_M:
            counts = {s: {"pointed_right": 0, "refused": 0, "missed": 0} for s in surfaces + ["all"]}
            for (surface, true_xy), error in zip(spots, errors):
                reported = (true_xy[0] + error[0], true_xy[1] + error[1])
                area = {"item_id": "item", "centre_xy": reported, "radius_m": radius,
                        "surface_name": surface, "age_seconds": 1.0}
                planned = mission.plan(area, DOCK, with_path=False)
                if not isinstance(planned, tuple):
                    outcome = "refused"
                else:
                    goal = planned[0]
                    gx, gy = goal.xy
                    distance = math.dist((gx, gy), true_xy)
                    bearing = math.atan2(true_xy[1] - gy, true_xy[0] - gx)
                    off = abs(math.degrees(math.remainder(bearing - goal.yaw_rad, 2 * math.pi)))
                    outcome = "pointed_right" if distance <= SEE_DISTANCE_M and off <= SEE_ANGLE_DEG else "missed"
                counts[surface][outcome] += 1
                counts["all"][outcome] += 1
            table[f"{sigma}|{radius}"] = counts
    return {"simulated": True, "seed": seed, "sigmas_m": SIGMAS_M, "radii_m": RADII_M,
            "items_per_surface": ITEMS_PER_SURFACE, "surfaces": surfaces, "dock": DOCK,
            "see_distance_m": SEE_DISTANCE_M, "see_angle_deg": SEE_ANGLE_DEG, "counts": table}


def _pct(c, key):
    total = sum(c.values())
    return f"{100.0 * c[key] / total:.0f}%"


def markdown(result: dict) -> str:
    radii = result["radii_m"]
    n_all = result["items_per_surface"] * len(result["surfaces"])
    lines = [
        "# Position error against the rover's \"around here\" (SIMULATED)", "",
        f"{n_all} item spots ({result['items_per_surface']} on each of: {', '.join(result['surfaces'])}), "
        f"seed {result['seed']}, rover starting at {tuple(result['dock'])}.",
        f"**Pointed right** = the true item is within {result['see_distance_m']} m of where the rover stops "
        f"and within {result['see_angle_deg']:.0f} degrees of the way it faces. "
        "Simulated room and error; not a real-home measurement.", "",
        "## All surfaces: pointed right / missed / refused", "",
        "| error sigma | " + " | ".join(f"r = {r:.2f} m" for r in radii) + " |",
        "|---|" + "---|" * len(radii),
    ]
    for sigma in result["sigmas_m"]:
        cells = []
        for r in radii:
            c = result["counts"][f"{sigma}|{r}"]["all"]
            cells.append(f"{_pct(c, 'pointed_right')} / {_pct(c, 'missed')} / {_pct(c, 'refused')}")
        lines.append(f"| {sigma * 100:.0f} cm | " + " | ".join(cells) + " |")
    lines += ["", "## Pointed right, by surface, r = 0.20 m", "",
              "| error sigma | " + " | ".join(result["surfaces"]) + " |",
              "|---|" + "---|" * len(result["surfaces"])]
    for sigma in result["sigmas_m"]:
        counts = result["counts"][f"{sigma}|0.2"]
        lines.append(f"| {sigma * 100:.0f} cm | " + " | ".join(_pct(counts[s], "pointed_right") for s in result["surfaces"]) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    result = run()
    OUT.mkdir(exist_ok=True)
    (OUT / "position_error.json").write_text(json.dumps(result, indent=2))
    text = markdown(result)
    (OUT / "POSITION_ERROR.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
