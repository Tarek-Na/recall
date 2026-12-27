"""How often is the item inside the search area? Radius against position error.

Run:  python -m experiments.area_coverage   (from this folder, perception on the path)

The item's true spot differs from the reported one for two reasons:

1. **Estimation error.** Gaussian per axis, sigma swept. Measured in the
   perception repo's simulation: multi-view p95 2.1 cm at 2 px noise, so
   sigma ~1 cm is the simulated figure; the larger sigmas stand in for a real
   camera, which is not measured yet.
2. **A nudge the store did not record.** The store writes a new row only when
   an item moves 15 cm, so an item pushed up to 15 cm keeps its old position.
   Swept as none, or uniform in a 15 cm disc (worst case: every item nudged).

Coverage is the share of trials where the true spot is within the radius.
Everything here is synthetic; none of it is a real-home figure.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RADII_M = (0.10, 0.15, 0.20, 0.30, 0.50)
SIGMAS_M = (0.01, 0.03, 0.05, 0.10, 0.20)
NUDGES = {"none": 0.0, "up to 15 cm": 0.15}
TRIALS = 200_000
OUT = Path(__file__).resolve().parents[1] / "results"


def offsets(sigma: float, nudge_m: float, rng: np.random.Generator) -> np.ndarray:
    error = rng.normal(0.0, sigma, size=(TRIALS, 2))
    if nudge_m > 0:
        angle = rng.uniform(0, 2 * np.pi, TRIALS)
        r = nudge_m * np.sqrt(rng.uniform(0, 1, TRIALS))  # uniform over the disc
        error += np.c_[r * np.cos(angle), r * np.sin(angle)]
    return np.linalg.norm(error, axis=1)


def run(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    table = {}
    for nudge_name, nudge in NUDGES.items():
        for sigma in SIGMAS_M:
            distance = offsets(sigma, nudge, rng)
            table[f"{nudge_name}|{sigma}"] = {
                str(radius): float(np.mean(distance <= radius)) for radius in RADII_M
            }
    return {"radii_m": RADII_M, "sigmas_m": SIGMAS_M, "nudges": NUDGES, "trials": TRIALS,
            "seed": seed, "coverage": table}


def markdown(result: dict) -> str:
    lines = ["# Search-area coverage (synthetic)", "",
             "Share of trials where the item's true spot lies inside the search area.",
             f"{result['trials']} trials per cell, seed {result['seed']}. Not a real-home measurement.", ""]
    for nudge_name in result["nudges"]:
        lines += [f"## Unrecorded nudge: {nudge_name}", "",
                  "| position error sigma | " + " | ".join(f"r = {r:.2f} m" for r in result["radii_m"]) + " |",
                  "|---|" + "---|" * len(result["radii_m"])]
        for sigma in result["sigmas_m"]:
            row = result["coverage"][f"{nudge_name}|{sigma}"]
            lines.append(f"| {sigma * 100:.0f} cm | " + " | ".join(f"{row[str(r)] * 100:.1f}%" for r in result["radii_m"]) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    result = run()
    OUT.mkdir(exist_ok=True)
    (OUT / "area_coverage.json").write_text(json.dumps(result, indent=2))
    text = markdown(result)
    (OUT / "AREA_COVERAGE.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
