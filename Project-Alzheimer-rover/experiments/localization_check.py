"""Calibrate and evaluate scan agreement with synthetic lidar in the example room."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rover.localization import LocalizationPolicy, ScanMap, localized
from rover.world import Grid, load_room
from sim import generate_world


ROOT = Path(__file__).resolve().parents[1]
SEED_A, SEED_B = 101, 202
POSES = 1000
ERRORS_M = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0, 2.0)
NEAR_CASES = {f"{error:.2f} m" for error in ERRORS_M if error <= 0.10}
ROTATED = "180° rotation"
ANGLE_MIN = -np.pi
ANGLE_STEP = 2 * np.pi / 360
ANGLES = ANGLE_MIN + np.arange(360) * ANGLE_STEP


def scene():
    config = json.loads(generate_world.DEFAULT_ROOM.read_text(encoding="utf-8"))
    room = config["room"]
    furniture = [s for s in config["surfaces"] if s["name"] != "floor"]
    height = generate_world.LIDAR_HEIGHT_M
    pgm = generate_world.build_map(room, furniture, lidar_height_m=height)
    with TemporaryDirectory(dir=ROOT.parent / ".handoff") as tmp:
        _, path = generate_world.write_map(Path(tmp), "room_scan_map", pgm)
        scan_map = ScanMap.load(path)

    w, d, t = room["width_m"], room["depth_m"], generate_world.WALL
    rectangles = [(-t, 0, 0, d), (w, w + t, 0, d),
                  (-t, w + t, -t, 0), (-t, w + t, d, d + t)]
    for surface in furniture:
        rectangles.extend(generate_world.footprints_at(surface, height))
    return scan_map, Grid(load_room(generate_world.DEFAULT_ROOM)), np.array(rectangles)


def ray_cast(x, y, yaw, rectangles):
    """Intersect each ray with the X and Y slabs of every rectangle."""
    dx = np.cos(yaw + ANGLES)[:, None]
    dy = np.sin(yaw + ANGLES)[:, None]
    x0, x1, y0, y1 = rectangles.T
    # A parallel ray outside a slab cannot enter it. Free poses start outside
    # every rectangle, so only positive entry distances can be first hits.
    with np.errstate(divide="ignore", invalid="ignore"):
        ax, bx = (x0 - x) / dx, (x1 - x) / dx
        ay, by = (y0 - y) / dy, (y1 - y) / dy
    entry = np.maximum(np.minimum(ax, bx), np.minimum(ay, by))
    exit_ = np.minimum(np.maximum(ax, bx), np.maximum(ay, by))
    return np.min(np.where((entry >= 0) & (entry <= exit_), entry, np.inf), axis=1)


def sample(seed, scan_map, grid, rectangles):
    rng = np.random.default_rng(seed)
    tolerance_m = LocalizationPolicy().tolerance_m
    free = np.argwhere(grid.free)
    cases = {f"{error:.2f} m": [] for error in ERRORS_M}
    cases[ROTATED] = []
    for cell in free[rng.integers(len(free), size=POSES)]:
        x, y = grid.centre(cell)
        yaw = rng.uniform(-np.pi, np.pi)
        ranges = ray_cast(x, y, yaw, rectangles) + rng.normal(0, 0.01, len(ANGLES))
        # Reuse each noisy scan across error sizes for a paired comparison.
        estimates = {}
        for error in ERRORS_M:
            direction = rng.uniform(-np.pi, np.pi)
            estimates[f"{error:.2f} m"] = (x + error * np.cos(direction),
                                          y + error * np.sin(direction), yaw)
        estimates[ROTATED] = (grid.room.width_m - x, grid.room.depth_m - y, yaw + np.pi)
        for case, (px, py, heading) in estimates.items():
            pose = (px, py, heading + rng.normal(0, np.deg2rad(2)))
            cases[case].append(scan_map.agreement(ranges, ANGLE_MIN, ANGLE_STEP, pose,
                                                 range_min=0.10, range_max=12.0,
                                                 tolerance_m=tolerance_m))
    return cases


def calibrate(cases):
    near = [a for case in NEAR_CASES for a in cases[case]]
    # Highest observed cutoff with at most 1% strictly below it, including
    # the mandatory beam-count check in the loss budget.
    min_beams = LocalizationPolicy().min_beams
    scores = sorted(a.fraction if a.beams >= min_beams else -1 for a in near)
    policy = LocalizationPolicy(min_fraction=scores[len(near) // 100])
    rate = sum(not localized(a, policy) for a in near) / len(near)
    return policy, rate


def summarize(cases, policy):
    rows = {}
    for case, agreements in cases.items():
        fractions = [a.fraction for a in agreements]
        percentiles = np.percentile(fractions, [1, 5, 50, 95, 99]).tolist()
        accepted = sum(localized(a, policy) for a in agreements)
        near = case in NEAR_CASES
        rows[case] = {
            "fraction": dict(zip(("p01", "p05", "p50", "p95", "p99"), percentiles)),
            "false_lost": (POSES - accepted) / POSES if near else None,
            "missed_lost": accepted / POSES if not near else None,
        }
    return rows


def report(results):
    lines = [
        "# Lidar agreement at the estimated pose", "",
        f"These scans are synthetic. Each seed used {POSES} random free-floor poses "
        "with 360 beams, 0.01 m Gaussian range noise and a 12 m maximum range. "
        "Translations had random directions. Every estimate included Gaussian heading "
        "noise with a 2° standard deviation. The rotation case also turned the pose "
        "and heading 180° about the room centre.", "",
        f"Seed A ({SEED_A}) selected the highest observed cutoff with at most 1% "
        "false-lost across the pooled 0–0.10 m cases. "
        f"The cutoff was **{results['min_fraction']}** "
        f"with {results['calibration_false_lost']:.2%} false-lost. "
        f"Acceptance also requires at least {results['min_beams']} valid beams. "
        f"A match is within {results['tolerance_m']:.2f} m "
        "of an occupied cell.", "",
        f"## Held-out seed B ({SEED_B})", "",
        f"Pooled false-lost was {results['held_out_false_lost']:.2%}. "
        "False-lost counts rejected estimates up to 0.10 m. Missed-lost counts accepted "
        "estimates above 0.10 m or in the rotation case. Percentiles describe the "
        "fraction of valid beams that matched.", "",
        "| Error | P01 | P05 | Median | P95 | P99 | False-lost | Missed-lost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case, row in results["held_out"].items():
        values = [f"{value:.3f}" for value in row["fraction"].values()]
        for rate in (row["false_lost"], row["missed_lost"]):
            values.append("—" if rate is None else f"{rate:.1%}")
        lines.append("| " + " | ".join([case, *values]) + " |")
    lines.extend(["", f"**{results['held_out'][ROTATED]['missed_lost']:.1%} of rotated "
                  "estimates passed.** The opposite walls line up after a half-turn, "
                  "so many beams still match. The check can also miss shifts along a "
                  "wall and small heading errors. "
                  "Two poses with identical visible geometry produce indistinguishable "
                  "scans. Agreement alone cannot establish a unique pose.", ""])
    return "\n".join(lines)


def main():
    geometry = scene()
    policy, rate = calibrate(sample(SEED_A, *geometry))
    held_out = summarize(sample(SEED_B, *geometry), policy)
    pooled_rate = sum(held_out[case]["false_lost"] for case in NEAR_CASES) / len(NEAR_CASES)
    results = {
        "seed_a": SEED_A, "seed_b": SEED_B, "poses_per_case": POSES,
        "min_fraction": policy.min_fraction, "min_beams": policy.min_beams,
        "tolerance_m": policy.tolerance_m, "calibration_false_lost": rate,
        "held_out_false_lost": pooled_rate,
        "held_out": held_out,
    }
    output = ROOT / "results"
    (output / "localization_check.json").write_text(json.dumps(results, indent=2) + "\n",
                                                    encoding="utf-8")
    markdown = report(results)
    (output / "LOCALIZATION_CHECK.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
