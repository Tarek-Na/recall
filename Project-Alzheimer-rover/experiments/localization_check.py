"""Calibrate and evaluate scan agreement with synthetic lidar in the example room."""

import json
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from rover.localization import LocalizationPolicy, ScanMap, localized, localized_globally
from rover.world import Grid, load_room
from sim import generate_world


ROOT = Path(__file__).resolve().parents[1]
SEED_A, SEED_B = 101, 202
POSES = 200
ERRORS_M = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0, 2.0)
NEAR_CASES = {f"{error:.2f} m" for error in ERRORS_M if error <= 0.10}
ROTATED = "180° rotation"
SHIFTS_M = (0.5, 1.0, 1.5)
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


def sample(seed, grid, rectangles):
    rng = np.random.default_rng(seed)
    # Adding wall cases must not change the original scans or estimates.
    wall_rng = np.random.default_rng([seed, 1])
    free = np.argwhere(grid.free)
    cases = {f"{error:.2f} m": [] for error in ERRORS_M}
    cases[ROTATED] = []
    for shift in SHIFTS_M:
        cases[f"{shift:.1f} m parallel to wall"] = []
    width, depth = grid.room.width_m, grid.room.depth_m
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
        estimates[ROTATED] = (width - x, depth - y, yaw + np.pi)
        for case, (px, py, heading) in estimates.items():
            pose = (px, py, heading + rng.normal(0, np.deg2rad(2)))
            cases[case].append((ranges, pose))

        # Move parallel to the closest wall, towards the longer stretch of room.
        horizontal = min(y, depth - y) <= min(x, width - x)
        for shift in SHIFTS_M:
            dx = shift * (1 if x < width / 2 else -1) if horizontal else 0
            dy = 0 if horizontal else shift * (1 if y < depth / 2 else -1)
            pose = (x + dx, y + dy, yaw + wall_rng.normal(0, np.deg2rad(2)))
            cases[f"{shift:.1f} m parallel to wall"].append((ranges, pose))
    return cases


def evaluate_case(scan_map, samples):
    limits = dict(range_min=0.10, range_max=12.0, tolerance_m=LocalizationPolicy().tolerance_m)
    results = []
    for ranges, pose in samples:
        args = (ranges, ANGLE_MIN, ANGLE_STEP, pose)
        agreement = scan_map.agreement(*args, **limits)
        start = perf_counter()
        alternative = scan_map.better_elsewhere(*args, **limits)
        results.append((agreement, alternative, perf_counter() - start))
    return results


def evaluate(pool, scan_map, cases):
    pending = {name: pool.submit(evaluate_case, scan_map, samples)
               for name, samples in cases.items()}
    return {name: job.result() for name, job in pending.items()}


def calibrate(cases):
    near = [pair for case in NEAR_CASES for pair in cases[case]]
    policy = LocalizationPolicy()
    # Absolute failures spend part of the budget before the margin is applied.
    advantages = sorted((b.fraction - a.fraction for a, b, _ in near
                         if localized(a, policy)), reverse=True)
    budget = len(near) // 100 - (len(near) - len(advantages))
    if budget < 0:
        raise ValueError("The fixed absolute check alone exceeds the 1% loss budget")
    policy = replace(policy, max_advantage=max(0.0, float(advantages[budget])))
    lost = sum(not localized_globally(a, b, policy) for a, b, _ in near)
    return policy, lost / len(near)


def summarize(cases, policy):
    rows = {}
    for case, pairs in cases.items():
        fractions = [a.fraction for a, _, _ in pairs]
        percentiles = np.percentile(fractions, [1, 5, 50, 95, 99]).tolist()
        old = sum(localized(a, policy) for a, _, _ in pairs)
        combined = sum(localized_globally(a, b, policy) for a, b, _ in pairs)
        near = case in NEAR_CASES
        rows[case] = {
            "fraction": dict(zip(("p01", "p05", "p50", "p95", "p99"), percentiles)),
            "absolute_pass": old, "combined_pass": combined,
            "false_lost": (POSES - old) / POSES if near else None,
            "missed_lost": old / POSES if not near else None,
            "combined_false_lost": (POSES - combined) / POSES if near else None,
            "combined_missed_lost": combined / POSES if not near else None,
        }
    return rows


def report(results):
    lines = [
        "# Lidar agreement and alternative poses", "",
        f"Each case used {POSES} simulated free-floor poses in the example room. "
        "The same 360-beam scans were reused across cases within each seed. "
        "Range noise had a 0.01 m standard deviation and the maximum range was 12 m. "
        "Every estimate included Gaussian heading noise with a 2° standard deviation. "
        "Translations used random directions. Wall shifts ran parallel to the closest wall "
        "toward the longer stretch of room. The rotation turned the position and heading "
        "180° about the room centre.", "",
        f"The absolute check requires {results['min_beams']} valid beams and a match "
        f"fraction of at least {results['min_fraction']} within {results['tolerance_m']:.2f} m "
        "of occupied cells. The combined check also rejects a pose if another free pose "
        "at least 0.30 m away or 20° apart fits better by more than "
        f"**{results['max_advantage']:.2%}** of valid beams.", "",
        f"Seed A ({SEED_A}) selected the smallest margin with at most 1% false-lost "
        f"across {3 * POSES} estimates with errors up to 0.10 m. "
        f"The combined check rejected {results['calibration_false_lost']:.2%}, "
        f"including {results['calibration_absolute_false_lost']:.2%} rejected by the "
        "absolute check.", "",
        f"## Held-out seed B ({SEED_B})", "",
        f"False-lost through 0.10 m was {results['held_out_false_lost']:.2%} with "
        f"the absolute check and {results['held_out_combined_false_lost']:.2%} with "
        "the combined check. Passes above 0.10 m and for half-turns are missed losses.", "",
        f"| Error | Absolute passes / {POSES} | Combined passes / {POSES} |",
        "|---|---:|---:|",
    ]
    for case, row in results["held_out"].items():
        old, combined = row["absolute_pass"], row["combined_pass"]
        lines.append(f"| {case} | {old} ({old / POSES:.1%}) | "
                     f"{combined} ({combined / POSES:.1%}) |")
    lines.extend([
        "", "A half-turn can align opposite walls and a parallel shift can preserve "
        "many wall returns. These errors can still pass when the improvement stays "
        "within the margin. Identical views tie. The coarse search can also miss "
        "a better match between sampled poses.", "",
        f"On {results['processor']}, the search took {results['search_mean_ms']:.1f} ms "
        f"per scan on average (p95 {results['search_p95_ms']:.1f} ms) on seed B. "
        f"The full experiment took {results['elapsed_s']:.1f} s with four processes.", "",
    ])
    return "\n".join(lines)


def main():
    start = perf_counter()
    scan_map, grid, rectangles = scene()
    with ProcessPoolExecutor(max_workers=4) as pool:
        samples = sample(SEED_A, grid, rectangles)
        calibration = evaluate(pool, scan_map, {k: v for k, v in samples.items()
                                                if k in NEAR_CASES})
        policy, rate = calibrate(calibration)
        held = evaluate(pool, scan_map, sample(SEED_B, grid, rectangles))
    held_out = summarize(held, policy)
    times = [seconds * 1000 for pairs in held.values() for _, _, seconds in pairs]
    results = {
        "seed_a": SEED_A, "seed_b": SEED_B, "poses_per_case": POSES,
        "min_fraction": policy.min_fraction, "min_beams": policy.min_beams,
        "tolerance_m": policy.tolerance_m, "max_advantage": policy.max_advantage,
        "calibration_false_lost": rate,
        "calibration_absolute_false_lost": sum(
            not localized(a, policy) for pairs in calibration.values() for a, _, _ in pairs
        ) / (POSES * len(NEAR_CASES)),
        "held_out_false_lost": np.mean([held_out[k]["false_lost"] for k in NEAR_CASES]),
        "held_out_combined_false_lost": np.mean(
            [held_out[k]["combined_false_lost"] for k in NEAR_CASES]),
        "held_out": held_out, "processor": platform.processor(),
        "search_mean_ms": np.mean(times), "search_p95_ms": np.percentile(times, 95),
        "elapsed_s": perf_counter() - start,
    }
    output = ROOT / "results"
    (output / "localization_check.json").write_text(json.dumps(results, indent=2) + "\n",
                                                    encoding="utf-8")
    markdown = report(results)
    (output / "LOCALIZATION_CHECK.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
