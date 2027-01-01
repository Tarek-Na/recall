"""Where does the real perception pipeline think the photographed phone is?

Step 3 of 3. Runs in the project's own environment:

    python locate_phone.py [--json ../results/camera_phone.json]

The pixels come from Gazebo; everything after them is the production path:
the ArUco item-tag reader, ray triangulation, the tracker, and the item store
that the assistant reads. The true position is used only to score the answer.
"""
import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM.parents[1] / "Project-Alzheimer"))

from perception.clock import ManualClock  # noqa: E402
from perception.config import RoomConfig  # noqa: E402
from perception.run import build_runtime  # noqa: E402
from perception.storage import ItemStore  # noqa: E402

SWEEPS = 8


class NothingElse:
    """No general detector: only the marker can report the phone."""

    labels = ("glasses", "keys", "remote")

    def detect(self, frame, camera_name, timestamp):
        return []


def locate(config, frames, marker_id):
    """(status from the store, cameras that decoded the marker) for one still scene."""
    clock = ManualClock(1_800_000_000.0)
    with ItemStore(clock=clock) as store:
        runtime = build_runtime(config, detector=NothingElse(), sources={}, store=store, clock=clock,
                                item_tags=[f"phone_mobile={marker_id}"])
        for _ in range(SWEEPS):
            report = runtime.pipeline.step(frames, clock.now())
            clock.advance(1.0)
        if report.cameras_skipped:
            raise RuntimeError(report.cameras_skipped)
        return store.where_is("phone_mobile"), sorted(n for n, count in report.detections.items() if count)


def locate_placement(build, index):
    """One placement from its files, in a worker process."""
    cv2.setNumThreads(1)
    plan = json.loads((build / "plan.json").read_text(encoding="utf-8"))
    frames = {name: cv2.imread(str(build / "images" / f"{index:02d}_{name}.png")) for name in plan["cameras"]}
    missing = [name for name, frame in frames.items() if frame is None]
    if missing:
        raise SystemExit(f"placement {index}: no image from {missing}; run run_cameras.sh")
    status, seen_by = locate(RoomConfig.load(build / "room.json"), frames, plan["marker_id"])
    position = None if status.position_world is None else [float(v) for v in status.position_world]
    return position, status.surface_name, bool(status.surface_assumed), seen_by


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", type=Path, default=SIM / "build" / "cameras")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    plan = json.loads((args.build / "plan.json").read_text(encoding="utf-8"))
    count = len(plan["placements"])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        located = list(pool.map(locate_placement, [args.build] * count, range(count)))

    rows = []
    for index, spot in enumerate(plan["placements"]):
        position, surface, assumed, seen_by = located[index]
        true = np.array(spot["true_point"])
        row = {"surface": spot["surface"], "true": [round(v, 4) for v in true.tolist()], "decoded_by": seen_by}
        if position is None:
            row.update(found=False)
        else:
            error = np.asarray(position) - true
            row.update(found=True, estimate=[round(float(v), 4) for v in position],
                       error_cm=round(float(np.linalg.norm(error)) * 100, 2),
                       floor_plan_error_cm=round(float(np.linalg.norm(error[:2])) * 100, 2),
                       reported_surface=surface, surface_assumed=assumed)
        rows.append(row)
        print(f"{index:2} {row['surface']:16} cameras={len(seen_by)} " + (
            f"error={row['error_cm']:6.2f} cm on {row['reported_surface']}"
            f"{' (surface assumed)' if row['surface_assumed'] else ''}" if row["found"] else "not found"), flush=True)

    found = [r for r in rows if r["found"]]
    measured = [r for r in found if not r["surface_assumed"]]
    errors = [r["error_cm"] for r in measured]
    summary = {"placements": len(rows), "found": len(found), "triangulated": len(measured),
               "wrong_surface": sum(r["reported_surface"] != r["surface"] for r in found),
               "cameras_per_placement": dict(sorted(Counter(len(r["decoded_by"]) for r in rows).items())),
               "triangulated_error_cm": {"median": round(float(np.median(errors)), 2),
                                         "max": round(max(errors), 2)} if errors else None}
    print(json.dumps(summary))
    if args.json:
        args.json.write_text(json.dumps({"image_width": plan["width"], "marker_m": plan["marker_m"],
                                         "seed": plan["seed"], "summary": summary, "placements": rows}, indent=2) + "\n",
                             encoding="utf-8")


if __name__ == "__main__":
    main()
