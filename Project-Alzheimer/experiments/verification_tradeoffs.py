"""Compare review policies using identical synthetic observations per policy."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from perception.detection.base import Detection
from perception.geometry.guided_search import confirm_guided_pair, confirm_guided_views
from perception.simulation import default_room


def simulate(sweeps=300, seed=71):
    rng = np.random.default_rng(seed)
    room = default_room(n_cameras=4)
    surface = room.surface_model["dining_table"]
    shallow = replace(surface, height_m=surface.height_m+.025)
    source, *other = room.cameras.values()
    limits = dict(max_skew_s=.12, max_reprojection_px=4.)
    methods = ("two_views", "two_views_strict_pixels", "two_views_shallow_zone", "three_views")

    def observe(camera, point, confidence, timestamp):
        centre, visible = camera.project_one(point)
        if not visible:
            return None
        centre += rng.normal(0., .8, size=2)
        return Detection(camera.name, "keys", confidence, [*(centre-5), *(centre+5)], timestamp)

    totals = {}
    for scenario in ("true_shallow", "true_varied_height", "unrelated_false_boxes", "physical_lookalike"):
        counts = dict.fromkeys(methods, 0)
        for _ in range(sweeps):
            height = rng.uniform(.03,.055) if scenario != "true_varied_height" else rng.uniform(.005,.12)
            point = room.point_on(surface.name, *rng.uniform(.15,.85,2), clearance_m=height)
            anchor = observe(source,point,.75,10.)
            if anchor is None:
                continue
            observed = []
            for camera in other:
                candidate = point
                if scenario == "unrelated_false_boxes":
                    candidate = room.point_on(surface.name,*rng.uniform(.15,.85,2),clearance_m=.05)
                sample = observe(camera,candidate,.65,10.+rng.uniform(-.04,.04))
                observed.append((camera,[sample] if sample is not None and rng.random()<.8 else []))
            for name,target_surface,err,extent in [
                ("two_views",surface,4.,.12), ("two_views_strict_pixels",surface,1.5,.12),
                ("two_views_shallow_zone",shallow,4.,.04)
            ]:
                for camera,candidates in observed:
                    compatible = [box for box in candidates if confirm_guided_pair(
                        source,anchor,camera,box,target_surface,max_skew_s=.12,
                        max_reprojection_px=err,object_height_m=extent)]
                    if len(compatible)==1:
                        counts[name]+=1
                        break
            if confirm_guided_views(source,anchor,observed,surface,**limits) is not None:
                counts["three_views"]+=1
        totals[scenario]=counts
    return dict(seed=seed,sweeps_per_scenario=sweeps,results=totals)


if __name__=="__main__":
    report=simulate()
    print(json.dumps(report,indent=2))
    Path("results/verification_tradeoffs.json").write_text(json.dumps(report,indent=2))
