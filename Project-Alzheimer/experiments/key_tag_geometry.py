"""Synthetic 4-camera optical-tag size sweep for a tagged key ring."""
import json
from pathlib import Path

import cv2
import numpy as np

from perception.geometry.errors import GeometryError
from perception.geometry.markers import detect_markers
from perception.geometry.triangulation import triangulate_observations
from perception.simulation import PHONE_MARKER_ID as ID, default_room, render_marker_view as render


def main():
    cv2.setNumThreads(2)
    rng=np.random.default_rng(74)
    room=default_room(n_cameras=4)
    centres=[(p+np.array([0,0,.015]), rng.uniform(0,360))
             for name,p in room.sample_points_on_surfaces(8,rng=rng) if name!="floor"]
    data={}
    for conditions,blur,light in (("clear",.55,1.),("dim_blurred",1.2,.5)):
        data[conditions]={}
        for width_mm in (25,40,60,90):
            seen=paired=0
            errors=[]
            for point,angle in centres:
                views=[]
                for camera in room.cameras.values():
                    frame=render(camera,point,width_mm/1000.,angle,rng,blur,light)
                    if frame is None:
                        continue
                    corners=detect_markers(frame).get(ID)
                    if corners is not None:
                        views.append((camera,corners.mean(axis=0)))
                seen += bool(views)
                if len(views)>=2:
                    try:
                        estimate=triangulate_observations(views)
                    except GeometryError:
                        continue
                    paired+=1
                    errors.append(float(np.linalg.norm(point-estimate.point_world)))
            data[conditions][width_mm]=dict(positions=len(centres),one_or_more=seen,
                                             triangulated=paired,
                                             median_error_mm=round(1000*np.median(errors),2) if errors else None)
    print(json.dumps(data,indent=2))
    Path("results/key_tag_geometry.json").write_text(json.dumps(data,indent=2))


if __name__ == "__main__":
    main()
