"""Compare four-camera layouts at the same native resolution."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.key_tag_geometry import ID, render
from perception.detection.mock import DetectorProfile, TYPICAL_OBJECT_SIZES_M, apparent_size_px
from perception.geometry.camera import Camera, CameraIntrinsics
from perception.geometry.frames import Pose
from perception.geometry.markers import detect_markers
from perception.geometry.triangulation import DEFAULT_MIN_RAY_ANGLE_DEG, max_pairwise_angle_deg
from perception.simulation import default_room


def layouts(room):
    field = next(iter(room.cameras.values())).intrinsics
    detail = CameraIntrinsics.from_fov(field.width,field.height,50.)
    target = room.point_on("dining_table",clearance_m=.04)
    west = Camera("detail_west", detail, Pose.look_at(target+[-1.25,.15,.95],target))
    east = Camera("detail_east", detail, Pose.look_at(target+[1.25,-.15,.95],target))
    first, second, third, fourth = room.cameras.values()
    return {
        "four_wide": (first,second,third,fourth),
        "three_wide_one_detail": (first,second,third,west),
        "two_wide_two_detail": (first,second,west,east),
    }


def main():
    room = default_room()
    points = room.sample_points_on_surfaces(50, rng=np.random.default_rng(43))
    groups = np.array([name for name,_ in points])
    profile=DetectorProfile.measured_per_item()
    rng=np.random.default_rng(42)
    combinations4=list(combinations(range(4),2))
    independent=rng.random((len(points),200,4))
    draws=np.where(rng.random((len(points),200,1))<.5, rng.random((len(points),200,1)), independent)
    report={}
    for key,cameras in layouts(room).items():
        p=np.zeros((len(points),4))
        pixels=np.zeros_like(p)
        pairs=np.zeros((len(points),len(combinations4)),bool)
        for i,(_,support) in enumerate(points):
            point = support + [0.,0.,.04]
            rays={}
            for j,camera in enumerate(cameras):
                pix,visible = camera.project_one(point)
                if visible:
                    rays[j]=camera.pixel_to_ray(pix)
                    pixels[i,j]=apparent_size_px(camera,point,TYPICAL_OBJECT_SIZES_M["keys"])
                    p[i,j]=profile.recall_at(pixels[i,j],"keys")
            pairs[i]=[a in rays and b in rays and
                      max_pairwise_angle_deg([rays[a],rays[b]])>=DEFAULT_MIN_RAY_ANGLE_DEG for a,b in combinations4]
        found=draws<p[:,None,:]
        paired=np.stack([found[:,:,a]&found[:,:,b]&pairs[:,i,None]
                         for i,(a,b) in enumerate(combinations4)],axis=-1).any(-1)
        data={}
        for group in (*sorted(set(groups)), "all"):
            selected=groups==group if group!="all" else np.ones(len(groups),bool)
            data[group]=dict(any_detection=float(found.any(-1)[selected].mean()),
                             usable_pair=float(paired[selected].mean()),
                             median_second_view_pixels=float(np.median(np.sort(pixels[selected],axis=1)[:,-2])),
                             geometric_pair=float(pairs.any(axis=1)[selected].mean()))
        tag_rng=np.random.default_rng(17)
        tagged=[]
        for name,point in points:
            if name!="dining_table":
                continue
            angle=tag_rng.uniform(0,360)
            count=0
            for camera in cameras:
                image=render(camera,point+[0.,0.,.015],.04,angle,tag_rng,1.2,.5)
                count+=image is not None and ID in detect_markers(image)
            tagged.append(count)
        data["dim_40mm_tag_in_priority_zone"]=dict(points=len(tagged),seen=sum(c>=1 for c in tagged),
                                                    two_or_more=sum(c>=2 for c in tagged))
        report[key]=data
        print(key,data["dining_table"],data["all"],data["dim_40mm_tag_in_priority_zone"],flush=True)
    Path("results/key_camera_layouts.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    import cv2
    cv2.setNumThreads(2)
    main()
