"""Synthetic 4-camera optical-tag size sweep for a tagged key ring."""
import json
from pathlib import Path

import cv2
import numpy as np

from perception.geometry.calibration import marker_corner_points
from perception.geometry.errors import GeometryError
from perception.geometry.markers import detect_markers
from perception.geometry.triangulation import triangulate_observations
from perception.simulation import default_room


ID = 49
# Short white quiet zone around the black square.
PATTERN = np.pad(cv2.aruco.generateImageMarker(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), ID, 180), 30,
    constant_values=255)
BLACK_CORNERS = np.float32([[30,30],[209,30],[209,209],[30,209]])


def render(camera, centre, side, angle, rng, blur_px, light):
    coords = marker_corner_points(centre[:2], side, height_m=centre[2], yaw_deg=angle)
    pixels, visible = camera.project(coords)
    if not visible.all():
        return None
    intrinsics = camera.intrinsics
    # Render only the marker and its margin at 3x; area downsampling gives
    # fractional pixel coverage before adding camera blur and noise.
    lo = np.maximum(np.floor(pixels.min(axis=0)-45).astype(int), 0)
    hi = np.minimum(np.ceil(pixels.max(axis=0)+45).astype(int),
                    [intrinsics.width,intrinsics.height])
    size = tuple(hi-lo)
    transform = cv2.getPerspectiveTransform(BLACK_CORNERS, np.float32((pixels-lo)*3))
    oversampled = cv2.warpPerspective(PATTERN, transform, (size[0]*3,size[1]*3),
                                     borderValue=145)
    patch = cv2.resize(oversampled,size,interpolation=cv2.INTER_AREA)
    patch = cv2.GaussianBlur(patch,(0,0),blur_px)
    patch = np.clip(light*patch + rng.normal(0,2.5,patch.shape),0,255).astype(np.uint8)
    frame = np.full((intrinsics.height,intrinsics.width),round(145*light),np.uint8)
    frame[lo[1]:hi[1],lo[0]:hi[0]] = patch
    return frame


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
