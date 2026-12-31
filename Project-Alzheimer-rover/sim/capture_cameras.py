"""Photograph every planned scene with the four simulated cameras.

Step 2 of 3. Runs in ROS 2 (WSL), started by run_cameras.sh. Writes
build/cameras/images/NN_<camera>.png. The images are synthetic and stay local.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from ros_gz_interfaces.srv import SetEntityPose
from sensor_msgs.msg import Image
from std_msgs.msg import Bool

# "cameras" (camera_world.py) or "items" (item_world.py).
BUILD = Path(__file__).resolve().parent / "build" / os.environ.get("CAMERA_SCENE", "cameras")


class Studio(Node):
    def __init__(self, cameras):
        super().__init__("camera_studio")
        self.cameras, self.latest = cameras, {}
        for name in cameras:
            self.create_subscription(Image, f"/{name}/image", lambda m, n=name: self.latest.__setitem__(n, m), 1)
        self.trigger = self.create_publisher(Bool, "/cameras/trigger", 1)
        self.mover = self.create_client(SetEntityPose, "/world/recall_room/set_pose")

    def move(self, name, x, y, z, yaw):
        request = SetEntityPose.Request()
        request.entity.name, request.entity.type = name, request.entity.MODEL
        p = request.pose
        p.position.x, p.position.y, p.position.z = x, y, z
        p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        future = self.mover.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=20)
        if not future.done() or not future.result().success:
            raise RuntimeError(f"could not move {name}")

    def shoot(self, timeout_s=30.0):
        """One fresh image per camera."""
        self.latest.clear()
        end, asked = time.monotonic() + timeout_s, 0.0
        while len(self.latest) < len(self.cameras):
            now = time.monotonic()
            if now > end:
                raise RuntimeError(f"no image from {sorted(set(self.cameras) - set(self.latest))}")
            if now - asked > 3.0:  # a trigger sent before discovery is lost: ask again
                self.trigger.publish(Bool(data=True))
                asked = now
            rclpy.spin_once(self, timeout_sec=0.05)
        return {n: np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)[:, :, ::-1]
                for n, m in self.latest.items()}


def once(folder):
    """One photo from each camera of the scene as it is now, for demo.py."""
    folder.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    studio = Studio(["cam_sw", "cam_ne", "cam_se", "cam_nw"])
    for name, image in studio.shoot(120.0).items():
        cv2.imwrite(str(folder / f"{name}.png"), image)
    print("photos taken", flush=True)
    rclpy.shutdown()


def main():
    if sys.argv[1:2] == ["--once"]:
        return once(Path(sys.argv[2]))
    plan = json.loads((BUILD / "plan.json").read_text())
    images = BUILD / "images"
    images.mkdir(exist_ok=True)
    rclpy.init()
    studio = Studio(plan["cameras"])
    if not studio.mover.wait_for_service(timeout_sec=60):
        raise SystemExit("Gazebo's set_pose service did not appear")
    studio.shoot(60.0)  # warm up: the first render loads textures
    started = time.monotonic()
    for index, spot in enumerate(plan["placements"]):
        for name, pose in spot["move"].items():
            studio.move(name, *pose)
        studio.shoot()  # may have been rendered as the phone moved
        for name, image in studio.shoot().items():
            cv2.imwrite(str(images / f"{index:02d}_{name}.png"), image)
    print(f"{len(plan['placements'])} placements in {time.monotonic() - started:.0f} s", flush=True)
    rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
