"""Publish remembered floor obstacles in base_link using only depth and /odom."""
from collections import deque
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rover.floor_obstacles import ANGLE_MIN, ANGLE_STEP, BEAMS, FloorObstacles


class FloorScans:
    def __init__(self, mount):
        self.mount = mount
        self.memory = FloorObstacles()
        self.history = deque(maxlen=200)
        self.pending = None
        self.last_valid = None

    def odom(self, stamp, pose):
        self.history.append((stamp, pose))
        self.pair()

    def depth(self, stamp, image, intrinsics):
        if self.last_valid is None or stamp > self.last_valid:
            self.pending = (stamp, image, intrinsics)
            self.pair()

    def pair(self):
        # Wait for odometry on both sides when the image arrives first.
        if self.pending is None or not self.history or self.history[-1][0] < self.pending[0]:
            return
        stamp, image, intrinsics = self.pending
        self.pending = None
        nearest, pose = min(self.history, key=lambda sample: abs(sample[0] - stamp))
        if abs(nearest - stamp) <= 0.2 and self.memory.observe(image, intrinsics, self.mount, pose, stamp):
            self.last_valid = stamp

    def scan(self, now):
        if self.last_valid is not None and 0 <= now - self.last_valid < 1:
            return self.memory.scan(self.history[-1][1], now)


def main():
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image, LaserScan

    rclpy.init()
    node = Node("floor_scan")
    scans = FloorScans(node.declare_parameter("mount", [0.11, 0., 0.13, math.pi / 6]).value)
    publisher = node.create_publisher(LaserScan, "/floor_scan", 1)
    intrinsics = None

    def stamp(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def on_odom(msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        scans.odom(stamp(msg), (p.x, p.y, yaw))

    def on_info(msg):
        nonlocal intrinsics
        intrinsics = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_depth(msg):
        if (intrinsics is None or msg.encoding != "32FC1" or msg.step < msg.width * 4
                or len(msg.data) < msg.height * msg.step):
            return
        dtype = ">f4" if msg.is_bigendian else "<f4"
        image = np.ndarray((msg.height, msg.width), dtype, buffer=msg.data, strides=(msg.step, 4))
        scans.depth(stamp(msg), image, intrinsics)

    def publish():
        now = node.get_clock().now()
        ranges = scans.scan(now.nanoseconds * 1e-9)
        if ranges is None:
            return
        msg = LaserScan()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = "base_link"
        msg.angle_min = ANGLE_MIN
        msg.angle_increment = ANGLE_STEP
        msg.angle_max = ANGLE_MIN + (BEAMS - 1) * ANGLE_STEP
        msg.scan_time = 0.1
        # Cover remembered cells across the 5.2 x 4.2 m room (6.7 m diagonal).
        msg.range_min, msg.range_max = 0., 10.
        msg.ranges = ranges.tolist()
        publisher.publish(msg)

    node.create_subscription(Odometry, "/odom", on_odom, 10)
    node.create_subscription(CameraInfo, "/floor_camera/camera_info", on_info, qos_profile_sensor_data)
    node.create_subscription(Image, "/floor_camera/depth", on_depth, qos_profile_sensor_data)
    node.create_timer(0.1, publish)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
