"""Wheel odometry that drifts, from Gazebo's exact odometry.

Gazebo's OdometryPublisher noise only touches the reported twist: its pose is
the ground truth. A robot localizing with that is not being tested. This node
integrates the exact motion with a systematic scale and yaw error plus random
slip, and publishes /odom and odom -> base_link starting from zero.

The error sizes are assumptions for a small mecanum robot, not measurements of
a MentorPi. Replace them once the real robot has been driven a known distance.
"""
import math
import random

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


class DriftModel:
    """Pure integration, so it can be tested without ROS."""

    def __init__(self, seed=0, scale_x=0.02, scale_y=0.05, yaw_per_m=math.radians(1.0),
                 slip=0.05, yaw_slip=0.05):
        self.random = random.Random(seed)
        self.scale_x, self.scale_y, self.yaw_per_m = scale_x, scale_y, yaw_per_m
        self.slip, self.yaw_slip = slip, yaw_slip
        self.last = None
        self.pose = (0.0, 0.0, 0.0)

    def update(self, x, y, yaw):
        """Exact pose in, drifted pose relative to the first one out."""
        if self.last is not None:
            lx, ly, lyaw = self.last
            c, s = math.cos(lyaw), math.sin(lyaw)
            forward = c * (x - lx) + s * (y - ly)
            left = -s * (x - lx) + c * (y - ly)
            turn = math.remainder(yaw - lyaw, math.tau)
            travelled = math.hypot(forward, left)
            forward *= 1 + self.scale_x + self.random.gauss(0, self.slip)
            left *= 1 + self.scale_y + self.random.gauss(0, self.slip)
            turn = turn * (1 + self.random.gauss(0, self.yaw_slip)) + self.yaw_per_m * travelled
            px, py, pyaw = self.pose
            c, s = math.cos(pyaw), math.sin(pyaw)
            self.pose = (px + c * forward - s * left, py + s * forward + c * left,
                         math.remainder(pyaw + turn, math.tau))
        self.last = (x, y, yaw)
        return self.pose


class DriftingOdometry(Node):
    def __init__(self):
        super().__init__("drifting_odom")
        self.model = DriftModel(self.declare_parameter("seed", 0).value)
        self.publisher = self.create_publisher(Odometry, "/odom", 10)
        self.broadcaster = TransformBroadcaster(self)
        self.create_subscription(Odometry, "/odom_exact", self.on_odom, 50)

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        x, y, yaw = self.model.update(p.x, p.y, yaw)
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        q.x, q.y, q.z, q.w = 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)
        msg.header.frame_id, msg.child_frame_id = "odom", "base_link"
        self.publisher.publish(msg)

        t = TransformStamped()
        t.header, t.child_frame_id = msg.header, "base_link"
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation = q
        self.broadcaster.sendTransform(t)


def main():
    rclpy.init()
    node = DriftingOdometry()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
