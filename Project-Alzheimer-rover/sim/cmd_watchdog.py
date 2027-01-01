"""Stop the robot when velocity commands stop arriving.

Gazebo's VelocityControl, like many motor drivers, holds the last command
forever. When Nav2 stalled for some seconds on a loaded machine the robot kept
driving and hit a wall. This passes /cmd_vel to /cmd_vel_safe and sends zero
once no command has arrived for ``timeout_s`` of simulated time, measured from
odometry stamps so that a slow simulation does not trigger it.

The real robot needs the same guard in its motor controller, where it also
covers a crash of the computer this node runs on.
"""
import math
from pathlib import Path
import sys

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rover.proximity import STOP, ProximityGuard


class Watchdog:
    """The timing rule alone, so it can be tested without ROS."""

    def __init__(self, timeout_s=0.5):
        if not timeout_s > 0:
            raise ValueError("timeout must be positive")
        self.timeout_s = timeout_s
        self.now = None
        self.last_command = None
        self.stopped = True

    def command(self):
        self.last_command, self.stopped = self.now, False

    def tick(self, now):
        """Advance time. True exactly once per silence: send a stop now."""
        self.now = now
        if self.stopped:
            return False
        if self.last_command is None:  # commanded before the first odometry
            self.last_command = now
        if now - self.last_command <= self.timeout_s:
            return False
        self.stopped = True
        return True


class CommandWatchdog(Node):
    # The floor camera misses the lowest 2.5 cm (toe tips) and rounds to 2 cm cells. In one
    # trip that hid 4 cm of a person's foot, so low obstacles get more room than the lidar's 5 cm.
    FLOOR_MARGIN_M = 0.08

    def __init__(self):
        super().__init__("cmd_watchdog")
        self.watchdog = Watchdog(self.declare_parameter("timeout_s", 0.5).value)
        self.guard = ProximityGuard() if self.declare_parameter("guard", True).value else None
        camera = self.declare_parameter("floor_camera", True).value
        self.floor_guard = ProximityGuard(self.FLOOR_MARGIN_M) if self.guard and camera else None
        self.floor_empty = False
        self.pose = None
        self.command = STOP
        self.blocked = False
        self.moving = False
        self.publisher = self.create_publisher(Twist, "/cmd_vel_safe", 1)
        self.create_subscription(Twist, "/cmd_vel", self.on_command, 1)
        self.create_subscription(Odometry, "/odom", self.on_odom, 1)
        if self.guard:
            self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        if self.floor_guard:
            self.create_subscription(LaserScan, "/floor_scan", self.on_floor_scan, qos_profile_sensor_data)

    def publish_command(self):
        safe = self.command
        if self.guard:
            now = max(self.watchdog.now or 0, self.get_clock().now().nanoseconds * 1e-9)
            safe = self.guard.limit(self.command, now)
            clearance = self.guard.clearance
            if self.floor_guard:
                floor = self.floor_guard
                if self.floor_empty and floor.stamp is not None and 0 <= now - floor.stamp <= 0.5:
                    # A fresh, complete virtual scan can legitimately be all clear.
                    limited = self.command
                else:
                    limited = floor.limit(self.command, now)
                if math.hypot(*limited) < math.hypot(*safe):
                    safe, clearance = limited, floor.clearance
            blocked = safe != self.command
            if blocked and not self.blocked:
                detail = "unavailable" if clearance is None else f"{clearance:.3f} m"
                self.get_logger().warning(f"proximity guard limited command, clearance {detail}")
            self.blocked = blocked
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = safe
        self.moving = any(abs(v) > 1e-6 for v in safe)
        self.publisher.publish(msg)

    def on_command(self, msg):
        self.watchdog.command()
        command = (msg.linear.x, msg.linear.y, msg.angular.z)
        self.command = command if all(map(math.isfinite, command)) else STOP
        self.publish_command()

    def on_scan(self, msg):
        self.update_scan(self.guard, msg)

    def on_floor_scan(self, msg):
        # Each virtual scan already contains the full memory, including close returns.
        self.floor_guard = ProximityGuard(self.FLOOR_MARGIN_M)
        self.floor_empty = len(msg.ranges) == 360 and all(r == math.inf for r in msg.ranges)
        self.update_scan(self.floor_guard, msg)

    def update_scan(self, guard, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        guard.scan(stamp, self.pose, msg.ranges, msg.angle_min, msg.angle_increment,
                   msg.range_min, msg.range_max)
        if not self.watchdog.stopped:
            self.publish_command()

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, yaw)
        now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.watchdog.tick(now):
            self.publisher.publish(Twist())
            if self.moving:  # silence after a zero command is normal
                self.get_logger().warning("commands stopped while moving: robot halted")
            self.moving = False
            self.blocked = False
        elif self.moving and any(g and now - g.stamp > 0.5 for g in (self.guard, self.floor_guard)):
            self.publish_command()


def main():
    rclpy.init()
    try:
        rclpy.spin(CommandWatchdog())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
