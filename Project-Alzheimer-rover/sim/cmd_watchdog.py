"""Stop the robot when velocity commands stop arriving.

Gazebo's VelocityControl, like many motor drivers, holds the last command
forever. When Nav2 stalled for some seconds on a loaded machine the robot kept
driving and hit a wall. This passes /cmd_vel to /cmd_vel_safe and sends zero
once no command has arrived for ``timeout_s`` of simulated time, measured from
odometry stamps so that a slow simulation does not trigger it.

The real robot needs the same guard in its motor controller, where it also
covers a crash of the computer this node runs on.
"""
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node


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
    def __init__(self):
        super().__init__("cmd_watchdog")
        self.watchdog = Watchdog(self.declare_parameter("timeout_s", 0.5).value)
        self.moving = False
        self.publisher = self.create_publisher(Twist, "/cmd_vel_safe", 1)
        self.create_subscription(Twist, "/cmd_vel", self.on_command, 1)
        self.create_subscription(Odometry, "/odom", self.on_odom, 1)

    def on_command(self, msg):
        self.watchdog.command()
        self.moving = any(abs(v) > 1e-6 for v in (msg.linear.x, msg.linear.y, msg.angular.z))
        self.publisher.publish(msg)

    def on_odom(self, msg):
        if self.watchdog.tick(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9):
            self.publisher.publish(Twist())
            if self.moving:  # silence after a zero command is normal
                self.get_logger().warning("commands stopped while moving: robot halted")
            self.moving = False


def main():
    rclpy.init()
    try:
        rclpy.spin(CommandWatchdog())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
