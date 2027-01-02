"""Drive the simulated MentorPi to a Recall search area through Nav2, and score it.

The stand-off spot comes from the same planner as the kinematic simulator
(rover.planner via Mission.plan), from where the robot *believes* it is
(AMCL). Nav2 then plans and drives with its own costmaps and controller.
Scoring uses Gazebo's ground-truth pose, which the robot never sees.

    python3 recall_trip.py --centre 1.2 3.1 --surface coffee_table [--item remote_tv]
    python3 recall_trip.py --route route_room.json --repeat 3 --json ../results/sim_route.json

Prints one JSON object per trip. Each trip starts where the last one ended.
Runs inside ROS 2 Jazzy (WSL), with run_sim.sh up.
"""
import argparse
import json
import math
import os
import sys
import threading
import time
from collections import deque
from functools import partial
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rover import Mission, MissionConfig, StandoffPolicy, load_room  # noqa: E402
from rover.drive_checks import CONTACT_CENTRE_M, ObjectGaps, item_error, near_item  # noqa: E402
from rover.goal_change import GoalChange  # noqa: E402
from rover.localization import LocalizationPolicy, ScanMap, localized_globally  # noqa: E402
from rover.nav2_wait import SteadyStart, await_reply, send_goal, wait_for_active  # noqa: E402
from rover.walker import Walker  # noqa: E402

SCAN_MAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "room_scan_map.yaml")

# Give up once the lidar has disagreed with the map for this long. One bad scan
# is not enough: 1-3% of scans from a good pose fail the check
# (results/LOCALIZATION_CHECK.md).
LOST_AFTER_S = 0.5


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def angle_deg(a):
    return abs(math.degrees(math.remainder(a, math.tau)))


class Observer:
    """The true pose, and the robot's own estimate at the same instant.

    Runs on its own node and thread. Sharing the navigator's spin loop left a
    backlog of transforms, so an old estimate was compared with a new truth.
    /odom_exact is Gazebo's exact pose in world coordinates; no Nav2 node
    subscribes to it.
    """

    def __init__(self, obstacles=None, floor_camera=True, walk=None):
        self.node = Node("trip_observer", parameter_overrides=[
            Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.stamp, self.truth, self.path_length = None, None, 0.0
        self.room, self.clearance = load_room(), math.inf
        self.walker = Walker(walk) if walk is not None else None
        self.walk_armed = False
        self._person_history = deque(maxlen=120)
        origin = walk["person_origin"] if walk is not None else None
        self.gaps = ObjectGaps(obstacles, origin) if obstacles is not None else None
        self._gap_lock = threading.Lock()
        self._history = deque(maxlen=60)
        self.buffer = Buffer()
        self._listener = TransformListener(self.buffer, self.node)
        self.node.create_subscription(Odometry, "/odom_exact", self._truth, 10)
        if self.walker is not None:
            self._person_cmd = self.node.create_publisher(Twist, "/person/cmd_vel", 10)
            self.node.create_subscription(Odometry, "/person/odom", self._person, 10)
        self._scans = deque(maxlen=20)
        self.scan_map = ScanMap.load(SCAN_MAP)
        self.node.create_subscription(LaserScan, "/scan", lambda m: self._scans.append(m), qos_profile_sensor_data)
        self._floor = deque(maxlen=1) if floor_camera else None
        if floor_camera:
            self.node.create_subscription(LaserScan, "/floor_scan", lambda m: self._floor.append(m), qos_profile_sensor_data)
        self._initial = self.node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def close(self):
        """Stop the thread before ROS shuts down; otherwise the process aborts on exit."""
        self._executor.shutdown()
        self._thread.join(timeout=5)
        if self.walker is not None:
            self._person_cmd.publish(Twist())
        self.node.destroy_node()

    def _spin(self):
        try:
            self._executor.spin()
        except (ExternalShutdownException, RuntimeError):
            pass

    def _person(self, msg):
        stamp = Time.from_msg(msg.header.stamp)
        p = msg.pose.pose
        pose = (p.position.x, p.position.y, yaw_of(p.orientation))
        with self._gap_lock:
            command = Twist()
            if self.walk_armed and self.truth is not None:
                velocity = self.walker.update(stamp.nanoseconds / 1e9, pose, self.truth[:2])
                command.linear.x, command.linear.y, command.angular.z = velocity
            self._person_history.append((stamp.nanoseconds, pose, self.walker.crossings_done))
            self._person_cmd.publish(command)

    def _truth(self, msg):
        p = msg.pose.pose
        pose = (p.position.x, p.position.y, yaw_of(p.orientation))
        if self.truth is not None:
            self.path_length += math.dist(pose[:2], self.truth[:2])
        x, y = pose[:2]
        with self._gap_lock:
            self.clearance = min(self.clearance, x, y, self.room.width_m - x, self.room.depth_m - y,
                                 *(float(f.distance(x, y)) for f in self.room.furniture))
            self.stamp, self.truth = Time.from_msg(msg.header.stamp), pose
            if self.gaps is not None:
                person = self._person_history[-1][1] if self._person_history else None
                self.gaps.update(pose, person, self.stamp.nanoseconds / 1e9)
        self._history.append((self.stamp, pose))

    def reset_gaps(self):
        with self._gap_lock:
            self.clearance = math.inf
            if self.gaps is not None:
                person = self._person_history[-1][1] if self._person_history else None
                self.gaps.reset(self.truth, person, self.stamp.nanoseconds / 1e9)

    def collided(self):
        if self.gaps is not None:
            return self.gaps.collided
        return self.clearance <= CONTACT_CENTRE_M

    def finish_gaps(self, end_stamp=None):
        """Stop the walker and capture the pose closest to the scored robot pose."""
        with self._gap_lock:
            if self.gaps is None:
                return {"closest_approach_m": round(self.clearance, 3)}
            report = {"closest_approach_m": round(min(self.clearance, self.gaps.centre), 3),
                      **self.gaps.report()}
            if self.walker is not None:
                self.walk_armed = False
                self._person_cmd.publish(Twist())
                end = (end_stamp or self.stamp).nanoseconds
                _, pose, count = min(self._person_history, key=lambda sample: abs(sample[0] - end))
                report.update(person_end_truth=list(pose), person_crossings_done=count)
            return report

    def steady(self, check):
        try:
            transform = self.buffer.lookup_transform("odom", "base_link", Time())
            transform_ns = Time.from_msg(transform.header.stamp).nanoseconds
        except TransformException:
            transform_ns = None
        scan_ns = Time.from_msg(self._scans[-1].header.stamp).nanoseconds if self._scans else None
        now = self.node.get_clock().now().nanoseconds
        if self.walker is not None:
            person_ns = self._person_history[-1][0] if self._person_history else None
            if person_ns is None or abs(now - person_ns) > 200_000_000:
                check.sample(now, transform_ns, None)
                check.last_issue = "late or missing person odometry"
                return False
        if self._floor is not None:
            floor_ns = Time.from_msg(self._floor[-1].header.stamp).nanoseconds if self._floor else None
            if floor_ns is None or abs(now - floor_ns) > 200_000_000:
                check.sample(now, transform_ns, None)
                check.last_issue = "late or missing floor scan"
                return False
        return check.sample(now, transform_ns, scan_ns)

    def matched(self):
        """(stamp, truth, estimate) at the newest instant both are known, or None."""
        for stamp, truth in reversed(list(self._history)):
            try:
                t = self.buffer.lookup_transform("map", "base_link", stamp).transform
            except TransformException:
                continue
            return stamp, truth, (t.translation.x, t.translation.y, yaw_of(t.rotation))
        return None

    def estimated_xy(self):
        """Latest map pose for replanning, independent of the scoring stream."""
        try:
            pose = self.buffer.lookup_transform("map", "base_link", Time()).transform
        except TransformException:
            return None
        return pose.translation.x, pose.translation.y

    def scan_agreement(self, since_ns=0):
        """(stamp in ns, fit of the newest usable scan at the robot's own estimate, best fit elsewhere).

        Uses only what the real robot has: its lidar, its map and its belief.
        None until a scan at or after ``since_ns`` can be placed on the map.
        """
        for scan in reversed(list(self._scans)):
            stamp = Time.from_msg(scan.header.stamp)
            if stamp.nanoseconds < since_ns:
                return None
            try:
                t = self.buffer.lookup_transform("map", scan.header.frame_id, stamp).transform
            except TransformException:
                continue
            pose = (t.translation.x, t.translation.y, yaw_of(t.rotation))
            scan_args = (scan.ranges, scan.angle_min, scan.angle_increment, pose)
            limits = {"range_min": scan.range_min, "range_max": scan.range_max,
                      "tolerance_m": LocalizationPolicy().tolerance_m}
            return (stamp.nanoseconds, self.scan_map.agreement(*scan_args, **limits),
                    self.scan_map.better_elsewhere(*scan_args, **limits))
        return None

    def scan_agreement_after(self, nanoseconds, timeout_s=60.0):
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            result = self.scan_agreement(nanoseconds)
            if result is not None:
                return result[1:]
            time.sleep(0.05)
        raise RuntimeError("no usable lidar scan: is the simulation still running?")

    def mislead(self, dx, dy, dyaw):
        """Fault injection: tell AMCL, confidently, that the robot is somewhere else."""
        _, (x, y, yaw), _ = self.matched()
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.stamp.to_msg()
        msg.pose.pose.position.x, msg.pose.pose.position.y = x + dx, y + dy
        msg.pose.pose.orientation.z = math.sin((yaw + dyaw) / 2)
        msg.pose.pose.orientation.w = math.cos((yaw + dyaw) / 2)
        msg.pose.covariance[0] = msg.pose.covariance[7] = msg.pose.covariance[35] = 0.01
        self._initial.publish(msg)
        self.matched_after(self.stamp.nanoseconds + 10**9)

    def matched_after(self, nanoseconds, timeout_s=60.0):
        """The first matched pair at or after a simulated time."""
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            pair = self.matched()
            if pair is not None and pair[0].nanoseconds >= nanoseconds:
                return pair
            time.sleep(0.05)
        raise RuntimeError("the pose stream stopped: is the simulation still running?")

def spin_until(node, predicate, deadline):
    while (remaining := deadline - time.monotonic()) > 0:
        if predicate():
            return True
        rclpy.spin_once(node, timeout_sec=min(0.1, remaining))
    return False


def connect(obstacles=None, floor_camera=True, walk=None):
    """A navigator on simulated time, with ground truth and the robot's estimate flowing."""
    deadline = time.monotonic() + 60.0
    navigator = BasicNavigator()
    # This sets the local node parameter synchronously, without a service reply.
    navigator.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    observer = Observer(obstacles, floor_camera, walk)
    try:
        # Discovery in a fresh process can take well over 15 s on a loaded laptop.
        if not spin_until(navigator, lambda: navigator.get_clock().now().nanoseconds > 0, deadline):
            raise RuntimeError("no /clock: is the simulation running?")
        # Not localizer="amcl": that path re-publishes the commander's default
        # (0, 0) initial pose until /amcl_pose arrives, overriding AMCL's own
        # configured start pose (make_nav2_params.py).
        clients = {name: navigator.create_client(GetState, f"{name}/get_state")
                   for name in ("map_server", "bt_navigator")}
        wait_for_active(clients, GetState.Request(), partial(rclpy.spin_until_future_complete, navigator), deadline)
        for client in clients.values():
            navigator.destroy_client(client)
        if not spin_until(navigator, lambda: observer.matched() is not None, deadline):
            raise RuntimeError(f"no pose: truth={observer.truth}, no map -> base_link estimate")
        check = SteadyStart()
        if not spin_until(navigator, lambda: observer.steady(check), time.monotonic() + 30.0):
            raise RuntimeError(f"timed out waiting for steady odom and scans: {check.last_issue}")
    except RuntimeError:
        observer.close()
        navigator.destroy_node()
        raise
    return navigator, observer


def watch_costmap(navigator, monitor):
    def observe(msg):
        if msg.header.frame_id != "map":
            return
        info = msg.info
        origin = info.origin.position
        costs = np.asarray(msg.data).reshape(info.height, info.width)
        monitor.observe(Time.from_msg(msg.header.stamp).nanoseconds, costs,
                        (origin.x, origin.y), info.resolution)

    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
    return navigator.create_subscription(OccupancyGrid, "/global_costmap/costmap", observe, qos)


def send_target(navigator, spin, monitor, goal):
    target = PoseStamped()
    target.header.frame_id = "map"
    stamp = navigator.get_clock().now()
    target.header.stamp = stamp.to_msg()
    target.pose.position.x, target.pose.position.y = goal.xy
    target.pose.orientation.z = math.sin(goal.yaw_rad / 2)
    target.pose.orientation.w = math.cos(goal.yaw_rad / 2)
    request = NavigateToPose.Goal()
    request.pose = target
    monitor.sent(goal, stamp.nanoseconds)
    navigator.goal_handle = send_goal(navigator.nav_to_pose_client, request, spin)
    if not navigator.goal_handle.accepted:
        return False
    navigator.result_future = navigator.goal_handle.get_result_async()
    return True


def drive(navigator, observer, monitor, goal, policy, timeout_s):
    spin = partial(rclpy.spin_until_future_complete, navigator)
    checked, doubt_since = observer.stamp.nanoseconds, None
    collided = lost = False
    if not send_target(navigator, spin, monitor, goal):
        return None, collided, lost
    deadline = time.monotonic() + timeout_s
    if observer.walker is not None:
        observer.walk_armed = True
    if observer.gaps is None:
        observer.reset_gaps()

    def must_stop():
        nonlocal checked, doubt_since, collided, lost
        collided = collided or observer.collided()
        latest = observer.scan_agreement(checked + 1)
        if latest is not None:
            checked, fit, elsewhere = latest
            if localized_globally(fit, elsewhere, policy):
                doubt_since = None
            else:
                doubt_since = checked if doubt_since is None else doubt_since
                lost = lost or checked - doubt_since >= LOST_AFTER_S * 1e9
        return collided or lost or time.monotonic() >= deadline

    while True:
        complete = navigator.isTaskComplete()
        stop = must_stop()
        outcome = navigator.getResult() if complete else None
        failed = outcome == TaskResult.FAILED
        replacement = None
        if not stop and (not complete or failed) and monitor.ready(failed=failed):
            start_xy = observer.estimated_xy()
            if start_xy is not None:
                replacement = monitor.alternative(start_xy, failed=failed)
        if not complete:
            if not stop and replacement is None:
                continue
            await_reply(navigator.goal_handle.cancel_goal_async(), spin, "cancellation")
            await_reply(navigator.result_future, spin, "result after cancellation")
            # The goal may have succeeded while the cancellation was in flight.
            navigator.isTaskComplete()
            outcome = navigator.getResult()
        if (replacement is None or outcome not in (TaskResult.CANCELED, TaskResult.FAILED)
                or must_stop()):
            return outcome, collided, lost
        if not send_target(navigator, spin, monitor, replacement):
            return None, collided, lost


def trip(navigator, observer, centre, *, surface=None, item="item", radius=0.20, standoff=None,
         timeout_s=600.0, change_goal=True):
    """Drive to one search area; return the scored report as a dict."""
    centre = (float(centre[0]), float(centre[1]))
    area = {"item_id": item, "centre_xy": centre, "radius_m": radius,
            "surface_name": surface, "age_seconds": 0.0, "surface_assumed": False}
    base = {"item": item, "surface": surface, "centre": list(centre), "goals": [], "goal_changes": 0}
    if observer.gaps is not None:
        observer.reset_gaps()
    policy = LocalizationPolicy()
    fit, elsewhere = observer.scan_agreement_after(observer.stamp.nanoseconds)
    if not localized_globally(fit, elsewhere, policy):
        # A robot that does not know where it is must not start driving.
        if observer.gaps is not None:
            base.update(observer.finish_gaps())
        return {**base, "status": "lost", "moved": False, "correct": False,
                "scan_agreement": round(fit.fraction, 3), "best_elsewhere": round(elsewhere.fraction, 3),
                "reason": "the lidar does not fit the map here, or fits clearly better elsewhere"}
    policy_for_goal = StandoffPolicy(min_standoff_m=standoff) if standoff else StandoffPolicy()
    planned = Mission(load_room(), MissionConfig(standoff=policy_for_goal)).plan(area, observer.matched()[2][:2], with_path=False)
    if not isinstance(planned, tuple):
        if observer.gaps is not None:
            base.update(observer.finish_gaps())
        return {**base, "status": "refused", "correct": False, "reason": planned.reason}
    goal, _, grid = planned
    monitor = GoalChange(grid, centre, radius, policy_for_goal)

    started, start_truth = observer.stamp, observer.truth
    path_before = observer.path_length
    if observer.gaps is not None and observer.collided():
        return {**base, "status": "collided", "correct": False, "moved": False, **observer.finish_gaps()}
    subscription = watch_costmap(navigator, monitor) if change_goal else None
    try:
        outcome, collided, lost = drive(navigator, observer, monitor, goal, policy, timeout_s)
    finally:
        if subscription is not None:
            navigator.destroy_subscription(subscription)
    goal = monitor.goals[-1]
    base["goals"] = [[round(v, 3) for v in (*g.xy, g.yaw_rad)] for g in monitor.goals]
    base["goal_changes"] = len(monitor.goals) - 1
    base["goal"] = base["goals"][-1]
    if outcome is None:
        if observer.gaps is not None:
            return {**base, "status": "collided" if observer.collided() else "rejected",
                    "correct": False, **observer.finish_gaps()}
        return {**base, "status": "rejected", "correct": False}
    # Nav2 declares arrival while still rolling: note that instant, then score
    # the pose the robot settles in one simulated second later.
    finished = observer.stamp
    _, at_arrival, believed = observer.matched_after(finished.nanoseconds)
    settled = observer.matched_after(finished.nanoseconds + 10**9)
    duration = (finished - started).nanoseconds / 1e9
    path_length = observer.path_length - path_before
    _, (tx, ty, tyaw), (ex, ey, eyaw) = settled
    if not lost:
        fit, elsewhere = observer.scan_agreement_after(settled[0].nanoseconds)
    distance_to_item, bearing_error = item_error((tx, ty, tyaw), centre)
    near = near_item(distance_to_item, bearing_error)
    status = {TaskResult.SUCCEEDED: "arrived", TaskResult.CANCELED: "cancelled",
              TaskResult.FAILED: "failed"}.get(outcome, str(outcome))
    # Nav2 succeeds on the robot's own estimate. If the lidar does not fit the map
    # there, the robot is lost and must not say "around here".
    nav2_status = status
    gaps = observer.finish_gaps(settled[0])
    if collided or (observer.gaps is not None and observer.collided()):
        status = "collided"
    elif lost or (status == "arrived" and not localized_globally(fit, elsewhere, policy)):
        status = "lost"
    return {
        **base,
        "status": status,
        "nav2_status": nav2_status,
        **gaps,
        "scan_agreement": round(fit.fraction, 3),
        "best_elsewhere": round(elsewhere.fraction, 3),
        "near_item": near,
        "correct": status == "arrived" and near,
        "sim_duration_s": round(duration, 2),
        "path_length_m": round(path_length, 3),
        "start_truth": [round(v, 3) for v in start_truth],
        "end_truth": [tx, ty, tyaw] if observer.gaps is not None else [round(tx, 3), round(ty, 3), round(tyaw, 3)],
        "end_estimate": [round(ex, 3), round(ey, 3), round(eyaw, 3)],
        "arrival_localization_error_m": round(math.dist(at_arrival[:2], believed[:2]), 3),
        "rolled_after_arrival_m": round(math.dist(at_arrival[:2], (tx, ty)), 3),
        "goal_position_error_m": round(math.dist((tx, ty), goal.xy), 3),
        "goal_heading_error_deg": round(angle_deg(tyaw - goal.yaw_rad), 2),
        "localization_error_m": round(math.dist((tx, ty), (ex, ey)), 3),
        "localization_heading_error_deg": round(angle_deg(tyaw - eyaw), 2),
        "distance_to_item_m": round(distance_to_item, 3),
        "bearing_to_item_error_deg": round(bearing_error, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--centre", nargs=2, type=float, metavar=("X", "Y"))
    target.add_argument("--route", help="JSON list of {centre, surface, item} stops, driven in order")
    parser.add_argument("--radius", type=float, default=0.20)
    parser.add_argument("--standoff", type=float, help="stop at least this far from the centre (large floor items)")
    parser.add_argument("--surface", default=None)
    parser.add_argument("--item", default="item")
    parser.add_argument("--repeat", type=int, default=1, help="drive the route this many times")
    parser.add_argument("--timeout", type=float, default=600.0, help="wall-clock seconds per trip")
    parser.add_argument("--mislead", nargs=3, type=float, metavar=("DX", "DY", "DYAW_DEG"),
                        help="fault test: shift the robot's belief by this much before every trip")
    parser.add_argument("--json", help="also write all reports to this file")
    parser.add_argument("--started", type=Path, help="mark the start of the first trip for the benchmark")
    parser.add_argument("--camera", choices=("on", "off"), default="on")
    parser.add_argument("--change-goal", choices=("on", "off"), default="on")
    parser.add_argument("--walk", type=Path, help="walking-person scenario from benchmark_drives.py prepare")
    parser.add_argument("--obstacles", help="JSON list of floor meshes and room outlines with world XY samples, for scoring only")
    args = parser.parse_args()
    if args.walk and not args.obstacles:
        parser.error("--walk requires --obstacles for the person's outline")
    if args.route:
        with open(args.route) as stream:
            stops = json.load(stream) * args.repeat
    else:
        stops = [{"centre": args.centre, "surface": args.surface, "item": args.item}]

    rclpy.init()
    navigator = observer = None
    reports = []
    try:
        obstacles = None
        if args.obstacles:
            with open(args.obstacles) as stream:
                obstacles = json.load(stream)
        walk = json.loads(args.walk.read_text(encoding="utf-8")) if args.walk else None
        navigator, observer = connect(obstacles, args.camera == "on", walk)
        for stop in stops:
            if args.started and not reports:
                args.started.touch()
            if args.mislead:
                dx, dy, dyaw = args.mislead
                observer.mislead(dx, dy, math.radians(dyaw))
            report = trip(navigator, observer, stop["centre"], surface=stop.get("surface"),
                          item=stop.get("item", "item"), radius=args.radius,
                          standoff=stop.get("standoff", args.standoff) if args.obstacles else args.standoff,
                          timeout_s=args.timeout, change_goal=args.change_goal == "on")
            reports.append(report)
            print(json.dumps(report), flush=True)
    except RuntimeError as error:
        print(json.dumps({"status": "error", "reason": str(error)}), flush=True)
        return 2
    finally:
        if args.json:
            with open(args.json, "w") as stream:
                json.dump(reports, stream, indent=2)
        if observer is not None:
            observer.close()
        if navigator is not None:
            navigator.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if reports and all(r["correct"] for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
