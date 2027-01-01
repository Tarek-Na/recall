"""Gazebo Harmonic + Nav2 + rosbridge for the simulated MentorPi in the Recall room.

Start it with run_sim.sh, which first generates the world, map and Nav2
parameters into sim/build/. Launch arguments: gui (default false), x, y, yaw, guard (default true).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")


def generate_launch_description():
    gui, x, y, yaw = (LaunchConfiguration(n) for n in ("gui", "x", "y", "yaw"))
    world = os.path.join(BUILD, os.environ.get("SIM_WORLD", "room.sdf"))
    cameras = [] if world.endswith("room.sdf") else [
        "/cameras/trigger@std_msgs/msg/Bool]gz.msgs.Boolean",
        *(f"/cam_{c}/image@sensor_msgs/msg/Image[gz.msgs.Image" for c in ("sw", "ne", "se", "nw"))]
    gz_launch = os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")
    nav2_launch = os.path.join(get_package_share_directory("nav2_bringup"), "launch", "bringup_launch.py")

    gazebo_headless = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gz_launch),
        launch_arguments={"gz_args": f"-r -s --headless-rendering {world}"}.items(),
        condition=UnlessCondition(gui))
    gazebo_gui = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gz_launch),
        launch_arguments={"gz_args": f"-r {world}"}.items(),
        condition=IfCondition(gui))

    spawn = Node(package="ros_gz_sim", executable="create", output="screen", arguments=[
        "-world", "recall_room", "-name", "mentorpi",
        "-file", os.path.join(HERE, "models", "mentorpi", "model.sdf"),
        "-x", x, "-y", y, "-z", "0.0", "-Y", yaw])

    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen", arguments=[
        "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        "/cmd_vel_safe@geometry_msgs/msg/Twist]gz.msgs.Twist",
        "/odom_exact@nav_msgs/msg/Odometry[gz.msgs.Odometry",
        "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
        "/model/mentorpi/pose@geometry_msgs/msg/Pose[gz.msgs.Pose",
        *cameras,
    ], remappings=[("/model/mentorpi/pose", "/ground_truth/pose")],
        parameters=[{"use_sim_time": True}])

    # Publishes /odom and odom -> base_link; nothing on the robot reads /odom_exact.
    drift = ExecuteProcess(cmd=["python3", os.path.join(HERE, "drifting_odom.py"), "--ros-args",
                                "-p", "use_sim_time:=true", "-p", ["seed:=", LaunchConfiguration("seed")]],
                           output="screen")

    # Between Nav2 and the wheels: check clearance and halt on command silence.
    watchdog = ExecuteProcess(cmd=["python3", os.path.join(HERE, "cmd_watchdog.py"), "--ros-args",
                                   "-p", "use_sim_time:=true", "-p", ["guard:=", LaunchConfiguration("guard")]],
                              output="screen")

    laser_tf = Node(package="tf2_ros", executable="static_transform_publisher", arguments=[
        "--x", "0", "--y", "0", "--z", "0.12", "--frame-id", "base_link", "--child-frame-id", "laser"],
        parameters=[{"use_sim_time": True}])

    params = os.path.join(BUILD, "nav2_params.yaml")
    # The furniture keepout mask (room_map), served apart from the localization map.
    keepout = [
        Node(package="nav2_map_server", executable="map_server", name="filter_mask_server",
             output="screen", parameters=[params]),
        Node(package="nav2_map_server", executable="costmap_filter_info_server",
             name="costmap_filter_info_server", output="screen", parameters=[params]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
             name="lifecycle_manager_costmap_filters", output="screen",
             parameters=[{"use_sim_time": True, "autostart": True, "bond_timeout": 20.0,
                          "node_names": ["filter_mask_server", "costmap_filter_info_server"]}]),
    ]

    # AMCL and the planner use what the lidar can see (room_scan_map).
    # Lifecycle bonds use wall-clock time; when the simulation briefly falls
    # behind real time the default 4 s timeout shut the stack down mid-trip.
    # nav2_bringup gives its lifecycle managers no params file, so the longer
    # timeout is set as a launch-wide parameter scoped to this include.
    nav2_include = IncludeLaunchDescription(PythonLaunchDescriptionSource(nav2_launch), launch_arguments={
        "map": os.path.join(BUILD, "room_scan_map.yaml"),
        "params_file": params,
        "use_sim_time": "True",
        "autostart": "True",
    }.items())
    nav2 = GroupAction([SetParameter(name="bond_timeout", value=20.0), nav2_include])

    rosbridge = Node(package="rosbridge_server", executable="rosbridge_websocket", output="screen",
                     parameters=[{"port": 9090, "use_sim_time": True}])
    # rosapi answers rosbridge's topic, service and type queries; the MCP
    # server's discovery tools need it.
    rosapi = Node(package="rosapi", executable="rosapi_node", output="screen",
                  parameters=[{"use_sim_time": True}])

    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("guard", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("x", default_value="3.2"),
        DeclareLaunchArgument("y", default_value="2.4"),
        DeclareLaunchArgument("yaw", default_value="0.0"),
        DeclareLaunchArgument("seed", default_value="0", description="odometry slip random seed"),
        gazebo_headless, gazebo_gui, bridge, drift, watchdog, laser_tf, rosbridge, rosapi,
        TimerAction(period=3.0, actions=[spawn]),
        TimerAction(period=5.0, actions=keepout),
        TimerAction(period=6.0, actions=[nav2]),
    ])
