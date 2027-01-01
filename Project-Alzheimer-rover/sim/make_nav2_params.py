"""Write Nav2 parameters for the simulated MentorPi from the installed defaults.

Starts from nav2_bringup's own nav2_params.yaml for the installed ROS 2
release, so every server it launches has the parameters that release expects,
then overrides only what is specific to this robot. Runs inside ROS (WSL).

    python3 make_nav2_params.py OUT.yaml [--start X Y YAW]
"""
import argparse
import math
import os

import yaml

# Same limits as the kinematic simulator (rover/mission.py, rover/world.py),
# so results from the two simulators are comparable.
MAX_SPEED_MPS = 0.2
MAX_YAW_RATE_RPS = 1.0
ROBOT_RADIUS_M = 0.14


def default_params():
    share = os.path.join(os.environ.get("AMENT_PREFIX_PATH", "/opt/ros/jazzy").split(":")[-1],
                         "share", "nav2_bringup", "params", "nav2_params.yaml")
    if not os.path.exists(share):
        share = "/opt/ros/jazzy/share/nav2_bringup/params/nav2_params.yaml"
    with open(share) as stream:
        return yaml.safe_load(stream)


def node(params, name):
    return params.setdefault(name, {}).setdefault("ros__parameters", {})


def configure(params, start, floor_camera=True):
    x, y, yaw = start
    for name, values in params.items():
        if isinstance(values, dict) and "ros__parameters" in values:
            values["ros__parameters"]["use_sim_time"] = True

    amcl = node(params, "amcl")
    amcl.update({
        "robot_model_type": "nav2_amcl::OmniMotionModel",
        "base_frame_id": "base_link",
        "odom_frame_id": "odom",
        "global_frame_id": "map",
        "scan_topic": "scan",
        "laser_max_range": 12.0,
        "laser_min_range": 0.1,
        # The defaults correct every 25 cm, assume a 20 cm lidar error and treat
        # half of all beams as random. Same four-stop route, one lap each:
        # frequent updates alone left 8-21 cm of error; weighting the lidar as
        # below left 5-8 cm.
        "update_min_d": 0.05,
        "update_min_a": 0.05,
        "sigma_hit": 0.1,
        "z_hit": 0.95,
        "z_rand": 0.05,
        "z_max": 0.0,
        "z_short": 0.0,
        "alpha1": 0.1,
        "alpha2": 0.1,
        "alpha3": 0.1,
        "alpha4": 0.1,
        "alpha5": 0.1,
        "max_beams": 120,
        "set_initial_pose": True,
        "initial_pose": {"x": float(x), "y": float(y), "z": 0.0, "yaw": float(yaw)},
    })

    controller = node(params, "controller_server")
    # 10 Hz with fewer samples: the laptop missed the default 20 Hz with 1331 samples per cycle.
    controller["controller_frequency"] = 10.0
    follow = controller.setdefault("FollowPath", {})
    if follow.get("plugin", "").startswith("nav2_mppi_controller"):
        # MPPI refuses a control period longer than its model step, and its
        # default 2000-sample batch is too heavy for a laptop CPU at 10 Hz.
        follow.update({"motion_model": "Omni", "vx_max": MAX_SPEED_MPS, "vx_min": -MAX_SPEED_MPS,
                       "vy_max": MAX_SPEED_MPS, "wz_max": MAX_YAW_RATE_RPS,
                       "model_dt": 1.0 / controller["controller_frequency"], "batch_size": 1000})
        if floor_camera:
            # The camera only sees ahead: face the way it drives, never sideways. Creeping
            # back a little corrects an overshoot, over floor the robot has just left.
            follow.update({"motion_model": "DiffDrive", "vx_min": -0.05, "vy_max": 0.0})
            # Turn on the spot toward the path first, and to the goal heading at the end.
            follow.update({"primary_controller": follow["plugin"],
                           "plugin": "nav2_rotation_shim_controller::RotationShimController",
                           "angular_dist_threshold": 0.6, "angular_disengage_threshold": 0.3,
                           "forward_sampling_distance": 0.3, "rotate_to_heading_angular_vel": 0.8,
                           "max_angular_accel": 3.0, "simulate_ahead_time": 1.0,
                           "rotate_to_goal_heading": True})
    else:
        follow.update({
            "plugin": "dwb_core::DWBLocalPlanner",
            "min_vel_x": -MAX_SPEED_MPS, "max_vel_x": MAX_SPEED_MPS,
            "min_vel_y": -MAX_SPEED_MPS, "max_vel_y": MAX_SPEED_MPS,
            "max_speed_xy": MAX_SPEED_MPS, "min_speed_xy": 0.0,
            "max_vel_theta": MAX_YAW_RATE_RPS, "min_speed_theta": 0.0,
            "vx_samples": 6, "vy_samples": 6, "vtheta_samples": 12,
            "acc_lim_y": 2.5, "decel_lim_y": -2.5,
        })
    for checker in ("general_goal_checker", "goal_checker"):
        if checker in controller:
            controller[checker].update({
                # Without sideways motion the last few centimetres cannot be corrected.
                "xy_goal_tolerance": 0.10 if floor_camera else 0.05, "yaw_goal_tolerance": 0.1})

    for costmap in ("local_costmap", "global_costmap"):
        section = params.setdefault(costmap, {}).setdefault(costmap, {}).setdefault("ros__parameters", {})
        section.update({"robot_base_frame": "base_link", "robot_radius": ROBOT_RADIUS_M,
                        "use_sim_time": True})
        section.pop("footprint", None)
        inflation = section.setdefault("inflation_layer", {})
        # Give the planner room for localization error before the lidar guard has to brake.
        inflation["inflation_radius"] = 0.35
        if floor_camera:
            # Keep the two sources independent and inflate their combined costs.
            plugins = section.setdefault("plugins", ["static_layer", "obstacle_layer", "inflation_layer"])
            plugins.insert(plugins.index("inflation_layer"), "floor_layer")
            section["floor_layer"] = {
                "plugin": "nav2_costmap_2d::ObstacleLayer",
                "observation_sources": "floor",
                "floor": {
                    "topic": "/floor_scan", "data_type": "LaserScan",
                    "marking": True, "clearing": True, "inf_is_valid": True,
                    # The scan lies on the floor; the default height limit of 0 could drop it.
                    "min_obstacle_height": -0.1, "max_obstacle_height": 2.0,
                    "obstacle_max_range": 5.9, "raytrace_max_range": 6.0,
                },
            }
        # Furniture is no-go even where the lidar sees only legs (the rover
        # project's rule): a keepout mask, separate from the localization map.
        section["filters"] = ["keepout_filter"]
        section["keepout_filter"] = {"plugin": "nav2_costmap_2d::KeepoutFilter", "enabled": True,
                                     "filter_info_topic": "/costmap_filter_info"}

    params["filter_mask_server"] = {"ros__parameters": {
        "use_sim_time": True, "frame_id": "map", "topic_name": "/keepout_filter_mask",
        "yaml_filename": os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "room_map.yaml")}}
    params["costmap_filter_info_server"] = {"ros__parameters": {
        "use_sim_time": True, "type": 0, "filter_info_topic": "/costmap_filter_info",
        "mask_topic": "/keepout_filter_mask", "base": 0.0, "multiplier": 1.0}}

    smoother = node(params, "velocity_smoother")
    # The default smoother allows no lateral acceleration (a differential
    # drive), which silently removes the mecanum robot's sideways motion.
    smoother.update({"max_velocity": [MAX_SPEED_MPS, MAX_SPEED_MPS, MAX_YAW_RATE_RPS],
                     "min_velocity": [-MAX_SPEED_MPS, -MAX_SPEED_MPS, -MAX_YAW_RATE_RPS],
                     "max_accel": [1.0, 1.0, 2.0],
                     "max_decel": [-1.0, -1.0, -2.0]})

    for name in ("bt_navigator", "behavior_server", "collision_monitor", "docking_server"):
        section = node(params, name)
        for key in ("robot_base_frame", "base_frame_id", "base_frame"):
            if key in section:
                section[key] = "base_link"
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("--floor-camera", choices=("true", "false"), default="true")
    parser.add_argument("--start", nargs=3, type=float, default=(3.2, 2.4, 0.0), metavar=("X", "Y", "YAW"))
    args = parser.parse_args()
    if not all(math.isfinite(v) for v in args.start):
        parser.error("start pose must be finite")
    with open(args.out, "w") as stream:
        yaml.safe_dump(configure(default_params(), args.start, args.floor_camera == "true"), stream, sort_keys=False)
    print(args.out)


if __name__ == "__main__":
    main()
