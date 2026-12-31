#!/usr/bin/env bash
# Start Gazebo with the ceiling cameras (no robot, no Nav2), photograph every
# planned phone placement, and shut down. Run camera_world.py first.
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
[ -e /dev/dxg ] && export GALLIUM_DRIVER=d3d12

pids=()
cleanup() { kill "${pids[@]}" 2>/dev/null || true; sleep 1; kill -9 "${pids[@]}" 2>/dev/null || true; pkill -9 -f "cameras/cameras.sdf" || true; }
trap cleanup EXIT

cd "$HERE/build/cameras"
rm -f images/*.png
gz sim -r -s --headless-rendering "$HERE/build/cameras/cameras.sdf" > /tmp/cameras_gz.log 2>&1 & pids+=($!)
ros2 run ros_gz_bridge parameter_bridge \
  /cameras/trigger@std_msgs/msg/Bool]gz.msgs.Boolean \
  /cam_sw/image@sensor_msgs/msg/Image[gz.msgs.Image \
  /cam_se/image@sensor_msgs/msg/Image[gz.msgs.Image \
  /cam_ne/image@sensor_msgs/msg/Image[gz.msgs.Image \
  /cam_nw/image@sensor_msgs/msg/Image[gz.msgs.Image \
  /world/recall_room/set_pose@ros_gz_interfaces/srv/SetEntityPose \
  > /tmp/cameras_bridge.log 2>&1 & pids+=($!)
python3 "$HERE/capture_cameras.py"
