#!/usr/bin/env bash
# Generate the world, map and Nav2 parameters, then launch the simulation.
#   bash Project-Alzheimer-rover/sim/run_sim.sh [gui:=true] [guard:=true|false] [yield:=true|false]
#       [floor_camera:=true|false] [walk:=true|false] [x:=3.2 y:=2.4 yaw:=0.0]
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
set -u

# WSL2: render through the Windows GPU (Direct3D 12) instead of Mesa's CPU
# renderer, which otherwise starves Nav2 of CPU while Gazebo draws.
if [ -e /dev/dxg ]; then
  # If that is slow (real-time factor far below 1), try GALLIUM_DRIVER=llvmpipe.
  export GALLIUM_DRIVER="${GALLIUM_DRIVER:-d3d12}"
fi

x=3.2; y=2.4; yaw=0.0; floor_camera=true
for arg in "$@"; do
  case "$arg" in
    x:=*) x="${arg#x:=}" ;;
    y:=*) y="${arg#y:=}" ;;
    yaw:=*) yaw="${arg#yaw:=}" ;;
    floor_camera:=*) floor_camera="${arg#floor_camera:=}" ;;
  esac
done

python3 "$HERE/generate_world.py" --out "$HERE/build"
python3 "$HERE/make_nav2_params.py" "$HERE/build/nav2_params.yaml" --start "$x" "$y" "$yaw" \
  --floor-camera "$floor_camera"
# SIM_WORLD picks another world under build/, e.g. big/demo.sdf (demo_world.py).
export SIM_WORLD="${SIM_WORLD:-room.sdf}"
exec ros2 launch "$HERE/recall_sim.launch.py" "$@"
