#!/usr/bin/env bash
# Install the rover simulation stack on Ubuntu 24.04 (WSL2 or native).
# ROS 2 Jazzy + Gazebo Harmonic (via ros_gz) + Nav2 + rosbridge for MCP access.
# Run as root:  wsl -d Ubuntu -u root -- bash Project-Alzheimer-rover/sim/install_wsl.sh
set -euo pipefail

. /etc/os-release
if [ "${VERSION_CODENAME}" != "noble" ]; then
  echo "Expected Ubuntu 24.04 (noble), found ${VERSION_CODENAME}" >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y software-properties-common curl locales
locale-gen en_US.UTF-8
add-apt-repository -y universe

if ! dpkg -s ros2-apt-source >/dev/null 2>&1; then
  version=$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
            | grep -F '"tag_name"' | awk -F'"' '{print $4}')
  curl -fsSL -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${version}/ros2-apt-source_${version}.noble_all.deb"
  dpkg -i /tmp/ros2-apt-source.deb
fi

apt-get update
apt-get install -y \
  ros-jazzy-ros-base \
  ros-jazzy-ros-gz \
  ros-jazzy-navigation2 \
  ros-jazzy-nav2-bringup \
  ros-jazzy-rosbridge-server \
  ros-jazzy-robot-state-publisher \
  ros-jazzy-xacro \
  ros-jazzy-tf-transformations \
  python3-colcon-common-extensions \
  python3-pip

# WSL already follows the Windows clock. If that differs from internet time,
# timesyncd fights it and the clock jumps back and forth (30 s, every few
# seconds, on the development laptop), which stalls Nav2 and ROS discovery.
if grep -qi microsoft /proc/version; then
  systemctl disable --now systemd-timesyncd 2>/dev/null || true
fi

echo "Installed. Add 'source /opt/ros/jazzy/setup.bash' to your shell."
