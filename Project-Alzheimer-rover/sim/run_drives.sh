#!/usr/bin/env bash
# Drive every prepared room in a fresh simulation. Exit 2 if a room failed to run.
#   bash run_drives.sh [folder under build/]
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source /opt/ros/jazzy/setup.bash
exec python3 benchmark_drives.py run --scene "${1:-newrooms}"
