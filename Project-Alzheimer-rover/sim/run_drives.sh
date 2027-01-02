#!/usr/bin/env bash
# Drive each prepared trip in a fresh simulation. Exit 2 if a trip failed to run.
#   bash run_drives.sh [folder under build/] [--guard on|off] [--camera on|off] [--walk on|off] [--yield on|off]
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source /opt/ros/jazzy/setup.bash
scene=newrooms
if [[ $# -gt 0 && $1 != --* ]]; then
  scene="$1"
  shift
fi
exec python3 benchmark_drives.py run --scene "$scene" "$@"
