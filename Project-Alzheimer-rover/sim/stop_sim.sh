#!/usr/bin/env bash
# Stop every process started by run_sim.sh, plus any Gazebo viewer or trip.
# Gazebo's server can outlive its launch file, so anything left after a
# polite TERM is killed.
patterns=("gz sim" component_container parameter_bridge rosbridge_websocket rosapi_node
          map_server costmap_filter_info_server lifecycle_manager
          static_transform_publisher recall_trip.py drifting_odom.py cmd_watchdog.py "ros2 launch")

others() {  # matching PIDs other than this script and its parent shell
  pgrep -f -- "$1" | grep -vxE "$$|$PPID" || true
}

for signal in TERM KILL; do
  for pattern in "${patterns[@]}"; do
    for pid in $(others "$pattern"); do kill -s "$signal" "$pid" 2>/dev/null || true; done
  done
  sleep 3
done

left=""
for pattern in "${patterns[@]}"; do left+="$(others "$pattern")"; done
if [ -n "$left" ]; then echo "still running: $left"; exit 1; fi
echo "stopped"
