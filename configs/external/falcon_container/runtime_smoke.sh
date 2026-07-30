#!/usr/bin/env bash
set -euo pipefail

source /opt/ros/noetic/setup.bash
source /workspace/devel/setup.bash

map_name="${1:-power_plant}"
artifact_dir="${2:-/evidence}"
mkdir -p "${artifact_dir}"

launch_log="${artifact_dir}/roslaunch.log"
roslaunch exploration_manager exploration.launch map_name:="${map_name}" >"${launch_log}" 2>&1 &
launch_pid=$!

cleanup() {
  kill -INT "${launch_pid}" 2>/dev/null || true
  wait "${launch_pid}" 2>/dev/null || true
}
trap cleanup EXIT

ready=0
for _ in $(seq 1 45); do
  if rosnode list >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done

if [[ "${ready}" -ne 1 ]]; then
  echo "ROS master did not become ready" >&2
  exit 20
fi

sleep 15
rosnode list | sort >"${artifact_dir}/nodes.txt"
rostopic list | sort >"${artifact_dir}/topics.txt"
rostopic info /uav_simulator/depth_image >"${artifact_dir}/depth-topic.txt" 2>&1 || true
rostopic info /uav_simulator/odometry >"${artifact_dir}/odometry-topic.txt" 2>&1 || true
rostopic info /planning/pos_cmd >"${artifact_dir}/position-command-topic.txt" 2>&1 || true

timeout 20 rostopic echo -n 1 /uav_simulator/depth_image/header \
  >"${artifact_dir}/depth-sample.txt" 2>&1 || true
timeout 20 rostopic echo -n 1 /uav_simulator/odometry/pose/pose/position \
  >"${artifact_dir}/odometry-sample.txt" 2>&1 || true
timeout 20 rostopic echo -n 1 /planning/pos_cmd/position \
  >"${artifact_dir}/position-command-sample.txt" 2>&1 || true

sleep 10
rosnode list | sort >"${artifact_dir}/nodes-final.txt"
rostopic list | sort >"${artifact_dir}/topics-final.txt"

status=0
for node in /exploration_node /map_render_node /poscmd_2_odom /traj_server; do
  if ! grep -Fxq "${node}" "${artifact_dir}/nodes-final.txt"; then
    echo "missing required node: ${node}" >&2
    status=30
  fi
done

for sample in depth-sample.txt odometry-sample.txt position-command-sample.txt; do
  if [[ ! -s "${artifact_dir}/${sample}" ]]; then
    echo "missing required sample: ${sample}" >&2
    status=31
  fi
done

if grep -q "process has died" "${launch_log}"; then
  echo "a ROS process died during runtime smoke" >&2
  status=32
fi

exit "${status}"
