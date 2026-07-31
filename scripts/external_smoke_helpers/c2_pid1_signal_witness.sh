#!/usr/bin/env bash
# Diagnostic-only PID 1 wrapper. It records termination delivered to the
# container before forwarding it to the unchanged C2 roslaunch child.
set -u

evidence_dir="${C2_SIGNAL_WITNESS_DIR:-/evidence}"
log_file="${evidence_dir}/pid1-signal-witness.log"
child_pid=""

record() {
  printf '%s pid=%s ppid=%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)" "$$" "$PPID" "$*" >> "$log_file"
}

forward_signal() {
  local signal_name="$1"
  record "PID1_RECEIVED_${signal_name}"
  if [[ -n "$child_pid" ]] && kill -0 "$child_pid" 2>/dev/null; then
    kill -"$signal_name" "$child_pid" 2>/dev/null || true
    record "FORWARDED_${signal_name}_TO_ROSLAUNCH pid=${child_pid}"
  fi
}

trap 'forward_signal TERM' TERM
trap 'forward_signal INT' INT
trap 'forward_signal HUP' HUP

record "PID1_STARTED args=$*"
# ROS Noetic's setup script reads ROS_MASTER_URI before defining it.  Keep
# nounset disabled while sourcing the upstream environment, then restore it
# for the diagnostic wrapper itself.
set +u
source /opt/ros/noetic/setup.bash
source /workspace/devel/setup.bash
set -u
roslaunch /qualification/c2_native.launch "$@" &
child_pid="$!"
record "ROSLAUNCH_STARTED pid=${child_pid}"

wait "$child_pid"
status="$?"
record "ROSLAUNCH_EXIT status=${status}"
exit "$status"
