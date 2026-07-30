#!/usr/bin/env bash
set -euo pipefail

source /opt/ros/noetic/setup.bash
cd /workspace
catkin_make -j8 -l8
