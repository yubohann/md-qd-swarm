#!/usr/bin/env bash
# Runs only inside the disposable ROS Noetic compatibility container.
set -euo pipefail

exec > /out/build.log 2>&1
export DEBIAN_FRONTEND=noninteractive

# The base ROS Noetic image carries the same ROS signing key with an expired
# self-signature. The verified current key is mounted at /out for this run.
install -m 0644 /out/ros-archive-keyring.gpg /usr/share/keyrings/ros1-latest-archive-keyring.gpg
apt-get update
apt-get install -y --no-install-recommends \
  build-essential \
  cmake \
  python3-catkin-tools \
  python3-dev \
  python3-numpy \
  pybind11-dev \
  libpcl-dev \
  liboctomap-dev \
  ros-noetic-octomap \
  ros-noetic-octomap-msgs \
  ros-noetic-pcl-ros \
  ros-noetic-cv-bridge \
  python3-opencv \
  python3-skimage

# The upstream planning CMake probe invokes `python`; the container exposes Python 3 only.
ln -sf /usr/bin/python3 /usr/local/bin/python
mkdir -p /tmp/roam_ssmi_ws/src
cp -a /upstream/ROAM-Mapping /tmp/roam_ssmi_ws/src/ROAM-Mapping
cp -a /upstream/ROAM-Planning /tmp/roam_ssmi_ws/src/ROAM-Planning
cp -a /ssmi/SSMI-Mapping /tmp/roam_ssmi_ws/src/SSMI-Mapping

# This SSMI source snapshot omits the dependency from its semantic_octomap
# library to the package's generated ROS message headers. The one-line
# build-order patch is applied only to the disposable copy and retained.
python3 - <<'PY'
from pathlib import Path

path = Path("/tmp/roam_ssmi_ws/src/SSMI-Mapping/CMakeLists.txt")
text = path.read_text(encoding="utf-8")
needle = "target_link_libraries(semantic_octomap ${LINK_LIBS})"
replacement = "add_dependencies(semantic_octomap semantic_octomap_generate_messages_cpp)\n\n" + needle
if needle not in text:
    raise SystemExit("expected semantic_octomap link declaration is absent")
path.write_text(text.replace(needle, replacement, 1), encoding="utf-8")
PY
diff -u /ssmi/SSMI-Mapping/CMakeLists.txt \
  /tmp/roam_ssmi_ws/src/SSMI-Mapping/CMakeLists.txt \
  > /out/ssmi-build-order.patch || true
test -s /out/ssmi-build-order.patch

# The upstream pybind11 gitlink is absent from the source checkout. Supply distro headers only
# in this disposable workspace, as done in the prior ROAM-Planning compatibility check.
rm -rf /tmp/roam_ssmi_ws/src/ROAM-Planning/deps/pybind11
mkdir -p /tmp/roam_ssmi_ws/src/ROAM-Planning/deps/pybind11
cp -a /usr/include/pybind11 /tmp/roam_ssmi_ws/src/ROAM-Planning/deps/pybind11/include

source /opt/ros/noetic/setup.bash
cd /tmp/roam_ssmi_ws
catkin_make -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=/usr/bin/python3 -j4
source /tmp/roam_ssmi_ws/devel/setup.bash

rospack find semantic_octomap > /out/rospack-semantic-octomap.txt
rospack find roam_mapping > /out/rospack-roam-mapping.txt
rospack find roam_planning > /out/rospack-roam-planning.txt
python3 - <<'PY'
import sys

import numpy as np

sys.path.insert(0, "/tmp/roam_ssmi_ws/devel/lib/python2.7/dist-packages")
import _exploration_cpp

angles = _exploration_cpp.c_get_astar_angles()
assert len(angles) == 8, angles
success, path = _exploration_cpp.c_astar(
    np.array([0, 0], dtype=np.int32),
    np.array([4, 4], dtype=np.int32),
    np.zeros((5, 5), dtype=np.uint8),
    np.array([1], dtype=np.uint8),
    0.0,
    1.0,
    1,
    True,
)
assert success, path
assert path[-1].tolist() == [4, 4], path
print({"astar_angle_count": len(angles), "path_points": len(path), "last": path[-1].tolist()})
PY

roscore > /out/roscore.log 2>&1 &
sleep 3
rosrun roam_mapping semantic_octomap_multi _agent_name:=compat_uav \
  > /out/semantic_octomap_multi.log 2>&1 &
sleep 3
rosnode list > /out/rosnode-list.txt
rostopic list > /out/rostopic-list.txt
grep -qx /octomap_multi /out/rosnode-list.txt
grep -qx /octomap_full /out/rostopic-list.txt
printf 'PASS\n' > /out/status.txt
