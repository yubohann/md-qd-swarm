ARG BASE_IMAGE=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/library/ros:noetic-ros-base-focal
FROM ${BASE_IMAGE}

COPY ros.key /tmp/ros.key

RUN set -eux; \
    ROS_KEY_FINGERPRINT="$(gpg --show-keys --with-colons /tmp/ros.key | awk -F: '$1 == "fpr" { print $10; exit }')"; \
    test "${ROS_KEY_FINGERPRINT}" = "C1CF6E31E6BADE8868B172B4F42ED6FBAB17C654"; \
    sed -i 's@http://archive.ubuntu.com/ubuntu@https://mirrors.tuna.tsinghua.edu.cn/ubuntu@' /etc/apt/sources.list; \
    sed -i 's@http://security.ubuntu.com/ubuntu@https://mirrors.tuna.tsinghua.edu.cn/ubuntu@' /etc/apt/sources.list; \
    sed -i 's@http://packages.ros.org/ros/ubuntu@https://mirrors.tuna.tsinghua.edu.cn/ros/ubuntu@' /etc/apt/sources.list.d/ros1-latest.list; \
    rm -f /usr/share/keyrings/ros1-latest-archive-keyring.gpg; \
    gpg --dearmor -o /usr/share/keyrings/ros1-latest-archive-keyring.gpg /tmp/ros.key; \
    apt-get -o Acquire::Retries=3 -o Acquire::https::Timeout=30 update; \
    DEBIAN_FRONTEND=noninteractive apt-get \
      -o Acquire::Retries=3 -o Acquire::https::Timeout=30 install -y --no-install-recommends \
      build-essential \
      cmake \
      git \
      libarmadillo-dev \
      libeigen3-dev \
      libglew-dev \
      libglfw3-dev \
      libnlopt-dev \
      libnlopt-cxx-dev \
      libopencv-dev \
      libpcl-dev \
      ros-noetic-cv-bridge \
      ros-noetic-image-transport \
      ros-noetic-message-generation \
      ros-noetic-message-runtime \
      ros-noetic-pcl-ros \
      ros-noetic-rviz \
      ros-noetic-tf; \
    mkdir -p /usr/local/lib; \
    ln -sf /usr/lib/x86_64-linux-gnu/libnlopt.so /usr/local/lib/libnlopt.so; \
    rm -f /tmp/ros.key; \
    rm -rf /var/lib/apt/lists/*
