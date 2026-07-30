FROM aerocity/c2-noetic-deps:20260729

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libarmadillo-dev \
        libc++-dev \
        libc++abi-dev \
        libdw-dev \
        libdwarf-dev \
        libgoogle-glog-dev \
        ros-noetic-eigen-conversions \
    && rm -rf /var/lib/apt/lists/*

LABEL org.aerocity.purpose="FALCON qualification dependencies"
LABEL org.aerocity.source-image="aerocity/c2-noetic-deps:20260729"
LABEL org.aerocity.claim-limit="Does not include CUDA or Open3D 0.18"
