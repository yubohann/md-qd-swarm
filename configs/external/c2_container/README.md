# C2-Explorer 可复现容器

该容器只固化 C2-Explorer/MARSIM 的 ROS Noetic 编译依赖，不复制或修改上游源码。

- 基础镜像必须由 manifest 锁定 digest；
- ROS key 来自 `ros/rosdistro` GitHub API，并保留原始 API 证据；
- 软件源继续验证官方 ROS/Ubuntu 签名，不使用 `trusted=yes`；
- 清华镜像只解决本机到官方源持续卡住的问题，不改变包版本；
- 源码在运行容器时以只读卷挂载，再复制到隔离构建卷；
- 正式构建限制为 4 CPU、10 GB 内存、12 GB memory+swap、2048 PIDs，`catkin_make -j2 -l2`。

首次构建依赖镜像后，源码编译失败不会触发整套依赖重新下载。构建成功只代表
`BUILD_PASS`，无头 launch 与论文规模复现必须单独记录。
