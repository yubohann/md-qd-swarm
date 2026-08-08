# ROAM 三维多机器人语义建图兼容验证

<!-- direction-aligned-2026-08-01 -->
> **2026-08-01 状态对齐：** 本文保留原始证据。当前论文主线、文献审计和执行优先级以[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)和[自有方法权威科研执行计划](自有方法权威科研执行计划.md)为准；AeroCityBench 保持只读，HM3D runtime 未验证不得写成正式结果。

## 当前结论

ROAM 的官方锁定核心语义建图链已经在隔离的 ROS Noetic 容器中实际编译和启动，但这不是官方 Gazebo demo 的精确复现，也不是可直接进入自有方法正式矩阵的 benchmark。

本次通过的范围是：

- `SSMI-Mapping` 的 `semantic_octomap` 库和节点；
- ROAM 的 `roam_mapping` 四个 C++ 节点；
- ROAM 的 `roam_planning` C++ A* Python 扩展；
- `semantic_octomap_multi` ROS 节点存活，并实际发布 `/octomap_full`、`/compat_uav/octomap_color`、`/compat_uav/occupancy_map_2D`。

结构化结果见 [兼容验证摘要](../reports/benchmark-qualification/roam/ssmi-locked-compat-r1/summary.json)。

## 这次具体做了什么

官方 ROAM 检出固定在 `dcec782f28add24fbc60acdf17c3e8da5ab2738b`。最初 Git TLS 无法拉取官方 demo 所需的 SSMI 子模块提交 `1100aed11c2097e819a83561076f3d578d729db5`，但 GitHub API 和官方 commit archive 可访问。现已从该精确 commit 下载源码，并将本地 `SSMI-Mapping/CMakeLists.txt` 与 GitHub raw 文件作 SHA-256 一致性比对。

锁定提交在 4 CPU、10 GiB memory、12 GiB memory+swap、2048 PID 的一次性容器中完成兼容验证。此前本机失败 clone 留下的 SSMI 主线提交 `92c5cf33b8508b234e99bede8e4e852b83caaf37` 也完成过同一验证，但只作为传输故障期间的兼容对照，不作为当前准入依据。

临时环境调整全部局限于容器工作副本：

1. 使用 ROS 官方当前归档密钥，解决基础 Noetic 镜像内已过期的同指纹密钥；
2. 用发行版 `pybind11-dev` 头文件补足上游未初始化的 pybind11 gitlink；
3. 为 SSMI 的 `semantic_octomap` 库补一条生成 ROS 消息头的构建顺序依赖。

第 3 项补丁及其 hash 保留在 `ssmi-build-order.patch`。官方 ROAM、ROAM Example、SSMI 锁定子模块均未被修改。

## 已验证与未验证的边界

已验证的 C++ A* 在 5x5 空栅格从 `[0,0]` 到 `[4,4]` 返回 4 点成功路径；三个 ROS 包均被 `rospack` 发现；映射节点启动后存在于 `rosnode list` 和 `rostopic list`。

尚未验证：

- 官方 ROAM Example 的 Gazebo Fortress demo；
- RGB-D 与语义图像实际进入 `semantic_sensor_node.py`；
- 两台或更多机器人之间的语义 OctoMap consensus；
- 场景资源、碰撞、观测真实性、目标搜索和方法级指标；
- QD+RL adapter、故障注入和任何正式 benchmark 比较。

因此 ROAM 在外部注册表中为 `source_locked / build_passed / smoke_passed / smoke_passed_not_integrated`。它不是当前 M3 主候选；C²-Explorer/MARSIM 仍是唯一已经有两场二机三维运行证据、可继续做方法 adapter 资格审查的候选。

## 后续准入条件

ROAM 只有在以下条件全部满足后，才能重新考虑进入矩阵：启动官方或等价可审计的多机 Gazebo 场景；从真实 RGB-D/semantic 输入产生地图；验证多机消息交换和 consensus；再对任务丰富度、观测合同和公平预算做 M0-V 审查。
