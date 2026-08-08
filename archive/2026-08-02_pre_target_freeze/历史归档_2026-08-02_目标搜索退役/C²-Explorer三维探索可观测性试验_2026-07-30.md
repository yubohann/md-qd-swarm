# C²-Explorer 三维探索可观测性试验

<!-- direction-aligned-2026-08-01 -->
> **2026-08-01 状态对齐：** 本文保留原始证据。当前论文主线、文献审计和执行优先级以[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)和[自有方法权威科研执行计划](自有方法权威科研执行计划.md)为准；AeroCityBench 保持只读，HM3D runtime 未验证不得写成正式结果。

日期：2026-07-30

状态：`PASS_FOR_OBSERVABILITY_ONLY / NOT_A_METHOD_COMPARISON / LOCAL_ONLY`

## 这次试验回答了什么

此前的 CPU/headless 资格试验已证明 C²-Explorer/MARSIM 的两架无人机能接收雷达、生成规划命令并在速度门内飞行，但还没有证明其公开的三维已知地图会随探索推进。

本轮在不改动上游 C² 规划器、控制器、动力学、地图或起点的条件下，旁路订阅上游已经发布的：

- `/sdf_map/occupancy_all_1`
- `/sdf_map/occupancy_all_2`

探针只记录每条 `PointCloud2` 消息的点数，作为公开地图输出的增长信号。它不读取内部 C++ 地图对象、目标真值、私有评估数据或自有方法状态。

## 配置

| 条件 | 值 |
| --- | --- |
| 上游提交 | `Robotics-STAR-Lab/C2-Explorer@fd1c76a49a4453f91da4984e123b56932c5382f3` |
| 场景 | 上游 `open_plan_office` |
| 渲染 | 上游 PCL CPU 路径；不使用 OpenGL |
| 无人机 | 1 或 2 架；各使用上游场景起点 |
| 资源 | 16 CPU、12 GiB memory、14 GiB memory+swap、2048 PIDs |
| 观察协议 | 12 s warmup，触发后 30 s 观察 |
| 速度硬门 | 组件速度不持续超过 3.25 m/s |

`open_plan_office` 在当前协议中仍是 `diagnostic_only`，不属于 development 或 frozen test。

## 结果

| 案例 | 无人机 | 初始点数 | 末尾点数 | 增长点数 | 地图消息数 | 最大位移 (m) | 持续超速 | 状态 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `open-plan-office-cpu-1uav-exploration-observe-v2-r13` | 1 | 7,235 | 114,161 | 106,926 | 61 | 25.581 | 否 | PASS |
| `open-plan-office-cpu-2uav-exploration-observe-v2-r12` UAV-1 | 2 | 10,626 | 114,673 | 104,047 | 61 | 26.963 | 否 | PASS |
| `open-plan-office-cpu-2uav-exploration-observe-v2-r12` UAV-2 | 2 | 10,798 | 121,497 | 110,699 | 60 | 25.807 | 否 | PASS |

证据：

- `reports/benchmark-qualification/c2/open-plan-office-cpu-1uav-exploration-observe-v2-r13/runtime.json`
- `reports/benchmark-qualification/c2/open-plan-office-cpu-2uav-exploration-observe-v2-r12/runtime.json`
- `reports/benchmark-qualification/c2/open-plan-office-cpu-2uav-exploration-observe-v1-r11/`

`r11` 是旁路探针第一次使用错误命名空间的诊断案例：无人机运动和雷达仍通过，但 occupancy 消息为 0。它保留以说明该路径错误已被发现；不得将其作为算法失败或结果样本。

## 可作出的结论

1. 当前 C² CPU/PCL 兼容链能输出随时间增长的、公开可订阅的三维已知地图点云。
2. 同一观察期内，1 UAV 与 2 UAV 都有实质增长，且没有持续组件超速。
3. 这使 C² 具备进一步设计独立外部任务适定性审计的最低观测基础。

## 不能作出的结论

1. `PointCloud2` 点数不是精确已探索体积、覆盖率、目标确认率或论文主指标；不能与 AeroCityBench 的 confirmed-recall AUC 混用。
2. 两架无人机各自发布的地图可能有重叠和共享；不能将两个点数相加当作团队覆盖率。
3. 单次 30 秒 1-vs-2 观察中，增长量同一量级，既不能证明 C² 的多机优势，也不能证明其没有优势。需要冻结随机性、重复运行、团队并集定义和统一预算后才能比较。
4. 本轮没有接入 realised-QD、RB-SF-SAC、RFG、任何自有 action adapter、目标搜索、RGB-D 或故障模型。因此不能作为自有方法效果、消融或创新性的证据。

## 对后续的约束

在自有方法进入 C² 前，必须先完成外部任务的 M0-H/M0-V：明确任务对象、可行 witness、可公开观测的主指标、团队地图并集规则、1/2 UAV 的公平预算和 development/holdout split。完成前，C² 仅保持 `smoke_passed_not_integrated`。

## 冻结筛选器状态

重新运行 `benchmark_qualification_protocol.json` 后，C² 两项必需 CPU/PCL 案例均为 `PASS`，并且是当前唯一没有三维维度或许可证硬失败的候选。总裁决仍为 `QUALIFICATION_NOT_READY`，原因是冻结筛选器要求选出两个 `adapter_status=ready` 的三维候选；当前 C² 是 `partial`，FALCON 缺少多机且许可证未解决，MARVEL 是二维。这个状态是诚实的待办项，不能修改门槛或把 C² 的运行 smoke 伪装成方法接入。

## 本轮验证

- `uv run --frozen --extra rl --extra dev pytest`：`193 passed`；PyTorch 报告 NumPy 未安装的已知警告，未跳过任何测试。
- `ruff check src tests scripts/external_smoke_helpers/c2_runtime_probe.py`：PASS。
- `audit_external_baselines.py`：PASS，14 个注册项全部 source-locked，10 个 smoke-passed。
- `validate_repository.py`：PASS。

对整个目录运行 Ruff 会扫描锁定的第三方 `external/baselines`，发现大量上游风格问题；这些不属于自有代码，且未被修改。

## 磁盘清理记录

根据“只清理完全失败且无后续价值的大文件”的规则，本轮准确删除了：

- Docker 容器 `nostalgic_meninsky`：失败的 FALCON 依赖安装，退出码 2；
- Docker 容器 `boring_colden`：失败的 FALCON 依赖安装，退出码 1；
- Docker 悬空镜像 `f5c06e9218a6`：失败的早期 C² 依赖构建，缺少后来成功镜像包含的 `libnlopt-cxx-dev`，无标签、无容器、无后续镜像依赖。

未清理 C²、ROAM、FALCON 的成功镜像、源码快照、场景、报告或其他项目容器。
