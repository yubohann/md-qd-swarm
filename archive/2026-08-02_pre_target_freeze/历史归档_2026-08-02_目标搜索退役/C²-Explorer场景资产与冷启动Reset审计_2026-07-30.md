# C²-Explorer 场景资产与冷启动 Reset 审计

<!-- direction-aligned-2026-08-01 -->
> **2026-08-01 状态对齐：** 本文保留原始证据。当前论文主线、文献审计和执行优先级以[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)和[自有方法权威科研执行计划](自有方法权威科研执行计划.md)为准；AeroCityBench 保持只读，HM3D runtime 未验证不得写成正式结果。

日期：2026-07-30

状态：PASS / LOCAL-ONLY / 非方法结果

## 本次确认的事实

`open_plan_office`、`cubicle_office`、`octa_maze` 三个冻结 C²-Explorer/MARSIM 场景均已通过场景资产闭包与 `A → B → A` 冷启动 reset 审计。

每个场景锁定并复核了三类上游资产：

- occupancy/collision geometry 的 PCD；
- 上游场景 launch；
- 地图参数 YAML。

审计同时比较了本地 checkout 与 Docker 运行时挂载副本的 SHA-256。三场景均为两架 UAV、16 CPU、12 GiB 内存、14 GiB 内存加 swap、2048 PID 限额下独立冷启动三次；每场景的 `a`、`b`、`a2` 启动指纹完全相同。

指纹只来自公开的：

- `/lidar_slam/odom_<agent_id>`；
- `/quad_<agent_id>/pcl_render_node/sensor_pose`。

因此，审计不读取目标真值、轨迹、B-spline、控制命令或 evaluator-private 数据。

## 证据与边界

- 配置：[c2_scene_reset_gate.json](../configs/external/c2_scene_reset_gate.json)
- 审计实现：[c2_scene_reset.py](../src/aerocity_method/adapters/c2_scene_reset.py)
- 机器报告：[scene-reset-gate-v1.json](../reports/benchmark-qualification/c2/scene-reset-gate-v1.json)
- 运行时探针：[c2_reset_fingerprint_probe.py](../scripts/external_smoke_helpers/c2_reset_fingerprint_probe.py)

PCD 在这里仅被称为上游 occupancy/collision geometry；本报告不声称物理引擎 collider 数量。

该 PASS 只关闭了 `SCENE_ASSET_RESET_AUDIT_MISSING`。它不代表：

- 三维目标搜索任务已经定义；
- range、FoV、LOS、表面朝向、dwell 或 `source_observation_id` 已完成目标机会审计；
- C² overlay 可以安全接管轨迹；
- QD、RL、RFG 或任何基线已有结果。

因此 C² 的 M0-V 仍为 `VALIDITY_NOT_READY`，且仍有六个任务层 blocker。下一步是目标 schema 与机会编译器，而不是训练自有方法。
