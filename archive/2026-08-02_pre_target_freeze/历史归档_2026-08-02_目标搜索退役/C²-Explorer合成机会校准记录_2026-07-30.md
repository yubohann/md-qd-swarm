# C²-Explorer 合成机会校准记录

<!-- direction-aligned-2026-08-01 -->
> **2026-08-01 状态对齐：** 本文保留原始证据。当前论文主线、文献审计和执行优先级以[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)和[自有方法权威科研执行计划](自有方法权威科研执行计划.md)为准；AeroCityBench 保持只读，HM3D runtime 未验证不得写成正式结果。

日期：2026-07-30

状态：`DEVELOPMENT_ONLY`，不是 C² 真实运行结果。

本轮把私有开发目标、PCD 占用几何 LOS 检查器和通用 opportunity compiler 串起来，用评估器内部合成的三帧传感器位姿测试 range、FoV、LOS、表面朝向、dwell 以及 `source_observation_id` 连续性。合成见证使用一个独立的 synthetic agent 标识，避免不同目标的时间片互相污染 dwell streak。

结果如下：

| 场景 | 私有目标数 | 合成见证下可观测目标 | 合法机会数 | 状态 |
| --- | ---: | ---: | ---: | --- |
| `cubicle_office` | 8 | 4 | 4 | `NOT_READY` |
| `octa_maze` | 8 | 5 | 5 | `NOT_READY` |
| `open_plan_office` | 8 | 6 | 6 | `NOT_READY` |

完整聚合报告见 `reports/benchmark-qualification/c2/synthetic-opportunity-calibration-v1.json`。拒绝原因仍包含大量 `LOS_BLOCKED`、`FOV_VIOLATION`、`RANGE_VIOLATION` 和 `SURFACE_FACING_VIOLATION`，这说明仅有表面几何候选不能自动变成可观测搜索机会。

本轮没有使用 C² ROS 运行时传感器序列，没有验证 C² 的真实碰撞/LOS 实现，也没有创建或加载目标资产。因此不能关闭 `TARGET_OPPORTUNITY_AUDIT_MISSING`，不能把合成机会数用于算法成绩、oracle 或 baseline bracket。

入口：

- LOS 与合成见证：`src/aerocity_method/adapters/c2_private_opportunity_calibration.py`
- 审计脚本：`scripts/audit_c2_synthetic_opportunities.py`
- 自包含测试：`tests/unit/test_c2_private_opportunity_calibration.py`
