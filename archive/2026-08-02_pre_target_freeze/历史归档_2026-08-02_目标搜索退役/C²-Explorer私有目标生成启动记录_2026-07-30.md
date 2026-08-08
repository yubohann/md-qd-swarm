# C²-Explorer 私有目标生成启动记录

<!-- direction-aligned-2026-08-01 -->
> **2026-08-01 状态对齐：** 本文保留原始证据。当前论文主线、文献审计和执行优先级以[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)和[自有方法权威科研执行计划](自有方法权威科研执行计划.md)为准；AeroCityBench 保持只读，HM3D runtime 未验证不得写成正式结果。

日期：2026-07-30

状态：`DEVELOPMENT_ONLY`，不能关闭 M0-V。

本轮在几何候选池之上增加了一个 evaluator-private 的开发目标生成器。它按固定哈希顺序从四个垂直表面方向轮流取候选，并要求目标之间满足预设的最小间距。目标对象只存在于评估器侧的 `PrivateSearchTask`，不会通过 `to_method_view()` 发送给自有方法。

三场景当前各生成 8 个开发目标，方向配额均为 `-X/-Y/+Y/+X = 2/2/2/2`。实际选择后的最小两两间距为：Cubicle Office 4.084 m、Octa Maze 3.158 m、Open Plan Office 3.390 m。完整聚合报告见 `reports/benchmark-qualification/c2/private-target-generation-v1.json`。

这一步只回答“能否从冻结几何构造结构化的私有目标实例”。它没有验证目标资产是否被 C² 运行时加载，也没有验证真实碰撞几何、LOS、FoV、dwell、机会编译、oracle 或搜索结果。因此以下 blocker 必须保持打开：`TARGET_SEARCH_SEMANTICS_MISSING`、`TARGET_OPPORTUNITY_AUDIT_MISSING`、`ORACLE_BRACKET_MISSING`、`OVERLAY_ACTION_SCHEMA_MISSING`、`BASELINE_BRACKET_MISSING`、`FORMAL_FAILURE_DENOMINATOR_MISSING`。

入口：

- 配置：`configs/external/c2_private_target_generation.json`
- 生成器：`src/aerocity_method/adapters/c2_private_target_generator.py`
- 审计脚本：`scripts/audit_c2_private_target_generation.py`
- 自包含隐私测试：`tests/unit/test_c2_private_target_generator.py`

目标数量、间距和目标类型目前只是开发校准参数，不能根据算法成绩事后调整，也不能当成最终 benchmark 规范。
