# C²-Explorer 私有目标与机会编译合同

<!-- direction-aligned-2026-08-01 -->
> **2026-08-01 状态对齐：** 本文保留原始证据。当前论文主线、文献审计和执行优先级以[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)和[自有方法权威科研执行计划](自有方法权威科研执行计划.md)为准；AeroCityBench 保持只读，HM3D runtime 未验证不得写成正式结果。

日期：2026-07-30

状态：代码合同已完成 / C² 运行时未接入 / M0-V 仍未就绪

## 这次完成了什么

新增了一个只在评测器侧运行的三维目标确认内核。它把“发现目标”拆成可逐项检查的条件：

- 目标在冻结世界边界内，并带有私有表面法向与支撑表面身份；
- 观测位姿在传感距离范围内；
- 目标落入水平与竖直 FoV；
- LOS 回调明确返回可见；LOS 回调异常同样按失败处理；
- 目标表面朝向传感器；
- 同一 UAV 的连续合格观测满足最小 dwell，且相邻采样时间间隔不超过冻结上限；
- 每个 `source_observation_id` 在一个审计中唯一，并与正确 episode 绑定。

实现入口：

- [目标搜索内核](../src/aerocity_method/evaluation/target_search.py)
- [C² 任务合同加载器](../src/aerocity_method/adapters/c2_target_task_contract.py)
- [C² 传感与隐私合同](../configs/external/c2_target_search_contract.json)
- [内核单元测试](../tests/unit/test_target_search.py)
- [C² 合同单元测试](../tests/unit/test_c2_target_task_contract.py)

## 私有与公开的边界

方法进程只能收到任务身份、场景身份和传感确认规则。它绝不会收到：目标 ID、目标坐标、支撑表面 ID、目标类别、目标数量、oracle 结果或私有 target manifest。

机会编译器在评测器侧把公开的传感器位姿样本与私有目标真值相交，输出的可公开审计只含总数和拒绝原因；它不输出任何目标坐标、目标 ID 或观测 ID。重复 `source_observation_id`、跨 episode 位姿或 LOS 检查异常都会 fail closed。

## 现在不能声称什么

这不是 C² target-search adapter，也没有关闭 M0-V 的 `TARGET_SEARCH_SEMANTICS_MISSING` 或 `TARGET_OPPORTUNITY_AUDIT_MISSING`。原因是下面三项实际证据尚未存在：

1. 由冻结 C² PCD/碰撞几何生成的 evaluator-private 目标实例与 invalid-target ledger；
2. 与 C² occupancy/collision 几何一致的 LOS 实现及真实传感时间序列；
3. 三场景的实际 opportunity report、可行 oracle 和难度 bracket。

因此 `c2_target_search_contract.json` 只冻结规则和隐私边界；其中的 FoV、距离、表面朝向和 dwell 参数是 development 合同，后续必须经 calibration pilot、机会报告和变更记录确认，不能根据算法成绩随意调整。

## 下一步

先为 C² 的 `cubicle_office` development 场景实现不修改上游地图的私有目标生成/合法性审计，并将其放在方法进程不可读的位置。随后以同一几何来源实现 LOS adapter 和 recorder，再生成第一份仅 evaluator 可读的 opportunity report。只有这些都通过，才允许关闭对应 M0-V blocker；overlay、oracle、基线和训练仍在其后。
