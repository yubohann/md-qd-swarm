# C²-Explorer 三路可行性结果

日期：2026-07-31  
状态：`FEASIBILITY_BRACKET_PASS / ALGORITHM_BENCHMARK_NOT_YET_ADMITTED`

## 这次验证回答了什么

这次验证只回答一个问题：`cubicle_office` 的三维目标搜索任务，在冻结的传感器、四旋翼动力学和 30 秒预算下，是否既不是完全无解，也不是公共路线一遍扫描就能找到全部目标。

它不是 QD、RL、RFG 或 RFG-SAC 的实验结果，也不代表 C² 已经成为最终论文 benchmark。

## 冻结条件

- 场景：`cubicle_office`
- 无人机：2 架
- 起点：`(-13.5, 0, 1)` 和 `(-13.5, -1, 1)`
- 正式评估窗口：30 秒
- 执行器：上游 MARSIM cascade PID 与四旋翼动力学
- 上游 C² planner、控制方程、动力学方程：未修改
- 目标数：8 个，目标坐标和目标身份仅在 evaluator-private 区域
- 统一 evaluator manifest：`6a831bd7af6b171bb28ff451ee9ec531528bba07fac15c4295ed26b0bf2fe150`
- 合法确认条件：range、水平/垂直 FoV、LOS、表面朝向、连续 dwell 和 source-observation lineage

## 三路结果

| 路线 | 是否读取目标真值 | 最终确认率 | confirmed-recall AUC | 运行时 witness | 作用 |
| --- | --- | ---: | ---: | ---: | --- |
| evaluator-only oracle | 是，仅评估器内部 | 4/8 = 0.500 | 0.04045 | 285 | 证明存在物理可达上界下限 |
| native frontier | 否，只运行上游 C² frontier | 1/8 = 0.125 | 0.07891 | 305 | 强公共非学习基线 |
| public geometry sweep | 否，只读公开 PCD 和起点 | 0/8 = 0.000 | 0.00000 | 311 | 透明固定路线基线 |

三路结果使用同一 evaluator manifest 和同一 8 个目标分母。结果文件为：

- `reports/benchmark-qualification/c2/feasibility-bracket-v1/native-frontier.aggregate.json`
- `reports/benchmark-qualification/c2/feasibility-bracket-v1/public-sweep.aggregate.json`
- `reports/benchmark-qualification/c2/feasibility-bracket-v1/evaluator-oracle.aggregate.json`
- `reports/benchmark-qualification/c2/feasibility-bracket-v1/bracket-audit.json`

## 如何理解结果

1. **任务不是无解。** evaluator-only oracle 在原生四旋翼运行时中确认了 4 个目标，达到预注册的最低可行性阈值 `0.5`。
2. **任务不是 trivial。** 公共固定 sweep 为 0，原生 frontier 只有 1/8，没有出现一次扫描确认全部目标的情况。
3. **native C² 有真实但有限的能力。** 它比固定几何路线好，但仍有明显 headroom，适合继续接入透明基线和自有方法。
4. **oracle 不是最优解证明。** 当前 oracle 是 evaluator-only 的构造性可行路线，不声称求得全局最优，只用于证明任务有可达的非零上界。
5. **低分不能直接归因于 QD+RL/RFG。** 仍需完成 overlay 运行时准入、同任务基线矩阵、正式失败分母和多场景复核。

## 隔离与复现边界

oracle 的路线计划、目标真值、原始 pose/cloud witness 和私有机会审计均位于被 Git 忽略的 `private_eval/` 下。它们不得进入方法输入、replay、checkpoint、训练数据或公共 baseline。

public sweep 只读取冻结公开 PCD、公开起点和安全网格规则，通过标准 `PositionCommand` 交给上游 PID 和动力学执行；它没有触发或冒充 C² frontier planner。

## 下一步

1. 保持三路 bracket 结果冻结，不按自有方法分数移动目标或放宽传感器合同。
2. 完成 C² overlay 的运行时 action admission 和 receipt 审计。
3. 在同一任务层部署 random/frontier/greedy/auction/学习基线，统一预算和失败分母。
4. 仅在这些条件完成后，接入 realised-QD + RFG-SAC，并分别报告任务因素、控制因素、场景因素和方法因素。
