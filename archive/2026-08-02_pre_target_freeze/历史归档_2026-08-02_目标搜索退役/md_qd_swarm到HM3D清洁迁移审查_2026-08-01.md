# md_qd_swarm 到 HM3D 的清洁迁移审查

日期：2026-08-01  
状态：`DESIGN EVIDENCE / NO HM3D P07 RESULT`

## 结论

`md_qd_swarm` 不是 HM3D 的代码依赖，也不是可以直接移植的基线仓库。它是一个有价值但带有失控历史的 City-Lite/C3 研究工作区：应复用其经过事后审查的**比较合同**，不得导入其旧控制器、旧目标、旧数值或旧 QD 结论。

HM3D 实现采用清洁重写：`aerocity-method` 只引用公开状态、统一候选接口和真实回执的语义，不 import `md_qd_swarm` 模块。这样既能保留经验，也不会把旧 City-Lite 的物理错误和任务假设带入 HM3D。

## 已核对的历史事实

`HANDOFF_2026-07-18_C3_RESTART/01_CURRENT_STATE_AND_EVIDENCE.md` 记录的最新 C3 canary 并不构成 QD 或强化学习性能结果：

- 飞行包络违规 `1678` 次；
- 最大高度 `16.8294 m`，最大绝对垂直速度 `5.5044 m/s`；
- 仅两架机在 U20 时间窗内完成路由。

因此 HM3D 禁止让学习器直接输出电机推力、姿态或未经验证的局部速度。学习器只在安全 guard 已验证的高层候选集合中选择；guard 的改写、候选未完成和坠毁均进入回执与失败分母。

## 可迁移、不可迁移与 HM3D 对应项

| 旧工程经验 | 是否迁移 | HM3D 清洁实现 |
| --- | --- | --- |
| 公共状态 `->` 选择 `->` 真实执行 `->` 回执 `->` 再规划 | 迁移语义 | 候选级 selector 和 receipt ledger；方法不读 private target truth |
| 同一场景、起点、控制、guard、相机、dwell、时间/能耗合同 | 迁移规则 | P06/P07/P08 的 budget 与 sensor entitlement hash |
| 目标在路线选择前冻结；确认由独立账本裁定 | 迁移规则 | `PrivateSearchTask`、`ObservationWitness` 与 opportunity compiler |
| 失败 seed、超时、OOM 和 guard 介入保留在分母 | 迁移规则 | P07/P08/P10 的完整 failure denominator |
| `qdr_stage_e_baseline_adapters.py` 的公共覆盖后再规划模式 | 仅参考接口 | 写 HM3D 的 `random/frontier_3d/greedy/auction` adapter；不用旧空间、路由或数值 |
| `qdr_confirmation_metrics.py` 的确认意识 | 仅参考语义 | 以 HM3D `Episode-Confirmed-Recall-AUC_time` 和 source observation witness 为唯一主定义 |
| 旧控制器、垂直刹车、推力参数、cf2x 执行日志 | 禁止复用 | HM3D 使用独立 safety-guard、A-B-A reset 和逐场 collision replay |
| City-Lite 目标、视点、U20/U34/U67 任务划分、旧 seed 和旧成绩 | 禁止复用 | HM3D scene-level split、冻结目标生成和新的 episode manifest |

## 立即实施顺序

1. 完成 H15 五模态乘 `N={2,4,6}` 的真实测量与汇总，冻结公共传感权限。
2. 在不读取目标真值的前提下，实现并运行 `random` 与 `frontier_3d`；它们是任务有无基本进展的第一个检查。
3. 用相同候选接口加入 `greedy` 与 `auction`，仅称作 GoalSwarm 思想的任务适配；若未做原任务保真校准，不能称 GoalSwarm 复现。
4. 之后才部署 `single_rl`、strong public planner 与 evaluator-only oracle，形成 P07 的可解性上下界。
5. P07 合格后，才在 validation 以配对消融确定 realised-QD、receipt-gated fragment credit 和候选级 RL 是否各自带来收益。

## 两个审稿质疑的工程化答案

“为什么迁移到 HM3D，而不只跑原数据集？”：保留原算法的决策问题和公开输入，替换为本文必须研究的三维自由高度、空中遮挡、四旋翼安全执行与回执压力；凡不能完成作者原任务校准的，统一降级为任务适配，不写成原论文复现或跨数据集击败。

“二维小车是否够用？”：不以常识断言。每一个可排名方法都有同 seed、同目标、同预算、同确认器的固定高度受限版本；同时报告自由高度减固定高度的确认 AUC、垂直机会比例和跨高度带轨迹。若这个配对反事实没有差异，论文撤回强三维必要性主张。

## 关联文件

- [HM3D 弱基线迁移、三维必要性与评测合同](HM3D弱基线迁移_三维必要性与评测合同_2026-08-01.md)
- [HM3D 正式实验前置实施与代码落实计划](HM3D正式实验前置实施与代码落实计划_2026-07-31.md)
- [旧工程 Handoff：当前状态与证据](../../md_qd_swarm/HANDOFF_2026-07-18_C3_RESTART/01_CURRENT_STATE_AND_EVIDENCE.md)
- [旧工程 Handoff：范围与停止规则](../../md_qd_swarm/HANDOFF_2026-07-18_C3_RESTART/05_SCOPE_AND_STOP_RULES.md)
