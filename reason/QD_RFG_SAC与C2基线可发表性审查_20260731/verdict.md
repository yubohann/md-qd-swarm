# 裁决：QD-RFG-SAC 与 C2 基线的可发表性

轮次：2

结论：**当前是合格的研究原型和算法贡献候选，不是已经被实验确证的可投稿方法。**

## C2 的配套方法

C2-Explorer 本身是一套非学习式的多 UAV 三维探索系统：LiDAR/里程计建图、frontier 与 hierarchical grid 产生任务、连通图拆分未知区域、连续性惩罚驱动任务分配、路径/轨迹规划，再由 MARSIM 四旋翼与级联 PID 执行。它没有 QD archive、SAC、replay、RFG 或 evaluator-private target search。

因此，C2 在本项目中的角色是“合法三维候选与执行底盘”，不是自有算法，也不应被改成一个不公平的 Python 任意轨迹执行器。

## 自有方法到底是什么

完整名称：**realised-QD + RFG-enhanced RB-SF-SAC**，简称 `QD-RFG-SAC`。

```text
C2 的公开地图/传感状态
  -> 上游产生并验证多个合法候选及 legal mask
  -> QD 保存真实执行后仍有差异的候选（不是只保存计划路线）
  -> RB-SF-SAC 根据当前上下文评价并选择一个合法候选
  -> C2/MARSIM 原生四旋翼执行唯一轨迹
  -> evaluator 只对合法观测生成 receipt
  -> realised descriptor 更新 archive，task/cost receipt 更新 critic
  -> RFG 只把同一 provenance 的已执行片段经验复用给共享该片段的候选
```

四层分工不可混淆：

| 层 | 回答的问题 | 不是贡献的理由 |
| --- | --- | --- |
| QD | 怎样维护有行为差异且可行的候选 | QD/MAP-Elites 类方法已经存在 |
| RB-SF-SAC | 怎样在当前状态下从合法候选中学习选择 | SAC、双 critic、mask、duration discount 与 SF 均有近邻 |
| realised feedback | 计划路线实际执行后表现怎样 | 是保证外部执行不失真的必要校准 |
| RFG | 一次昂贵执行能否只凭可验证 receipt 安全帮助共享片段 | 这是当前唯一应被单独证实的算法创新候选 |

## 对强化学习内核的结论

它在**工程正确性**上已经合格：候选动作 mask、变长候选 pad/mask、熵正则 SAC、双任务 critic、双 cost critic、target network、按持续时间折扣、可选 SF head、确定性 replay/checkpoint 都已有代码与测试。

它在**论文创新性**上尚不自动合格：把这些标准部件相加，不会成为新算法。论文不能宣称“提出一种新的 SAC”；只能检验 RFG 是否在真实三维候选选择中带来独立、可信、成本公平的收益。SF head 是可调后端，不是主线身份；若它无效，应先诊断 credit/descriptor 对齐或实现，而不是把 QD+RL 主链删除。

当前阶段等级是 `L0 -> L1`，不是 `L2`。达到 `L2` 的最低证据是：在 matched budget 下，A0 的严格 RFG 相对 Q1/B5 至少在一个预注册机制指标上有意义改善，且硬正确性、安全、任务质量与资源指标不劣；达到外部三维结论还需要 C2b/C2c 和冻结 holdout。

## 合理基线

所有基线必须共享同一 public observation、candidate manifest、legal mask、原生控制权、执行候选预算、planner calls、环境/传感步、gradient updates、硬件和失败分母。禁止让自有方法多调用 planner，或让基线读取更少/更多私有信息。

### 第一层：任务底线

| 编号 | 基线 | 排除的假解释 |
| --- | --- | --- |
| T0 | random legal candidate | 任务本身是否只靠随机即可完成 |
| T1 | public sweep | 透明几何覆盖是否已足够 |
| T2 | C2 official frontier | 上游 C2 原方法是否已解释收益 |
| T3 | greedy quality/cost | 学习选择器是否优于简单规则 |
| T4 | auction | 多机任务重分配是否已足够 |
| O0 | evaluator-only oracle | 任务是否过难、不可行或已经 ceiling |

### 第二层：QD 和 RL 因果基线

| 编号 | 基线 | 诊断对象 |
| --- | --- | --- |
| Q0 | no-QD single / no-QD library | archive 的边际价值，不作为删除 QD 的按钮 |
| Q1 | legacy realised-QD + task-only RB-SF-SAC | 自有方法的直接母体 |
| Q2 | MIQD-compatible clean-room | 2026 QD-MARL 强近邻；不可称官方复现 |
| B2 | Q1 + set/Transformer, no RFG | 防止表示能力冒充 RFG 收益 |
| B5 | Q1 + fragment graph, no cross-candidate reuse | 防止图结构本身冒充经验复用收益 |

### 第三层：RFG 必须击败的相邻机制

| 编号 | 基线 | 若它相同/更好，说明什么 |
| --- | --- | --- |
| B3 | whole-candidate replay | 片段化未带来收益 |
| B4 | QSIM-style similarity backup | RFG 的严格 provenance gate 没有独立价值，或过于保守 |
| B5 | exact fragment graph, no reuse | 共享片段监督没有必要 |
| A0 | Q1 + receipt-grounded exact RFG | 最小自有方法 |
| A1 | A0 + interaction residual | 仅在 interaction toy 有独立收益后保留 |

MARVEL 是二维固定高度诊断，FALCON 是单 UAV 规划参考；两者都不能作为本项目三维多 UAV 主表的关键基线。C2 是本矩阵唯一的首要三维外部载体，但 C2b/C2c 未通过前，上述方法比较不得启动。

## 必须同时报告的证据

1. 正确性硬门：未执行片段监督、provenance 误接受、receipt 错绑、私有真值泄漏和非法动作概率均为零。
2. 任务端：C2 发展期使用 `Episode-Coverage-AUC_time`；严格目标确认链闭合后使用 `confirmed-recall AUC`；安全单列硬约束。
3. QD 端：coverage、effective cells、duplicate ratio、elite quality、planned-to-realised drift、selection gain/regret、archive bytes 与重评估成本。
4. RFG 端：CPE-LCA/calibration、negative transfer、真实共享率、sample-to-threshold、interaction residual 占比。
5. 公平性：executed candidates、environment transitions、sensor steps、planner calls、gradient updates、wall-clock、CPU/GPU hours、timeout/OOM/retry 分母。

## 当前下一步

先关闭 C2b 的 native-SDF target-opportunity/receipt 链与候选多样性，再完成 C2c 的共同预算任务底线。之后按 `Q0 -> Q1 -> B5 -> B4 -> A0 -> A1` 的顺序做一 seed correctness smoke、三 seed development pilot、预注册调参与冻结 holdout。这个顺序既不删除 QD+RL，也不允许用一套复杂系统掩盖究竟是哪一个机制有效。
