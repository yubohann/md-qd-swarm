# 已失活：BCRR 方法科研合同

> **失活通知：** 本合同不得继续作为方法实现、训练或论文主张的执行依据。以下正文仅保留 BCRR 历史研究假设。当前以 `自有方法权威科研执行计划.md` 为准：`realised-QD + RL` 固定为主链，RFG 是链内 M0 改进，MIQD-compatible 是强基线，BCRR 不执行；正文中的 QD 删除和机械停止条件不再有效。未来若重新授权 BCRR，负结果也只触发调整与 `USER_REVIEW_REQUIRED`，不由代理自动停线。

版本：`method-contract-v2-bcrr`

状态：`已失活 / 历史合同 / 不得执行`

## 1. 研究身份

目标是形成一套独立方法，而不是把 QD、RL、successor features、安全 critic、ActionToken、置信界和故障恢复并列成模块大融合。论文标题、摘要和定理最终只能围绕一个核心对象与一个核心机制展开。

本合同第一版候选核心对象是随 active agent set 变化的三维搜索责任分解；候选机制是删除后可组合、可在线选择的 responsibility repertoire，工作名为 `BCRR — Belief-Conditioned Responsibility Repertoire`。二次审计后它不再是当前唯一主线；即使在 M0 中也只能称为研究假设。

MIQD 的 fragment descriptor、descriptor-conditioned critic 与 QD repertoire 是明确近邻和可继承机制，不是我们的贡献。health belief 是部分可观测信息条件，不与 repertoire 并列成第二创新。ActionToken、receipt、安全 guard、successor features 和安全 critic 均为设施；任何设施在消融中无独立价值时删除。

## 2. 信息结构

方法可见：声明 tier 下的 observation、本机/合法共享状态、消息、时间/能量、ActionToken feedback、health evidence 和公开 coarse prior。

方法不可见：目标坐标/数量、target process、support sites、split/OOD 标签、FaultSpec、affected agent IDs、真实 onset、evaluator-private receipt 字段和 blind seed。

故障必须由心跳、消息缺失、观测质量、运动/能量反馈推断。直接读取失效 ID 的结果只能作为 oracle，不是方法结果。

## 3. 最小形式化对象

- `A_t`：时刻 `t` 的潜在 active-agent set；方法仅持有 belief `b_t(A_t)`；
- `G_t`：方法可推断的通信图；
- `R`：三维机会/区域/relay 责任集合；
- `z`：把责任分配给 agent/coalition 的可解释组合；
- `P_A(z)`：把责任分配投影到候选幸存集合 `A`，被删除成员的责任显式成为 orphan；
- `Repair(P_A(z), b_t, G_t)`：受 belief、容量、通信、安全与 deadline 约束的修复算子；
- `U(z)`：覆盖/确认质量；
- `C_switch`：责任切换、消息和轨迹重规划成本；
- `O(z)`：未覆盖或冲突责任。
- `K={z_j}`：紧凑责任 repertoire；正式实现优先保存 responsibility code/prototype/adapter，由共享 set-policy 解码，而不是保存固定 `N` 的整套 team network。

理论目标必须围绕 `K` 在删除投影、belief error 与通信约束下的 `U`、`O`、`C_switch` 和 reallocation regret，而不是给普通 RL loss 换名字。RCM、distributed resilient submodular selection、UAV deletion-robust target assignment 已经覆盖“已知/对抗删除下的鲁棒覆盖或分配”；GRIT 已经覆盖 UAV 中途失效后的在线剩余路径修复。因此普通 deletion-resilient 近似界和普通 orphan-route repair 均不得再作为主创新。

## 4. 候选定理义务

允许的理论方向：

1. 在明确的单调次模覆盖、容量和通信可达假设下，给出 repertoire selection + belief-conditioned deletion projection + repair 相对 deletion-aware optimum 的额外质量缺口或 reallocation-regret 上界，并明确其超出 RCM/UAV deletion-robust/GRIT 的部分；
2. 把 repertoire approximation、health-belief error、connectivity loss 和 switching penalty 分开写入界，说明每项如何可计算或可验证；
3. 证明 set/permutation equivariance 使策略表示不依赖 agent ID 排列，但不得把该标准性质单独当主贡献；
4. 给出通信图断裂、责任不可分或容量不足时不可能保证的下界。

候选 theorem target 为：

```text
U(Repair(P_A(z))) - lambda C_switch
>= alpha OPT(A*)
   - epsilon_repertoire
   - epsilon_belief
   - epsilon_connectivity
   - lambda switching_penalty
```

该式是待证明义务，不是既成定理。若只能得到与从头 greedy repair 完全相同的标准近似界，且 repertoire 不降低恢复成本或最坏删除上下文 regret，则理论失败。

不允许的主理论：标准配对估计方差、普通置信区间不跨 cell、冻结有限候选的 Bonferroni/同时置信界、未经证明的 RL 收敛或仿真到真实救援外推。这些可作为实验工具或附属引理。

## 5. Kill baselines

至少包括：

- single permutation-equivariant graph policy；
- graph MAPPO/RMAPPO + agent/message dropout；
- greedy nearest-responsibility repair；
- auction/market reassignment；
- RCM/resilient-submodular repair，分别使用 oracle fault truth 与同一 health belief；
- GRIT-compatible online path repair，分别使用 oracle fault truth 与同一 health belief；
- fault-aware centralized oracle；
- random ensemble / policy ensemble；
- no-QD composable responsibility library；
- MIQD-compatible clean-room reproduction；
- COPA/open-ad-hoc style dynamic-team policy；
- QDAC/DCRL/UQD 兼容实现（仅在信息和预算公平时）。

历史 BCRR 若被 no-QD library 或 graph policy + greedy repair 完全解释，说明该配置需要重新归因和审查；即使未来重启 BCRR，也不能由本历史合同自动停止。此条不授权删除当前 QD+RL 主链；当前问题必须按权威计划先诊断并完成首个多轮机制调整周期。若 oracle 差异主要来自不可观测故障而非责任组合，仍不得硬写 BCRR 论文。

## 6. 评价

方法主效应不能只看 nominal recall。至少报告：confirmed-recall AUC、paired resilience loss、reallocation regret、time-to-detect、orphan responsibility、重复覆盖、switching cost、通信/计算/能量、安全失败，以及随 `N` 与 `k` 的性能。

若使用 QD，另报 repertoire construction cost、coverage、选择 regret、切换收益、重评估预算、model/archive bytes 和与普通 ensemble 的差异。档案大小本身不是贡献。所有方法同时报告 environment interactions、physics seconds、rendered frames、wall-clock、CPU/GPU-hours、峰值内存和失败 seed。

## 7. 历史反证信号（不再是自动停止条件）

- novelty matrix 显示联合问题已被现有方法直接覆盖；
- 定理只剩标准统计结论或定义重述；
- 普通 graph policy + dropout + greedy repair 在公平预算下解释收益；
- 方法需要读取 fault/target 真值；
- 性能只在 RiverMark 固定路线或旧 CityLite 坐标上成立；
- QD 成本未计入，或只靠更多 environment interactions 获胜；
- repertoire 选择收益小于构建、重评估与切换成本；
- AeroCityBench 因方法结果被反向调参。

出现上述信号时记录负结果、定位机制并提交用户审查；不得自动 `REFORMULATE/STOP`，也不得靠无假设叠加模块掩盖负结果。

## 8. 当前执行许可

当前对 BCRR 仅允许未来 `M0` 查重/反例，M1/M2 与大规模 BCRR Isaac 训练均阻塞。当前允许的主线动作只有 MIQD-compatible 外部任务复现、第三方许可/版本冻结、target-backup toy 反例和 matched-budget 小型 pilot；见 `MIQD强化学习改进与开源近邻审计_2026-07-29.md`。
