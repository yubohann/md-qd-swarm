# 对抗推理：当前 RB-SF-SAC 计划是否过度乐观，如何兼顾创新、泛化和可完成性

## Round 1 — Positions

### ARG-C75A

完整方案可以在候选级而非低层控制层实现，因此复杂度仍可控。GPI、多 SF head、task residual、
cost critics 和 uncertainty head 共同提供跨上下文适应，100,000 个廉价 transition 加少量 native
receipt 足以在 88 小时内完成三 seed pilot 和正式矩阵。

### ARG-F74F

当前方案把至少六项尚未在本任务验证的机制绑定为一个主算法，无法在失败时归因。应保留真正
对应科学问题的 realised-behavior SF，把任务成功和安全分别交给明确的 task/cost critics；同时
区分只改变 reward 权重的上下文与改变观测/转移的上下文，后者不能借标准 SF/GPI 定理声称零样本
重组。主线必须缩成可消融、可训练的一项算法贡献。

### ARG-8D0C

原生 backend、N1/N2、强基线都未闭环时，算法创新会放大项目风险。使用成熟 constrained discrete
SAC 或 MAPPO，先完成可信系统和强实验，方法新颖性主要由 realised-QD 和 benchmark 提供。

## Round 1 — Critiques

### ARG-C75A

- 最强假设：廉价 procedural transition 能预训练 native receipt 所需的 SF。该假设在 sim/native
  descriptor 分布不同、烟雾改变 detector belief、guard 改写路线时不成立。
- 最弱环节：`Q=w(c)^T psi+rho` 不可识别；高容量 `rho` 可以解释全部 reward，使 SF/GPI 只剩命名。
- 反例：visibility/fault 改变 transition dynamics，而不仅是 reward weights。旧 `psi` 不再是新
  MDP 的 successor feature，GPI 下界不适用。
- 逻辑强度：4/10。

### ARG-F74F

- 最强假设：单一 context-conditioned SF 能在有限场景上学习可迁移执行后果。若只有一个 City-Lite
  geometry，它仍可能记住 sector/候选生成器特征。
- 最弱环节：取消 residual 后，target-free SF 与 N5 确认收益之间的关系可能过弱，actor 会优化覆盖
  proxy 而不优化搜救。
- 反例：两个 route 具有相同覆盖/能量/通信 descriptor，但一个产生可靠多帧确认，另一个没有。
- 逻辑强度：7/10。

### ARG-8D0C

- 最强假设：系统与 benchmark 新颖性足以支撑顶会。用户明确要求 RL 算法创新，且当前 benchmark
  仍未正式成立，该退路没有论文竞争力。
- 最弱环节：普通 SAC/MAPPO 已被 MARVEL、SafeRL 和多机分配工作覆盖，不能解释 planned-to-realised
  gap，也不能自然复用 target-free behavior consequences。
- 反例：普通 SAC 与静态 top-k 相同，整篇论文只剩工程集成。
- 逻辑强度：3/10。

## Round 1 — Rebuttals

### ARG-C75A

承认 dynamics context 破坏标准 SF 重组假设，但可将 `psi` 本身也 condition on context，并用 online
update 纠正。残差容量可以正则化，GPI 可限制在同一 context 下。方案因此仍可保留，但原 88 小时
内完成所有 head、消融、三 seed 和盲测的断言缺乏吞吐证据。

### ARG-F74F

接受“相同 descriptor、不同 N5”的反例。修正为 QDAC 式双路径：`Q_task` 从 evaluator-admitted
脱敏确认 receipt 学任务质量，`Psi_beh` 从 target-free receipt 学真实行为后果；actor 更新同时包含
task value、context-conditioned behavior value 和 safety cost。SF 不替代 task critic。泛化声明拆为：
reward-preference 重组、已见 context 插值、held-out dynamics context 适应，三者分别验证。

### ARG-8D0C

承认普通安全 SAC 缺少算法新颖性。它只能作为实施基线和 fallback controller，不能作为当前论文
主方法。

## Round 1 — Judgment

| Judge | ARG-C75A | ARG-F74F | ARG-8D0C | strongest |
| --- | ---: | ---: | ---: | --- |
| A：逻辑一致性 | 5 | 8 | 5 | ARG-F74F |
| B：证据与可证伪性 | 4 | 8 | 4 | ARG-F74F |
| C：实践可行性 | 3 | 7 | 8 | ARG-8D0C |

未收敛：ARG-F74F 的泛化协议、训练吞吐和最小实现仍需具体化。

## Round 2 — Critiques

### ARG-C75A

把 `psi` condition on dynamics context 能提高拟合，却不恢复标准 successor-feature 的跨 MDP 理论；
再保留 GPI、residual 和 uncertainty head 会造成四套补偿机制。没有直接先例证明它们能在一个原生
多机数据集上共同稳定训练。反例仍是 residual 或 context encoder 记住 geometry。强度 4/10。

### ARG-F74F

修订后的分解与 QDAC/安全 actor-critic 有先例，但必须防止把标准组件组合冒充创新。创新应只落在
receipt-grounded joint-option successor critic 和 planned-to-realised 因果校准上。训练计划还必须
先跑可枚举 toy SMDP、离线 receipt overfit 和跨 context leave-one-block-out；这三关未过不能进入
三 seed native 训练。强度 8/10。

### ARG-8D0C

作为 baseline 合理，作为主论文仍不满足创新要求。强度 4/10。

## Round 2 — Rebuttals

### ARG-C75A

无法给出在当前窗口内同时证明 GPI、多 head、residual 和 uncertainty head 独立贡献的预算证据，
同意它们不应全部成为投稿必要条件。

### ARG-F74F

接受收缩边界。最终核心更新为：

```text
Psi_beh(c_d,x,o) <- realised target-free phi receipt
Q_task(c_d,x,o)  <- evaluator-admitted delta-confirmation return
Q_cost^k(c_d,x,o)<- collision/guard/communication/return costs
J_pi = E[alpha log pi - Q_task - beta(c_r)^T Psi_beh
         + lambda^T(Q_cost-b) + kappa * U_beh]
```

其中 `c_r` 只表示任务偏好/预算，可做线性重组；`c_d` 表示 visibility、communication、prior error、
fault 等 dynamics context，必须进入 critic，并通过 held-out block 与任务内在线更新验证，不能声称
理论零样本 GPI。主线取消 learned residual 和多-head GPI；uncertainty 只作保守惩罚和 OOD 拒绝，
其收益单独消融。执行顺序改成三道 admission：toy optimum、receipt overfit、leave-one-context-out。

### ARG-8D0C

接受作为 B5/B6 学习基线，不再竞争主方案。

## Round 2 — Judgment

| Judge | ARG-C75A | ARG-F74F | ARG-8D0C | strongest |
| --- | ---: | ---: | ---: | --- |
| A：逻辑一致性 | 5 | 9 | 5 | ARG-F74F |
| B：证据与可证伪性 | 4 | 9 | 5 | ARG-F74F |
| C：实践可行性 | 4 | 8 | 8 | ARG-F74F |

收敛：ARG-F74F 三项均不低于 8，关键反例已有 Gate，其他立场无未回答反驳。
