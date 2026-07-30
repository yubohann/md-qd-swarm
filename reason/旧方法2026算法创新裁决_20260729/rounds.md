# 匿名多轮论证记录

> **历史覆盖通知：** 本文保留 RFG 新颖性审查证据，但其“RFG 单独主线”和“no-QD 相当即删 QD”结论已失效。当前 QD+RL 固定为主链，RFG 是其中的经验复用改进；问题按 `PAUSE_CURRENT_RUN → DIAGNOSE → ADJUST` 处理，首个调整周期后仍未解决进入 `USER_REVIEW_REQUIRED`，不自动停止、降级、冻结或回退。

日期：2026-07-29

状态：`EVIDENCE REVIEW / NOT AN ACTIVE METHOD DECISION`

## 论证问题

在不修改 AeroCityBench 权威科研执行计划、不读取 blind/private truth、尽量继承旧 `RB-SF-SAC + realised-QD` 的前提下，哪一种 2026 算法路线同时最有任务价值、实现可行性和可辩护的新颖性？

所有候选必须接受下列反证：已有 2026 方法是否已经覆盖核心机制；是否只有“换网络/换 critic”；是否能在带场景、可复现的外部 benchmark 上先验证；是否会伪造未执行路线的训练标签；是否能在 matched budget 下击败简单基线。

## 匿名立场

- `P1`：维持当前 active 的 MIQD 直接改进，继续做 realised descriptor/cost 置信约束的 archive-neighbor backup。
- `P2`：把旧 critic 直接替换成 QDHUAC 风格的 target-free distributional high-UTD critic，以样本效率作为主要创新。
- `P3`：把旧完整联合路线拆成可核验片段，建立候选—片段图；一次执行只用真实 fragment receipt 更新已执行且可证明共享的片段，并用带交互残差的不确定组合评价其他候选。暂称 RFG-SAC。
- `P4`：放弃旧候选级路线选择，直接以 Dec-MARVEL/C²-Explorer 为母体，再加入 QD archive 或故障模块。

## 第一轮：各自最强论证

### P1

MIQD 是最直接的 2026 QD-MARL 母体，继续研究 archive-neighbor backup 不需要改变研究对象，且已经有 MAMuJoCo、QDAC、QSIM、REDQ/TQC 等清晰基线。它的主要优势是算法定义集中，能先在低成本任务上得到证据。

自我暴露的弱点：MIQD 没有可验证官方代码，和 AeroCityBench 的三维候选路线、FoV/LOS、可变时长及原生 receipt 距离很远；即使在 MAMuJoCo 成功，也不能自动说明城市搜索中的 planned-to-realised 问题成立。

### P2

QDHUAC（GECCO 2026）明确指出 QD 的环境步数成本和 target tracking lag，并通过分布式 critic、混合归一化和 high UTD 在 QDax/Brax 上提高样本效率。昂贵 Isaac rollout 正是旧方法的现实瓶颈，因此 target-free high-UTD 看似最直接。

自我暴露的弱点：这会把 QDHUAC 已经发表的主机制移植到多无人机，难以声称算法创新；QDHUAC 当前没有核到官方方法仓库，而且其 critic 面向连续控制和 DNS population，不等价于离散、可变候选、带 cost/SF 的 SMDP。高 UTD 还会显著增加 wall-clock，不能把少环境步数等同于更快。

### P3

旧代码最独特的资产不是普通 SAC，而是 ActionToken—native receipt—realised descriptor 的证据链。当前一次 receipt 只绑定一条完整 joint route，但候选路线常共享入口、通道、观察位和部分 agent 子路径。若把联合路线显式分解为 canonical fragments，一次昂贵执行可为多个候选的“确实共享部分”提供训练证据，而无需给未执行后缀制造伪 reward。

候选—片段二部图同时修复 mean pooling 丢失候选关系、完整 joint route 随 N 爆炸、静态 behavior preference 和 receipt 直接投影重复计权等问题。C²-Explorer 提供 connectivity-aware task units，STEP 提供可变候选集与偏好条件选择，VORL 证明 allocation/execution fidelity 是现实痛点，DTAPP-IICR 提供三维时空 conflict graph 压力场景；但这些工作没有发现等价的“由可审计 fragment receipt 门控的部分 Bellman/SF 更新”。

自我暴露的弱点：若候选间共享片段很少，或跨机碰撞、通信和信息增益使回报强非加性，片段分解会产生严重偏差；hierarchical RL、options、factored value functions、successor features 和 hindsight/counterfactual replay 都是强近邻。精确词检索零结果不构成新颖性证明。

### P4

C²-Explorer 是 IROS 2026 条件接收、Apache-2.0、完整 ROS/MARSIM 工程；Dec-MARVEL 直接覆盖有限 FoV、无通信、预算和 `N={2,4,8}`；SDLW 有 MIT 代码、固定 IR-SIM 依赖、三类 arena 和测试；DTAPP-IICR 有三维动态城市及论文复现实验脚本。从这些方法出发最接近 AeroCityBench，也最容易得到场景结果。

自我暴露的弱点：这会抛弃旧 RB-SF-SAC/receipt/realised-QD 的积累；“C²-Explorer + RL/QD”或“Dec-MARVEL + QD”只是应用组合。Dec-MARVEL 未找到官方代码，VORL 和 QUARTZ 的仓库目前只有 README；4DPlanning 又不是未知环境搜索。它更像换母体，不符合“保证旧方案创新性”的目标。

## 第一轮交叉质询

### 对 P1

- 质询：若三维 route candidate 根本不需要 archive-neighbor backup，MAMuJoCo 的正结果有何外部意义？
- 回答：只能作为算法组件证据，不能作为 AeroCityBench 方法成立的证据。
- 裁决影响：保留为独立 QD 外层对照，不宜继续独占主线。

### 对 P2

- 质询：去掉 target network、改成 C51 和高 UTD 后，剩余贡献是否只是 QDHUAC 复现？
- 回答：是。除非能证明离散候选/SMDP 特有的新结果，否则不能作为唯一创新。
- 裁决影响：降为加速/critic 消融，不作主身份。

### 对 P3

- 质询：把一条路线的 receipt 传播给另一条未执行路线，是否是科研作弊？
- 回答：若传播完整候选 reward，是作弊；允许的版本只更新两候选中实例 ID、时间窗口、动作模式和源观测均可核验重合的已执行 fragment。未执行片段没有监督，候选总值必须保留其不确定性与交互残差。
- 质询：这是否又变成 BCRR？
- 回答：不是。fragment 是执行路线/观察动作的可审计片段，不是搜索责任；不研究 agent deletion 后的责任修复，也不把 health belief 作为主机制。
- 裁决影响：只有“证据门控的部分经验复用”可作候选核心，其余组件均降为设施。

### 对 P4

- 质询：如果直接采用 C²-Explorer，为什么还需要旧方法？
- 回答：没有充分理由。C²-Explorer 应作为候选生成器、环境与强基线，不应取代自有算法身份。
- 裁决影响：不选为主线。

## 第二轮：用 2026 近邻逐项拆解

| 拟用机制 | 2026 直接近邻 | 被覆盖的部分 | 仍可能剩余的部分 |
| --- | --- | --- | --- |
| connectivity/task graph | C²-Explorer | 连通性感知任务单元、邻接连续性惩罚、有限通信分配 | 不能声称图表示或连续性是原创 |
| preference-conditioned variable candidate policy | STEP, ICRA 2026 | Transformer、自/交叉注意力、动态偏好、候选数泛化 | 不能声称 preference/set Transformer 是原创 |
| action similarity backup | QSIM, ICAPS 2026；SAVGO 2026 | 相似动作加权 target、动作价值几何 | 不能用 learned similarity 传播本身作创新 |
| distributional high-UTD QD | QDHUAC, GECCO 2026 | target-free C51、混合归一化、高 UTD、QDax/Brax | 不能以“QD + distributional critic”作创新 |
| full-gradient SF | FG-SFRQL, 2026 | full MSBE、SF/GPI 稳定性与迁移 | 不能以改 SF 梯度作主创新 |
| execution fidelity recalibration | VORL-EXPLORE 2026 | allocation/execution coupling、在线自监督 fidelity | 不能声称首次用执行结果校准规划 |
| quality-adaptive workload redistribution | QUARTZ, IROS 2026 | TSDF-quality 信息增益、局部离散、失衡触发的全局稀疏重分配 | 不能以质量自适应或 workload repair 作主创新；其代码当前未释放 |
| minimal-sensing/no-communication exploration | SDLW, IROS 2026 | 自适应 Lévy walk、常数复杂度、三类可复现场景 | 作为“简单方法已经够用”的 kill baseline，不是 RFG-SAC 新组件 |
| large-scale 4D route conflict handling | DTAPP-IICR, AAMAS 2026 | temporal NFZ、异构 UAV、conflict graph、LNS、最多 1000 agents | 可作 fragment interaction 压力测试；不能声称 conflict graph 或 workload planning 首创 |
| history-conditioned safe selection | Latent Q-Barrier、action-conditioned risk gating, 2026 | history context、remaining budget、candidate filtering/soft weighting、ensemble risk | 不能声称 history/risk gate 是原创 |
| exact receipt-provenance partial fragment backup | 本轮精确 arXiv/GitHub 查询为 0 | 未发现单篇 2026 工作完整覆盖 | 仍需扩大同义词、引用图和非 arXiv 查重；零结果不是证明 |

第二轮后，P3 被压缩为一个核心：

> 在多个联合路线候选共享可审计执行片段、而整条路线执行昂贵且结果有偏差时，能否用 fragment receipt 门控的部分经验复用，提高环境样本效率与 realised-outcome 校准，同时不向未执行片段泄漏伪标签？

关系图、偏好条件、分布式 critic、SF、QD archive 和安全 guard 都是实现该核心或做对照的组件，不分别声称首创。

## 第三轮：失败情形与最小反例

### P3 的最强反例

1. 两条路线虽然几何前缀相同，但到达时间不同，动态障碍/通信拓扑不同，fragment outcome 不可交换。
2. 单个 agent 片段的观测收益取决于其他 agent 同时覆盖，回报强非加性。
3. source observation 只能证明本路线看到了什么，不能证明另一路线在不同姿态也会看到相同目标。
4. 候选生成器产生高度不同的路线，共享率过低，图构建和分布 critic 只有额外开销。
5. 普通 Transformer + distributional critic 已获得全部收益，fragment receipt propagation 没有独立贡献。
6. SDLW 这类无通信轻量控制器在相同传感、场景和 wall-clock 预算下已达到相同性能，复杂候选学习没有必要。
7. DTAPP-IICR 的显式 conflict graph/LNS 已解释路线组合与交互问题，学习 residual 没有独立收益。

### 约束后的可接受定义

- exact instance fragment 只由真实 `ActionToken` 的实际时间区间、applied path、observation mode、姿态区间和 receipt provenance 定义；不能仅凭 embedding 相似认定共享。
- 共享监督只覆盖 additive fragment outcome；碰撞、通信、重复覆盖等跨片段作用进入显式 interaction/residual head。
- 未观测 fragment 的 epistemic uncertainty 不得被共享片段的低方差错误冲掉。
- 正式评价必须同时报告 prediction calibration、negative transfer、shared-fragment ratio、interaction residual 和 wall-clock。

### 第三轮裁决变化

P3 从“建议主方法”降为 `GO TO M0 ONLY`。只有 exact/learned factorization toy、MARVEL 外部开发和 C²-Explorer/MARSIM 场景 pilot 同时通过，才允许另行修改 active handoff。

## 三位匿名评审裁决

### J1：新颖性评审

- 首选：P3，置信度 `0.61`。
- 理由：2026 近邻已经逐个覆盖图、偏好、distributional critic、相似性和执行 fidelity；剩余可辩护部分只有 provenance-gated partial fragment update。
- 保留意见：options/factored MDP/counterfactual replay 的旧文献仍可能构成直接近邻，必须继续引用图查重。

### J2：实现与时间评审

- 首选：P3，置信度 `0.76`。
- 理由：可复用旧 ActionToken、receipt、SF/cost critic 和候选接口；先在本地 MARVEL 与 C²-Explorer/MARSIM 验证，并用 SDLW、4DPlanning 提供简单基线和结构压力测试，不需等待 AeroCityBench 完成。
- 保留意见：不能第一步就实现完整 Transformer、quantile critics、QD 和 Isaac；先做 fragment schema、toy oracle 和单头 critic。

### J3：AeroCityBench 对齐评审

- 首选：P3，置信度 `0.82`。
- 理由：可直接服务 `exploration-3d`，随后服务 `geometry-search-3d`；能遵守 FoV/LOS/dwell/source-observation binding，并对 topology/target-process/scale shift 测 realised mismatch。
- 保留意见：fault/resilience 不是第一阶段创新，不得读取真实 FaultSpec 或 failed IDs。

## 综合结论

`P3 / RFG-SAC` 获得条件性最高评分，但不是已证实创新，也不自动覆盖当前 active 路线。裁决是：

`REFORMULATE OLD METHOD -> GO TO M0 ON RECEIPT-GROUNDED FRAGMENT REUSE`

任何一条触发即停止或降级：共享片段不足；交互残差过大；伪标签泄漏；普通 Transformer/distributional/QSIM-style 基线解释全部收益；SDLW 或显式 conflict graph/LNS 已解释收益；wall-clock 无改善；精确查重发现等价方法；QD 无独立净收益。
