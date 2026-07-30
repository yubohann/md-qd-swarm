# 方法最终路线匿名对抗论证

> **历史覆盖通知：** 本文保留原始盲评证据，不得执行其 BCRR winning argument 或“no-QD 相当即删 QD”的停止条件。最新方案见 `../../docs/自有方法权威科研执行计划.md`：QD+RL/RFG 固定为当前主链，问题按 `PAUSE_CURRENT_RUN → DIAGNOSE → ADJUST` 处理，首个多轮周期后仍未解决进入 `USER_REVIEW_REQUIRED`，不自动冻结、降级或回退。

问题：在时间、计算资源和现有代码基础受限的条件下，哪条路线最可能形成一套有现实问题基础、单一理论核心、可公平反证且适配变量无人机群三维搜索的方法？

参数：4 个可证伪立场，最多 4 轮；至少 2 轮。收敛要求为胜出立场在逻辑、证据、可实施性三类盲评均不低于 8/10，且没有未回答的关键反驳。

## 初始匿名立场

### ARG-73C1

旧方法已经具有 receipt-grounded successor features、安全成本 critic、可变时长 SAC、ActionToken 和 realised-QD；最省时的方案是保留该内核，只把固定四机与 RiverMark 路线改成变量机群、故障上下文和 AeroCityBench 三维机会点。

可证伪条件：如果这些模块的组合已被相邻工作覆盖，或主要性能增益可由普通 SAC/graph policy 解释，则该路线不能成为独立论文方法。

### ARG-B20E

MIQD 已建立 QD-MARL 的强可复现实验骨架；最稳妥的路线是 clean-room 复现 MIQD，把 MAMuJoCo 固定二智能体扩展到变量无人机群、故障和搜索任务，并以更好效果作为贡献。

可证伪条件：如果扩展只增加任务和模块，没有新的形式化对象、保证或不可由简单 repair 层得到的效应，则该路线只是增量应用。

### ARG-4FD8

当时的立场是建立 BCRR（Belief-Conditioned Responsibility Repertoire）：唯一核心为部分可观测 agent deletion 下，可组合三维搜索责任 repertoire 的 deletion stability 与 reallocation regret；并曾主张由公平 kill baselines 决定删除 QD 或停止。该自动裁决现已失效，仅保留为历史论证；当前 QD+RL/RFG 的问题必须按文件顶部覆盖通知进入调整与用户审查。

可证伪条件：若 responsibility 无法定义为任务中自然存在的对象、理论退化为标准次模贪心界，或 no-QD library/graph policy 解释全部收益，则 BCRR 失败。

### ARG-91A6

现有 CARE、fault-tolerant MRTA、动态团队 MARL 和 graph/message dropout 已足以支撑变量机群故障恢复；QD 增加离线构建与在线选择成本。应采用 health-belief + permutation-equivariant graph policy + greedy/auction reassignment，放弃 repertoire。

可证伪条件：若在相同 interactions、参数量和 wall-clock 下，一个结构化 repertoire 能在多个删除上下文显著降低 reallocation regret 和恢复时延，且收益超过构建与切换成本，则无 QD 路线不足。

## Round 1 — Critiques

### 对 ARG-73C1

- 最强假设：旧组件已经共同指向一个新问题。该假设不成立；QDAC/DCRL 已覆盖 descriptor-conditioned QD-RL，Uncertain-QD/Extract-QD 覆盖不确定归档，MIQD 覆盖团队策略 QD，SF 与安全 critic 也分别成熟。
- 最弱环节：从“代码存在”跳到“理论创新存在”。receipt-grounding 是严谨执行合同，不自动成为算法理论。
- 反例：在相同候选池上，普通 discrete SAC + cost mask 与 realised-QD 获得同等 recall；旧方法即使能跑也没有方法主效应。
- 逻辑强度：4/10。

### 对 ARG-B20E

- 最强假设：更困难的新任务和更高效果足以构成研究创新。效果领先是必要证据之一，但不是理论差异的替代。
- 最弱环节：MIQD 档案保存固定 team policy，直接删除成员会改变输入维度、协调结构和 descriptor；“加 fault context”没有说明如何投影或重组。
- 反例：MIQD 加 agent dropout，再接一个公开的 auction reassignment，就达到同样性能；新增方法被简单组合包含。
- 逻辑强度：5/10。

### 对 ARG-4FD8

- 最强假设：三维搜索责任是自然、可组合且足够低维的对象。若责任是人为切分的 latent code，整个理论只是为了 QD 发明描述符。
- 最弱环节：候选下界可能只是“α 近似 repair + belief 误差”的代数相加，不能证明 repertoire 必要。
- 反例：单调次模覆盖与简单容量约束下，每次故障后重新运行 greedy 已有近似保证，不需要 repertoire。
- 逻辑强度：7/10。

### 对 ARG-91A6

- 最强假设：重新优化足够快且单一策略能覆盖所有故障上下文。通信分裂、延迟 health belief 和强 switching cost 下，该假设可能失败。
- 最弱环节：把“QD 可能不必要”提前写成“QD 必然无用”，缺乏同预算实验。
- 反例：若多个高质量责任分解在不同 relay 删除情况下互补，预构建的紧凑 codes 能比故障后从头优化更快恢复。
- 逻辑强度：7/10。

## Round 1 — Rebuttals

### ARG-73C1

接受旧组件不能共同构成主创新。将主张缩小为工程复用路线，但这也等于承认它不适合作为论文身份。若继续，必须通过 no-SF、no-QD、ordinary SAC 和 matched-wall-clock 消融；不能保留 CCUQD 名称。

### ARG-B20E

接受“MIQD + fault”过薄。可以把 MIQD 作为兼容复现和强基线，而不是最终方法。其 fragment BD 与 critic 对齐思想仍可用于局部责任信用，但固定 team-policy archive 必须重构。

### ARG-4FD8

当时接受责任自然性与 QD 必要性是两个独立门，并要求责任来自 evaluator-independent 的 region/height/opportunity/relay/负载结构，不含目标或故障真值；理论同时计入离线 repertoire cover、belief error、通信可达和 switching cost。原文曾写“若 repertoire 只复制 greedy 的质量界就停止”；该自动规则现已失效，只保留为历史反证信号，当前处理必须进入调整与用户审查。

### ARG-91A6

坚持它是必要的最简解释。允许在 BCRR 通过 kill test 前作为默认基线；但不能在没有实验时提前删除 QD，因为层级 QD 损伤恢复已表明 repertoire 可降低在线恢复搜索成本，尽管该证据不直接覆盖团队成员删除。

## Round 1 — Judgment

| 盲评维度 | ARG-73C1 | ARG-B20E | ARG-4FD8 | ARG-91A6 | 最强立场 |
| --- | ---: | ---: | ---: | ---: | --- |
| Judge A：逻辑一致性 | 4.5 | 5.5 | 7.7 | 7.4 | ARG-4FD8 |
| Judge B：证据与可证伪性 | 5.0 | 6.5 | 7.3 | 7.6 | ARG-91A6 |
| Judge C：可实施性 | 7.0 | 6.0 | 7.0 | 8.0 | ARG-91A6 |

收敛检查：未收敛。ARG-4FD8 尚未回答“repertoire 相比故障后重新优化的非平凡作用”与资源成本问题；ARG-91A6 尚未解释复杂上下文下单策略和即时重优化的上限。

## Round 2 — Critiques

### 对 ARG-73C1

- 即便降级为工程复用路线，旧 RB-SF-SAC 对每条 transition 逐条建 tensor、重复多头 forward，process boundary 每次决策启动子进程，Isaac 每 job 重建 stage；它既不是最省时实现，也不是安全的直接复制对象。
- 反例：向量化 shared-trunk critic 与持久 worker 在不改变算法语义时获得同等结果和更低 wall-clock，说明保留旧实现本身没有价值。
- 逻辑强度：3/10。

### 对 ARG-B20E

- MIQD 仅在 2-agent MAMuJoCo、足部接触 2/4 维 BD 上比较 QD-score、coverage、max fitness；没有变量团队、故障可观测性、安全、通信、在线 repertoire 选择或资源公平报告。
- 当前未找到可验证官方代码；clean-room 复现首先要消耗时间核对 MATD3、MINE、team CEM 和 subset crossover，不能把复现成本假装为捷径。
- 反例：在 MIQD 复现尚未通过原任务对照时直接迁移搜索任务，效果差异无法归因。
- 逻辑强度：4/10。

### 对 ARG-4FD8

- 修订后仍可能有两个主问题：health belief 与 repertoire stability。若二者并列创新，会重回模块融合。
- 为避免这一点，belief 必须作为信息条件和误差项，主定理对象仍是 responsibility repertoire；故障诊断器可替换并单独报告，不把诊断网络本身写成贡献。
- 另一个风险是 archive 保存整套团队网络，导致 N 变化时不可组合、存储爆炸。必须只保存责任 code/prototype/小型 adapter，共享 set-policy 解码。
- 逻辑强度：8/10（修订后）。

### 对 ARG-91A6

- 该路线有最强奥卡姆优势，但它没有回答：在严格在线 deadline、通信分裂和多个近似同质幸存者下，重新 auction/greedy 的 switching 与通信成本是否比 repertoire 选择高。
- 反例：两个 nominal 质量相同的责任分解分别依赖不同 relay；删除其中一架后，一个分解保留连通、另一个产生大面积 orphan。单一 nominal-optimal policy 不提供该互补性。
- 逻辑强度：7/10。

## Round 2 — Rebuttals

### ARG-73C1

承认失去论文身份和效率优势。最终仅请求保留通过 admission 的 ActionToken、receipt、guard、failure ledger、部分单测与可向量化学习模块，不再作为候选主路线。

### ARG-B20E

承认应成为强基线与设计来源。正确顺序是先 clean-room 复现其 MAMuJoCo 结果和消融，再把 fragment-credit 机制移植进共同 BCRR/MIQD-compatible adapter；不得称为官方复现，也不得用 AeroCityBench 迁移结果替代原任务复现。

### ARG-4FD8

进一步收窄为一个核心：**belief-conditioned deletion stability of a composable responsibility repertoire**。belief 不是第二创新，而是方法必须遵守的部分可观测输入；误差只进入界与压力测试。算法仅学习/选择责任 code，共享 set-equivariant actor 解码；删除投影产生 orphan responsibility，受容量和通信约束的 repair 最小化质量缺口与 switching cost。理论义务不是证明普通 RL 收敛，而是证明在明确次模覆盖、容量与连通假设下，修复解相对 deletion-aware optimum 的下界，并给出 repertoire approximation、belief error 和 switching penalty 的独立退化项。通信断裂或剩余容量不足时必须给出无解条件。

QD 的净价值由两个量机械判断：相对 no-QD library/online greedy 的最坏删除上下文 reallocation regret 改善，以及扣除 construction/re-evaluation/selection 成本后的恢复收益。任一不成立即删 QD。

### ARG-91A6

接受作为 BCRR 的首要 kill baseline，而不是预先裁决。若 BCRR 不能在同 environment interactions、同网络容量、同候选与同 wall-clock 上击败该路线，最终论文应改成无 QD 的 fault-aware responsibility repair，或停止方法论文。

## Round 2 — Judgment

| 盲评维度 | ARG-73C1 | ARG-B20E | ARG-4FD8 | ARG-91A6 | 最强立场 |
| --- | ---: | ---: | ---: | ---: | --- |
| Judge A：逻辑一致性 | 3.5 | 5.0 | 8.8 | 8.0 | ARG-4FD8 |
| Judge B：证据与可证伪性 | 5.5 | 7.0 | 8.4 | 8.1 | ARG-4FD8 |
| Judge C：可实施性 | 6.5 | 5.5 | 8.1 | 8.6 | ARG-91A6 |

收敛检查：收敛。ARG-4FD8 三类评分均不低于 8，且关键反驳已转化为明确的 novelty gate、kill baselines、成本合同和停止条件。该评分只支持“最值得执行的可证伪假设”，不证明论文创新已经成立。
