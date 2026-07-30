# 路线对抗论证：BCRR、旧方法与连续演化方案

> **历史覆盖通知：** 本文完整保留当时论证，不能作为当前执行命令。其“由 no-QD/kill baseline 决定是否保留 QD”的裁决已被覆盖；当前固定 `realised-QD + RL` 主链，RFG 为链内改进。问题按 `PAUSE_CURRENT_RUN → DIAGNOSE → ADJUST` 处理，首个调整周期后仍未解决进入 `USER_REVIEW_REQUIRED`，不自动停止、降级、冻结或回退。

问题：BCRR 的主要机制已有大量近邻时，是否应以 BCRR 替换旧 `realised-QD + RB-SF-SAC`，AeroCityBench 是否需要随之改向，以及下一步应怎样做？

证据截止：2026-07-29。以下论证只使用匿名 ID；身份映射在论证结束后单独揭示。

## 初始可证伪主张

### ARG-9149

应停止以旧 `RouteCandidate` 为中心的方法，独立实现 BCRR。若在相同 health evidence、交互预算和恢复 deadline 下，责任 repertoire 不能同时优于 graph policy + greedy/auction repair 与 GRIT/RCM 类方法，则该主张被否证。

### ARG-2C52

应保留旧方法的完整科研身份，只把它移植到 AeroCityBench；故障后重新生成或重新选择完整联合路线已经足够。若固定团队候选无法在变量 `N`、未知故障身份和删员后恢复中保持公平竞争力，则该主张被否证。

### ARG-7B43

应把旧方法作为母体连续演化：保留 receipt-grounded realised-QD、RB-SF-SAC、安全 critic、ActionToken 和在线候选机制，只把候选表示从“路线主导、责任附属”分解为 `ResponsibilityAssignment -> RouteRealization`，再加入最小 health-belief 与 projection/repair 插件。若这一最小分解不优于原旧方法、no-QD library、graph policy + repair、GRIT/RCM 类基线，或净收益小于构建和切换成本，则撤销责任 repertoire，不强保留 BCRR 名称。

## Round 1 — Critiques

### 对 ARG-9149 的批判

- 最强假设：BCRR 的联合结构足以构成独立方法，而不是已有模块的并列组合。
- 最弱环节：set/graph encoder、role/responsibility、fault belief、deletion-resilient allocation、orphan repair、repertoire、在线选择均有成熟近邻；没有证据说明从零实现会获得比旧 receipt/QD 基础更强的可归因收益。
- 反例：一个 permutation-equivariant graph policy 接收 heartbeat 和通信图，配合 greedy/auction repair，达到相同 resilience AUC，且训练和恢复更快。此时 BCRR 的 QD repertoire 只增加成本。
- 代码反证：旧实现并非只有“整套路线”。`RouteCandidate` 已包含每机区域子任务和通信事件；运行时已有 rolling belief、active-fleet 进度和 partial-team recovery。完全重建会重复已有设施。
- 逻辑强度：5.8/10。

### 对 ARG-2C52 的批判

- 最强假设：旧完整联合路线候选足以吸收团队规模和故障变化。
- 最弱环节：`ContextualOnlineQDRL.select()` 明确要求候选路线数等于当前 `fleet_size`；archive entry 保存完整 `RouteCandidate`。中途删除成员后，旧 elite 很难直接投影到 survivor set。
- 反例：八机候选中承担唯一 relay 的无人机失联；仅删除其路线会导致通信图断裂，整套重选又丢弃七架幸存机的有效责任和已执行进度。
- 科研问题：`QD + RL + SF + multi-agent + failure` 已与 MIQD、QDAC、DCRL、UQD、安全 RL 等高度重叠，不能作为单一理论贡献。
- 逻辑强度：6.4/10。

### 对 ARG-7B43 的批判

- 最强假设：责任因子化是必要且可从旧实现低风险增量获得的。
- 最弱环节：现有 `agent_region_subtask_ids` 可能只是标签，没有可组合语义；把标签升级为责任对象可能仍需重写 candidate ABI、decoder、archive 和训练数据。
- 反例：旧 rolling-frontier emitter 在每次故障后用 active-fleet 重新生成候选，与显式责任投影同样快，性能相同；责任层便是冗余中间表示。
- 理论风险：如果理论只证明 set equivariance、普通 deletion bound 或 repair 近似界，就仍被已有工作覆盖。
- 逻辑强度：7.7/10。

## Round 1 — Rebuttals

### ARG-9149 回应

接受六个模块均有近邻，也接受不能把普通 deletion-resilient bound 当创新。主张收窄为：先只实现形式化/toy BCRR，不立即移植到 Isaac；只有 health-belief error、跨 survivor-set code projection 和 switching cost 的联合结果超出 RCM/GRIT/动态团队策略时，才继续。这个收窄降低风险，但也承认 BCRR 目前只是研究假设，尚不足以替换旧母体。

### ARG-2C52 回应

承认完整 `RouteCandidate` 的固定 fleet 约束和场景绑定是真问题。可在故障后重新生成完整候选，但这会把“已有进度保留”和“快速恢复”变成经验问题。主张改为先把旧方法作为外部/开发基线，而非原样作为最终方法；如果旧方法已足够，则不新增责任层。

### ARG-7B43 回应

接受责任标签目前不等于可组合责任。因此首个增量不是神经网络或 QD，而是纯数据模型和确定性投影：把候选拆为稳定、目标真值无关的责任分配，以及场景特定路线实现。只有 toy 中能验证投影保持未受影响责任、显式产生 orphan、降低相对全量重规划的恢复时间，才进入学习阶段。这样旧系统提供对照和执行链，新增部分也可单独删除。

## Round 1 — Judgment

### Judge A：逻辑与内部一致性

- ARG-9149：6.5/10。收窄后自洽，但“替换旧方法”的初始结论已失去支撑。
- ARG-2C52：7.0/10。承认固定 fleet 缺陷后可作为强基线，不能单独承担最终方法身份。
- ARG-7B43：8.4/10。新增对象、保留对象和停止条件边界清楚。
- 最强：ARG-7B43。

### Judge B：证据质量与可证伪性

- ARG-9149：6.8/10。文献空隙只是“未找到完整组合”，不是新颖性证明。
- ARG-2C52：7.4/10。代码成熟度证据强，但正式多 seed/盲测证据不足。
- ARG-7B43：8.2/10。直接利用代码中的责任雏形，并以强近邻作为 kill baselines。
- 最强：ARG-7B43。

### Judge C：实践适用性

- ARG-9149：5.9/10。从零实现成本最高，且 AeroCityBench runtime 尚未完成。
- ARG-2C52：8.0/10。最快形成可运行基线，但无法独立解决跨 `N` 复用。
- ARG-7B43：8.8/10。能先复用旧执行链，又允许用反证停止新增复杂度。
- 最强：ARG-7B43。

## Round 1 — Convergence Check

ARG-7B43 暂时领先，但尚有两个未回答问题：责任因子化是否真的比 active-fleet 全量重生成更快；AeroCityBench 是否为故障适应提供了合法训练/开发数据。未收敛，进入第二轮。

## Round 2 — Updated Claims

### ARG-9149

BCRR 只应作为独立、低成本的 M0 理论探针；在联合空隙和 repertoire 净收益得到证据前，不应成为工程主线或迫使 benchmark 改向。

### ARG-2C52

旧方法应先成为 truth baseline：完成 AeroCityBench/外部任务适配和 matched-budget 测试，用它判断 realised-QD、SF 和在线重生成分别是否有效；任何责任改造都必须超过这一基线。

### ARG-7B43

采用“benchmark 独立 + 旧方法母体 + 最小可拔插责任因子”的连续演化路线。benchmark 只补齐方法无关的 fault-development/health-evidence ABI；方法端按 `legacy truth baseline -> deterministic factorization -> belief repair -> optional repertoire learning` 逐门推进，名称和 QD 身份由结果决定。

## Round 2 — Critiques

### 对 ARG-9149 的批判

- 该主张已从“独立替换”退化为 novelty probe；作为研究管理策略合理，但无法回答最终方法如何利用现有代码。
- M0 形式化若不绑定旧候选和真实 benchmark ABI，容易在抽象次模 toy 上重复已有理论。
- 逻辑强度：7.2/10。

### 对 ARG-2C52 的批判

- 把旧方法先做成 truth baseline 是必要的，但 AeroCityBench 当前没有 Isaac fault runtime、health observation 和正式 evaluator，直接移植会把 benchmark 未完成问题误判为方法失败。
- 仅做 baseline 不能解决论文的单一新对象；也不能证明责任因子化没价值。
- 逻辑强度：7.8/10。

### 对 ARG-7B43 的批判

- 最大风险是范围膨胀：旧 RL/QD、责任 decoder、belief filter 和 repair 同时存在，仍可能变成“理论大融合”。
- 必须规定每门只加入一个新自由度，并把 SF、QD、belief learning 分别设为可删除设施；否则连续演化只是模块堆叠的委婉说法。
- benchmark 的 train/validation 当前故障 profile 都是 `none`，若不增加公开、祖先隔离的 resilience-development 协议，任何故障自适应方法第一次遇到故障便是 blind test，不公平也不可训练。
- 逻辑强度：8.3/10。

## Round 2 — Rebuttals

### ARG-9149 回应

当时接受 M0 必须以旧候选 ABI 和 AeroCityBench public observation 为边界，不做脱离实现的抽象定理，并曾写成“只得到标准删除界则停止”。该机械停线规则现已失效；若未来重新审查 BCRR，只登记理论主张当前未通过并提交用户审查。

### ARG-2C52 回应

接受移植必须等待 benchmark 最小 runtime slice，而不是用未完成环境训练。旧方法可先在已有外部任务和 synthetic candidate toy 上验证 archive、SF、active-fleet 和重生成成本，再接 AeroCityBench public development slice。

### ARG-7B43 回应

明确四个防膨胀约束：

1. `ResponsibilityAssignment -> RouteRealization` 是唯一候选结构变化；
2. health belief 先用校准的非学习过滤器，不能并列成第二贡献；
3. repair 先用确定性 greedy/auction/GRIT-style 算子，学习式 repair 后置；
4. QD repertoire 只有在 no-QD library 和全量重生成下仍有净收益才保留，SF 只有在 No-SF 消融中有独立收益才保留。

同时，AeroCityBench 不为该方法定制地图、目标或指标，只新增所有 fault-adaptive baseline 都可使用的公开 `resilience_dev` 机制、health evidence ABI 和不重叠 ancestor/seed。正式 `test_resilience` 继续隔离。

## Round 2 — Judgment

### Judge A：逻辑与内部一致性

- ARG-9149：7.5/10。适合作为停止条件，不再是完整路线。
- ARG-2C52：8.1/10。truth baseline 角色明确，但缺少最终方法对象。
- ARG-7B43：9.0/10。单一表示变化与可删除设施消除了大融合歧义。
- 最强：ARG-7B43。

### Judge B：证据质量与可证伪性

- ARG-9149：7.6/10。能被标准删除界直接否证。
- ARG-2C52：8.4/10。现有代码提供可靠起点，但科研新颖性证据不足。
- ARG-7B43：8.8/10。文献近邻、旧代码边界、benchmark 缺口和 kill baselines 形成闭环。
- 最强：ARG-7B43。

### Judge C：实践适用性

- ARG-9149：7.0/10。成本受控，但不能直接交付方法。
- ARG-2C52：8.5/10。近期最可运行，长期跨 `N`/删员能力受限。
- ARG-7B43：9.2/10。阶段顺序可在每个 gate 停止，最大化代码复用且不牺牲反证强度。
- 最强：ARG-7B43。

## Round 2 — Convergence Check

ARG-7B43 获得三位评审均不低于 8/10，且关于工程成本、已有近邻、benchmark 公平性与模块膨胀的反驳均已回答。路线裁决收敛；方法性能和理论新颖性本身尚未成立。
