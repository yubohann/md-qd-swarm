# Verdict：BCRR 是否应替换旧方法

> **历史覆盖通知：** 本裁决仅说明“不应抛弃旧 QD+RL 母体”这一历史纠偏。当前路线由 `../../docs/自有方法权威科研执行计划.md` 决定：QD+RL 固定，RFG 是链内改进，BCRR 失活；正文中“消融决定删除 QD”或“任一门失败即停止新增”的旧口径不再执行。当前统一采用 `PAUSE_CURRENT_RUN → DIAGNOSE → ADJUST → USER_REVIEW_REQUIRED`，任何冻结、降级或回退需用户确认。

Rounds completed: 2

Convergence: yes；收敛的是下一阶段研究路线，不是 BCRR 新颖性、定理或性能已经成立。

## Winning Argument

ID: `ARG-7B43`（揭示：以旧方法为母体的连续演化路线）

Score: 9.0/10（三类 Round 2 均值）

Summary：不应把 BCRR 当作一片未被研究的新大陆，也不应抛弃已有 `realised-QD + RB-SF-SAC`。正确路线是保留旧方法成熟的 receipt、realised descriptor、候选级 RL、安全和在线候选设施，只将候选从“路线主导、责任附属”最小分解为 `ResponsibilityAssignment -> RouteRealization`，用可拔插 health-belief 与确定性 repair 检验跨 survivor-set 复用；QD、SF、BCRR 名称都由消融和 kill baselines 决定是否保留。

Key evidence：

- BCRR 的六类模块都有强近邻；RCM 已处理多机器人失效覆盖，GRIT 已处理 UAV 中途失效后的在线路径修复，已有工作直接研究 UAV deletion-robust target assignment，MIQD 已覆盖团队策略 QD、片段描述符与 descriptor-conditioned critic。
- 旧方法并非只保存无语义路线：`RouteCandidate` 已包含 per-agent region subtask 与 communication event；运行时已有 rolling public belief、active-fleet progress、failure receipt 和 partial-team recovery。
- 旧方法的真实结构瓶颈是 archive 保存完整固定-fleet `RouteCandidate`，且 selector 要求路线数等于当前 fleet size；这支持“最小因子化”，不支持“整套推翻”。
- AeroCityBench 的地图、三维目标、FoV/LOS/dwell、配对故障与韧性指标同时适用于旧方法和责任感知改造，无需改成 BCRR 专用 benchmark。
- AeroCityBench 当前仍是 pilot-only，缺 Isaac fault runtime、health observation、opportunity/evaluator 和 adapter；且 v0.2 train/validation 只有 `fault=none`，必须增加方法无关、与 blind test 祖先隔离的公开 resilience-development 协议。

## Minority Positions

- `ARG-9149`：BCRR 的完整组合仍可能存在窄空隙，但“未找到完全相同组合”不是独立方法成立的证据；从零重建还会重复旧设施。
- `ARG-2C52`：旧方法是必须建立的 truth baseline，工程成熟度最高；但原样 archive 与固定 fleet 候选无法充分回答未知删员、跨 `N` 复用和快速责任接管。

## Synthesis

此前把“旧方法”和“BCRR”写成二选一，是一次过度纠偏。正确关系不是替代，而是表示层的连续演化：旧方法已经有责任雏形和故障恢复设施，BCRR 中真正值得验证的仅是把责任从候选附属标签升级为可投影、可修复、可跨幸存集合复用的核心因子。该因子是否需要 QD repertoire 尚未知；普通 graph policy、no-QD library、auction/greedy repair、GRIT 和 RCM 类方法都必须能够推翻它。

benchmark 与方法必须继续隔离。AeroCityBench 不应因 BCRR 改变地图、目标真值、确认语义或 leaderboard；只应补齐任何 fault-adaptive 方法都需要的公开 health evidence、fault-development split 和公平预算接口。这样，即使责任因子化失败，benchmark 仍有独立价值，旧方法也仍能作为正式基线或继续改进。

上述“先 runtime contract、再旧方法、再责任因子化”的阶段顺序是历史 BCRR 路线，当前不执行。其“每门分开验证、不能靠大融合掩盖负结果”的原则仍有效，但任一门未通过现在只触发定位、调整和用户审查，不自动停止、删除或降级当前 QD+RL/RFG 主链。

## Confidence

High（路线裁决）；Medium（最终理论贡献）。现有代码和文献足以否定“必须从零转向 BCRR”，但责任因子化能否产生超出现有 repair/policy-library 方法的净收益，仍只能由 toy optimum、matched-budget kill baselines 和原生 fault-development 实验回答。
