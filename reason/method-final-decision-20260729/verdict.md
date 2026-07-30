# Verdict：自有方法最终路线

> **历史裁决通知：** 本文件记录第一轮盲评。其 `GO on BCRR M0–M2`、二次 `legacy-first`、`MIQD-DIRECT active` 以及“no-QD 相当即删除 QD”均已被覆盖。当前只执行 `../../docs/自有方法权威科研执行计划.md`：`realised-QD + RL` 固定主链，RFG 是链内 M0 改进，BCRR 不执行。正文中的机械停止条件仅为历史证据；当前统一采用 `PAUSE_CURRENT_RUN → DIAGNOSE → ADJUST → USER_REVIEW_REQUIRED`，任何冻结、降级或回退需用户确认。

Rounds completed: 2

Convergence: yes；收敛的是研究路线，不是尚未证明的定理或尚未运行的性能结论。

## Winning Argument

ID: `ARG-4FD8`（揭示：BCRR）

Score: 8.43/10（三类 Round 2 均值）

Summary：选择 BCRR——Belief-Conditioned Responsibility Repertoire。唯一核心是部分可观测成员删除下，可组合三维搜索责任 repertoire 的 deletion stability 与 reallocation regret；MIQD 和旧工程只提供选择性可复用机制。BCRR 必须先被 no-QD、graph dropout、greedy/auction repair 和 MIQD-compatible baselines 反证，不能预设 QD 有效。

Key evidence：

- MIQD 已覆盖固定团队 QD-MARL 的主要组合，因此“多智能体 + QD + descriptor critic”不能再主张。
- CARE、fault-tolerant MRTA、COPA/open ad-hoc teamwork 分别覆盖故障覆盖、任务重分配和动态团队，但没有共同处理延迟 health evidence、三维责任投影、在线 repertoire 选择与切换成本。
- 层级 QD 损伤恢复支持 repertoire 可能降低在线恢复搜索成本，但不直接证明团队成员删除下有效。
- 旧实现存在 stage 重建、per-decision subprocess 和 transition Python 循环，复用语义比复用实现更重要。

## Minority Positions

- `ARG-73C1`：旧模块有工程证据，但缺少单一新理论对象，且实现并不高效；降级为设施复用。
- `ARG-B20E`：MIQD 是必须复现和超越的强近邻，但直接加故障只是增量扩展；当前也未找到可验证官方代码。
- `ARG-91A6`：这是最强的最简解释和首要 kill baseline；它没有在实验前证明 repertoire 必然无用，因此不应提前终止 BCRR 假设。

## Synthesis

问题不是虚空打靶：机器人失效下的覆盖、动态团队组成、通信故障、弹性任务分配与 QD 损伤恢复均有独立文献。但它也不是无人区；简单地叠加这些名词没有价值。尚值得研究的狭窄交集是：方法看不到真实失效 ID，只持有 health belief；成员删除同时改变容量、通信图和三维观测责任；算法必须在 deadline 下选择或组合一个紧凑责任 repertoire，并对质量损失和切换成本负责。

当时的历史裁决为 `REFORMULATE legacy method -> GO on BCRR M0–M2`，现已失活。其形式化、toy 反例和强基线思想仍可参考，但 no-QD library 或 graph policy + repair 当前解释收益时，必须先排查实现、场景、目标、任务、指标、协议与统计功效，再进入当前 QD/RFG 的机制调整和用户审查；不得自动删除 QD 或停止当前主链，也不得无假设叠加模块掩盖负结果。

## Confidence

当时置信度为 Medium-High。问题现实性和与 MIQD 的差异证据较强；不确定性集中在能否得到超出标准次模 repair 的非平凡 repertoire 结果，以及 QD 的净收益能否覆盖构建、重评估和在线选择成本。当时把两点写成机械停止条件；该处理现已失效，当前仅把它们作为诊断、调整和用户审查信号。
