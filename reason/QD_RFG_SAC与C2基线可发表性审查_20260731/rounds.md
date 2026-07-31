# QD-RFG-SAC 与 C2 基线可发表性审查

问题：C2 的配套方法是什么？我们的 realised-QD + RFG-enhanced RB-SF-SAC 是否已构成合格的论文方法？怎样设置能辨别真实机制收益的基线？

审查范围：仅依据 2026-07-31 冻结的本地计划、代码与锁定的 C2-Explorer 上游版本。不把单元测试、C2a 可行性 bracket 或未闭合的 C2b 误写成方法效果。

## Round 1 - 论点与反驳

### ARG-4C2A

论点：已有 SAC、双 critic、cost critic、SF head、masked candidate action、realised-QD archive 和 RFG，因此方法已足以作为算法论文。

批评：这些组件大多已有先例；它把“代码能运行”误当作“创新可归因”。若 C2 每个窗口只有一个合法候选，selector、QD 和 SAC 都没有决策空间。若 RFG 只增加 replay 行数，收益也可能只是训练量增加或错误伪标签。逻辑强度：3/10。

### ARG-7E91

论点：当前实现是合格研究原型。论文的可检验贡献应限定为：在昂贵、真实执行的三维候选选择中，receipt/provenance gate 能否让共享执行片段安全地帮助价值学习，并在 matched budget 下优于 no-reuse、相似性复用和 whole-candidate replay。QD、RL、realised feedback 是必要主链，RFG 是待验证的增量机制。

批评：这个论点仍须证明 RFG 的收益不是由更好的候选编码、更多模型容量、更多 planner calls 或某一开发地图偶然产生。还须证明 QD archive 被 RL 实际利用，而不是只产生好看的 coverage。逻辑强度：8/10。

### ARG-B36F

论点：C2b/C2c 未关闭前，方法是否合格完全无从谈起。

批评：它正确指出当前不得产生三维性能结论，但过度否定了 M0 的价值。算法正确性、RFG 的负迁移反例、mask、duration discount、checkpoint/replay 和 toy calibration 可以先被证伪。应改为“当前只能判断工程与机制候选资格，不能判断外部任务效果”。逻辑强度：6/10。

## Round 1 - 修订

- `ARG-4C2A` 承认：不能把常规 SAC/SF/twin critic/QD archive 当作独立创新；撤回“已经可直接投稿”的断言。
- `ARG-7E91` 收窄：RFG 不能只报告 reward，必须同时报告错监督率、calibration、selection regret、sample-to-threshold、共享率和总计算成本。
- `ARG-B36F` 收窄：C2b/C2c 是外部任务结论的前提，不是 M0 机制验证的前提。

## Round 1 - 匿名裁判

| ID | 逻辑 | 证据与可证伪性 | 可执行性 | 结论 |
| --- | ---: | ---: | ---: | --- |
| ARG-4C2A | 3 | 2 | 5 | 不成立 |
| ARG-7E91 | 8 | 8 | 9 | 暂时领先 |
| ARG-B36F | 6 | 8 | 7 | 需收窄 |

## Round 2 - 加强反证

### 对 ARG-7E91 的最后反证

1. **QD 无真实作用**：no-QD library 或随机 ensemble 在相同 archive/model/planner 预算下相同或更好。
2. **RL 无真实作用**：贪心 quality/cost selector、C2 原生 frontier 或随机选择即可匹配任务质量；学习 selector 只增加计算。
3. **RFG 无真实作用**：exact graph no-reuse 与 RFG 相同，说明 replay 扩张无必要；或 QSIM-style similarity 更好，说明严格 provenance gate 没有收益。
4. **任务假象**：C2 候选窗口多数只有一个合法候选，或目标确认/机会/失败分母未闭合，因果归因不成立。
5. **预算假象**：自有方法使用更多的 generated candidates、planner calls、sensor steps、gradient updates 或 wall-clock。

### ARG-7E91 的回应

上述反证全部可以被预注册的最小矩阵击中：对每个方法锁定 candidate manifests、legal mask、执行候选数、planner calls、原生控制权、环境步、梯度更新、传感次数、硬件与 timeout/OOM 分母。把 QD、RL 和 RFG 拆开，要求每一层存在可测的中间证据；若任何一层在当前配置中未获证据，只能标记该配置未通过并进入诊断/调整，而不能伪称算法贡献。

## Round 2 - 匿名裁判

| ID | 逻辑 | 证据与可证伪性 | 可执行性 | 结论 |
| --- | ---: | ---: | ---: | --- |
| ARG-7E91 | 9 | 9 | 9 | 胜出 |
| ARG-4C2A | 2 | 2 | 4 | 已撤回 |
| ARG-B36F | 7 | 8 | 7 | 作为阶段边界保留 |

结论条件：`ARG-7E91` 只在 C2b/C2c、共同预算、M0 provenance 硬门和冻结 holdout 通过后，允许升级为“算法贡献候选”。它不授予当前任何性能或新颖性声明。
