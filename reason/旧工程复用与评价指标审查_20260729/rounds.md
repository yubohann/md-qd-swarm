# 旧工程复用与评价指标匿名审查

> **历史覆盖通知：** 本文的模块化复用结论仍有效，但“删除 realised-QD 后先做 no-QD RFG”的阶段设定已被覆盖。当前从 M0 同时重构最小 realised-QD 与 RFG，完整旧 selector 隔离作回归基线。正文中的生死门只保留为历史论证；当前未通过先调整和复验，首个周期后进入 `USER_REVIEW_REQUIRED`，不自动停止、降级或回退。

审查问题：在 `aerocity-bench` 持续更新且本轮严格只读的前提下，怎样复用 `md_qd_swarm` 才能最快完成 RFG-SAC M0--M2，同时不继承旧场景假设；评价指标如何设置，才能区分真实样本效率、任务质量、计算成本与错误监督？

参数：3 个互斥立场；最多 4 轮；至少 2 轮；收敛条件为胜出立场获得三位裁判均不低于 8/10，且没有未回应的关键反驳。

## 初始立场

### ARG-22B7

可证伪主张：复制旧包的完整训练路径，再删除 realised-QD、旧场景和无关 head，是最快路线。若在相同验收合同下，这一路线到达首个可运行 M0 的时间不短于选择性抽取路线，或残留旧 ABI 的缺陷多于后者，则该主张失败。

### ARG-3FA3

可证伪主张：最快路线是“选择性抽取纯合同与已验证语义 + 先迁移黄金测试 + 新写向量化 fragment 内核 + 完整旧方法隔离作基线”。若迁移后需要改写大部分旧测试、适配层持续泄漏旧 route/archive 假设，或总工时不低于干净重写，则该主张失败。

### ARG-E971

可证伪主张：新包应完全重写，只把旧仓库当阅读材料；任何源码或测试迁移都会把旧假设带入。若复用纯 hash/finite/checkpoint/provenance 测试能显著减少缺陷和工时且不增加旧耦合，则该主张失败。

## 第 1 轮——批评

### 对 ARG-22B7 的批评

- 最强假设：旧 selector 的大部分结构与 RFG-SAC 相同，只需删模块。
- 最弱环节：旧实现的基本训练记录是一条完整联合候选，而 RFG 的基本记录是有 provenance 的 fragment；`_PendingNeuralAction` 和 `RBSFTransition` 没有 fragment manifest。删除 realised-QD 并不会自动得到 fragment replay。
- 具体反例：四个候选共享一个入口 fragment，但只执行候选 A。旧 `update_from_outcome` 只生成 A 的完整候选 transition；若为 B/C/D 补 transition，会伪造其未执行后缀；若不补，则没有 RFG 核心收益。
- 性能反例：旧 `rb_sf_sac.py` 逐 transition 建 tensor 并逐条 forward；旧 `process_boundary.py` 每次 proposal/update/preview 新起子进程并复制 checkpoint。复制后再优化会同时承担删旧耦合和改性能两项工作。
- 指标缺陷：若只比较最终 reward，整仓路线可能以更多 update 或更长 wall-clock 获胜，却被误写为样本效率提升。
- 逻辑强度：5/10。

### 对 ARG-3FA3 的批评

- 最强假设：模块边界足够清楚，可以只取“好部分”。
- 最弱环节：receipt、ActionToken、policy ABI 和 process boundary 之间耦合很深；所谓抽取可能演变成隐蔽的整仓复制。
- 具体反例：若为了复用一个 `ActionReceipt`，新包必须引入旧 `EpisodeSpec`、`MethodSpec`、route candidate 和 realised archive，选择性抽取就失去意义。
- 评价风险：机制指标很多，若没有唯一阶段主指标和硬门，可以在 RMSE、calibration、coverage、wall-clock 中挑一个有利结果。
- 实践风险：同时维护旧 baseline 与新 kernel 可能产生两套 checkpoint/replay 格式，拖慢集成。
- 逻辑强度：8/10。

### 对 ARG-E971 的批评

- 最强假设：旧语义与新问题不相容，重写能降低耦合。
- 最弱环节：把经过真实缺陷修复形成的测试也丢掉，会重新制造 provenance、hash、mask、RNG 和 checkpoint 漏洞。
- 具体反例：新实现若只测 reward 上升，没有“receipt 被替换必须拒绝”“私有字段启动前拒绝”“masked probability 为零”等黄金测试，可以更快运行，却不能证明输入合法。
- 时间反例：canonical JSON hash、finite diagnostics、atomic JSON、duration discount 和 checkpoint lineage 都不是研究创新，重新设计它们没有收益。
- 逻辑强度：6/10。

## 第 1 轮——回应

### ARG-22B7 的回应

承认完整 selector 不能直接产生 fragment replay。立场收窄为：保留旧包作为运行时依赖，通过 facade 在其候选 transition 旁增加 fragment sidecar，而不是复制后彻底重写。这样仍可能比新包快。对性能批评的回应是，M0 toy 很小，逐条 forward 和子进程开销未必首先阻塞正确性。

未完全解决的问题：sidecar 如何保证 fragment outcome 只来自真实 applied path；旧 checkpoint 是否能表达新 graph 参数；后续向量化时是否仍需二次迁移。

### ARG-3FA3 的回应

接受“抽取可能变成整仓复制”的批评，并增加五级复用门：

1. 纯函数源码可直接抽取，但不得依赖旧 `EpisodeSpec`；
2. 复杂合同只迁移语义和黄金测试，新建最小结构；
3. 旧 SAC 只保留 task-only 兼容核和数值等价测试；
4. 完整 selector 只在旧仓库隔离运行，永不成为新训练循环依赖；
5. archive、场景、native Isaac session 在 M0 禁止导入。

对指标选择的回应：每阶段只设一个主效应或一个词典序决策规则。硬正确性先判，之后才看主指标；计算成本作为非劣门，不能与任务质量加权相抵。旧、新 checkpoint 格式不互转；旧 baseline 通过 adapter 输出统一评估记录，新方法有独立 checkpoint ABI。

### ARG-E971 的回应

承认可迁移测试思想，但坚持测试代码本身也不复制，只按行为重新写。理由是旧测试 fixtures 与固定 route ABI 耦合，复制后容易把旧数据结构带入。

未完全解决的问题：逐条重写 67 项相关测试会消耗时间，而且重新表达测试时可能遗漏边界条件；纯函数为何也必须重写缺少证据。

## 第 1 轮——裁判

### 裁判 A：逻辑与内部一致性

| ID | 分数 | 评价 |
| --- | ---: | --- |
| ARG-22B7 | 6 | facade 收窄后更合理，但 sidecar 与二次迁移问题未解 |
| ARG-3FA3 | 8 | 分级复用和独立 ABI 回应了主要耦合批评 |
| ARG-E971 | 6 | 一致但把低风险纯函数也重写，无法解释工时 |

最强：ARG-3FA3。

### 裁判 B：证据质量与可证伪性

| ID | 分数 | 评价 |
| --- | ---: | --- |
| ARG-22B7 | 6 | 可快速做 facade，但缺少 fragment 正确性的可测保证 |
| ARG-3FA3 | 8 | 能用导入依赖、测试映射、数值等价和工时门证伪 |
| ARG-E971 | 6 | 可通过缺陷率比较证伪，但没有证明测试迁移必然污染 |

最强：ARG-3FA3。

### 裁判 C：实践适用性

| ID | 分数 | 评价 |
| --- | ---: | --- |
| ARG-22B7 | 7 | 最快得到“能跑”，但后续返工风险高 |
| ARG-3FA3 | 8 | 初始工作略多，但能把旧测试价值和新内核速度同时保留 |
| ARG-E971 | 4 | 重复实现非创新设施，不符合最快完成目标 |

最强：ARG-3FA3。

### 第 1 轮收敛检查

ARG-3FA3 三位裁判均为 8，但技能要求至少两轮；而且“具体迁移顺序、主指标定义和止损门”仍需进一步攻击，因此不提前收敛。

## 第 2 轮——批评

### 对 ARG-22B7 的批评

- 新 facade 仍让新方法在运行时依赖旧 package。旧包的核心依赖为空但 RL extra 是 Torch；真实旧环境中 NumPy 甚至未安装。环境偶然可跑不等于依赖合同完备。
- 若旧 selector 保持自己的 replay/archive，新 sidecar 保持 fragment replay，同一次 receipt 会触发两套状态变化，难以做干净消融。
- 反例：旧 actor 的 receipt direct projection 在同一 update 直接压低/提高刚执行动作；新研究却要证明收益来自 fragment critic。即使关闭 QD，这一直接 actor 推动也会污染归因。
- 主张仍未给出何时放弃 facade 的客观门。
- 逻辑强度：5/10。

### 对 ARG-3FA3 的批评

- “选择性抽取”仍需明确最快顺序，否则团队可能先做 persistent worker、Isaac reset 或完整 graph neural network，推迟 M0 生死门。
- 主指标必须区分两个 AUC：训练过程的 performance-vs-interaction AUC 与单 episode 的 coverage/confirmed-recall-vs-time AUC，否则报告容易混淆。
- `verified shared-fragment ratio` 不能作主指标；大量共享可能只是候选生成器制造重复，也可能增加错误监督。
- RMSE 也不能单独作主指标；一个保守预测器可有较低 RMSE，却选不出更好行动。
- 应明确最小有意义效应、失败分母、独立单位、pilot 与确认性实验的冻结时点。
- 逻辑强度：8/10。

### 对 ARG-E971 的批评

- 重写派没有解释为什么稳定序列化、SHA-256、finite check 和 masked-softmax 的测试也必须重新发明。
- 若重写后仍要和旧 baseline 比较，就仍需理解旧 checkpoint、输入和预算；“不复用”不能消除审计工作。
- 指标上，重写派同样面对主指标和计算公平问题，因此它并没有降低科学风险，只增加工程风险。
- 逻辑强度：5/10。

## 第 2 轮——回应

### ARG-22B7 的回应

接受双 replay 和 receipt direct projection 会污染归因。进一步收窄为：旧 selector 完全冻结为 B1 基线；新方法不通过 facade 调它，只复用其 importable task-only core。这样已接近选择性抽取路线。放弃门为：任何导入导致旧 contracts/archive 成为新包运行依赖，立即停止源码复用。

这一回应实质上放弃了“整套旧运行路径最快”的原始主张。

### ARG-3FA3 的回应

明确六步最短路径：

1. 锁定旧 commit、许可证和 67 项黄金测试清单；
2. 只抽取 `canonical_sha256`、finite diagnostics、atomic JSON，以及 mask/duration/checkpoint 的行为合同；
3. 新建 fragment schema、provenance allow/deny 与 deterministic graph，不实现 Isaac、QD、SF、cost 或 persistent worker；
4. 建立 task-only compatibility kernel，用固定 batch 对旧核做概率、target、optimizer/RNG 恢复等价测试；
5. 新写 pad+mask fragment batch 和单 replay；完整旧 selector 仅通过离线 adapter 作 B1；
6. G0 通过后才做 persistent worker 和外部 MARVEL，G1 后才做 MARSIM/Isaac。

指标采用分层词典序：

1. 正确性硬门必须全部通过；
2. M0 主指标为固定真实执行候选预算下，冻结 held-out 候选 outcome 的归一化平方误差学习曲线面积，唯一主比较是 A0 exact reuse 对 B5 graph-no-reuse；A1 对 A0 只决定 interaction residual 是否保留；
3. 同时要求 action-selection regret 不恶化超过预注册非劣界，防止 RMSE 好但决策差；
4. M1/M2 主指标为 held-out 地图上“episode coverage AUC 随实际环境交互预算的学习曲线面积”，并以 wall-clock-to-baseline-quality 为计算门；
5. AeroCityBench 阶段不自定义主指标，使用官方时间归一化 confirmed-recall AUC；
6. layout/map 为独立单位，3-seed pilot 只估方差；SESOI 和确认性样本量在看确认性结果前冻结；timeout/OOM 全进分母。

`verified shared-fragment ratio` 降为机制解释指标。任何把质量、安全、计算加权成单一分数的方案禁止进入主结论。

### ARG-E971 的回应

接受可以把旧测试作为黑盒 oracle，但仍建议不复制源码。新增妥协：先调用旧测试生成 golden vectors，新实现只读取公开 vectors。

剩余问题：很多关键测试是拒绝行为和状态机性质，不是有限 golden vectors 能覆盖；为生成 vectors 仍需维护旧执行环境。

## 第 2 轮——裁判

### 裁判 A：逻辑与内部一致性

| ID | 分数 | 评价 |
| --- | ---: | --- |
| ARG-22B7 | 6 | 回应合理，但已放弃原始整仓主张 |
| ARG-3FA3 | 9 | 最短路径、依赖边界和指标层级形成一致闭环 |
| ARG-E971 | 6 | golden-vector 妥协有用，但不能覆盖拒绝性质 |

最强：ARG-3FA3。

### 裁判 B：证据质量与可证伪性

| ID | 分数 | 评价 |
| --- | ---: | --- |
| ARG-22B7 | 6 | 停止门明确，但支持的是另一条路线 |
| ARG-3FA3 | 9 | 每一步都有测试、预算或依赖图可机械验收 |
| ARG-E971 | 6 | 可做黑盒对照，但无法覆盖全部状态与安全语义 |

最强：ARG-3FA3。

### 裁判 C：实践适用性

| ID | 分数 | 评价 |
| --- | ---: | --- |
| ARG-22B7 | 6 | 旧方法适合保留为基线，不适合作新方法依赖 |
| ARG-3FA3 | 9 | 先杀核心风险，再优化长进程，最符合时间有限条件 |
| ARG-E971 | 5 | 比整仓更干净，但开发时间和缺陷风险不必要地增加 |

最强：ARG-3FA3。

### 第 2 轮收敛检查

ARG-3FA3 获得 9/9/9。ARG-22B7 的主要回应已经收窄为该路线的“旧方法隔离基线”；ARG-E971 的有效警告已经被“复杂模块只迁移语义和测试、不复制实现”吸收。没有未回应的关键反驳，达到收敛条件。
