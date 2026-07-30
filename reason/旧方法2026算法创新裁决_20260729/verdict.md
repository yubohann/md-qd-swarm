# 盲评式最终裁决

> **历史覆盖通知：** 本裁决选出的 RFG 现在只作为 QD+RL 链内改进，不是取代 realised-QD 的独立路线。当前执行以 `../../docs/自有方法权威科研执行计划.md` 为准；no-QD 只作诊断。正文中的“立即停止/删除”是已失效的旧裁决：当前问题必须进入 `PAUSE_CURRENT_RUN → DIAGNOSE → ADJUST`，首个 2--3 轮调整周期后仍未解决只进入 `USER_REVIEW_REQUIRED`；任何冻结、降级、取消或回退必须由用户确认。

日期：2026-07-29

结论：`REFORMULATE / GO TO M0 ONLY`

## 选中候选

暂定 `RFG-SAC — Receipt-grounded Fragment-Graph Soft Actor-Critic`，中文名“回执锚定片段图 SAC”。

唯一允许优先验证的主张是：

> 对共享路线片段较多的多无人机候选集合，以真实 fragment receipt 和 provenance 门控部分经验复用，是否能在不伪造未执行结果的前提下，提高昂贵物理/高保真仿真的环境样本效率和 realised-outcome 校准。

## 为什么没有选择其他路线

- MIQD archive-neighbor backup 与三维候选路线和原生 receipt 距离较远，保留为 QD 对照，不再自动独占主线。
- QDHUAC 风格 target-free distributional high-UTD 已是 GECCO 2026 方法；直接移植不能形成自有创新，且少环境步数不等于少 wall-clock。
- C²-Explorer/Dec-MARVEL 与任务最接近，但直接加 QD/RL 会抛弃旧方法且创新过薄；它们更适合作为外部 benchmark、候选生成器和强基线。
- QUARTZ 已覆盖质量自适应三维重建和失衡触发的稀疏工作量重分配，而且当前仓库只有 README；它收紧新颖性边界，但不能充当可复现代码母体。
- SDLW 提供无通信、minimal-sensing 的轻量可复现探索基线；DTAPP-IICR/4DPlanning 提供动态三维城市的 route-conflict 压力测试。二者用于反证复杂学习是否必要，不被拼接成所谓新方法。
- BCRR 不恢复为 active；fault/responsibility repair 不进入 RFG-SAC 的第一阶段。

## 进入实现前的强制条件

1. 给出 exact fragment、type signature、interaction residual 和合法共享矩阵的形式化定义。
2. 构造 exact counterfactual toy，证明共享更新只覆盖真实执行片段。
3. 比较 old RB-SF-SAC、Transformer-only、distributional-only、QSIM-style similarity、fragment-no-propagation 和 RFG-SAC。
4. 在本地 MARVEL 快速环境和 C²-Explorer/MARSIM 至少各通过一个预注册 pilot；同时锁定 SDLW 的轻量基线和 4DPlanning 的结构压力测试 manifest。
5. matched budget 同时匹配 environment transitions、gradient updates、planner calls、参数量、硬件和 wall-clock。
6. AeroCityBench 正式冻结前不读取 blind/private test，不为方法反向改变 benchmark。

## 历史“立即停止条件”（已失效，现仅作诊断信号）

下列信号现在用于定位实现、场景丰富度/难度、目标/opportunity、任务可解性、指标/协议/统计、shared-fragment、interaction、provenance、基线归因、计算成本、新颖性或 QD 机制问题。先通过方法无关的 validity audit，再进入算法内部归因；无法区分时登记 `MULTI_FACTOR/ATTRIBUTION_UNRESOLVED`。正确性错误暂停当前运行并修复，性能问题调整并复验；它们均不自动停止或降级 RFG-SAC。

- shared-fragment ratio 太低，图复用没有实际样本收益；
- interaction residual 或时间/上下文依赖使片段组合严重失准；
- provenance 校验无法阻止把未执行后缀当真值；
- 普通注意力、distributional critic 或 QSIM-style target 解释全部收益；
- SDLW 已在相同传感/计算预算下达到相同性能，或显式 conflict graph/LNS 已解释路线交互收益；
- RFG-SAC 只减少 environment steps 却增加总 wall-clock/算力；
- exact/synonym/citation-graph 查重发现等价方法；
- no-QD 版本与 realised-QD 当前相当，则定位 descriptor、emitter、archive、selector 与 realised feedback，调整并复验；不得自动删除 QD。

本裁决中的形式化、toy、manifest 和低成本 pilot 已被权威计划吸收为 **M0 执行任务**；其自动停线条款没有被吸收。RFG-SAC 仍不是已经证明创新或有效的正式方法，但证据不足触发的是调整与用户审查，而不是代理自动砍线。
