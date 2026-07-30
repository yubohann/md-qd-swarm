# 裁决：旧工程怎样复用、评价指标怎样确定

> **历史覆盖通知：** “模块化抽取、黄金测试先行”仍有效，但旧 realised-QD 现为固定 QD+RL 主链的 M0 重构对象，不再只作后期/隔离基线。RFG 是链内改进，no-QD 仅作诊断。正文的旧 M0 阶段和“生死门/立即冻结”措辞不再是执行命令；当前统一采用 `PAUSE_CURRENT_RUN → DIAGNOSE → ADJUST → USER_REVIEW_REQUIRED`，不自动停止、降级或回退 RFG-SAC。

完成轮数：2

收敛：是

## 胜出论证

ID：ARG-3FA3（揭示：模块化抽取、黄金测试先行、旧方法隔离作基线）

得分：9.0/10

结论：最快完成不是整仓复制，也不是全部重写，而是复用已经验证的语义和测试，抽取少量无旧场景依赖的纯模块，新写向量化 fragment 内核，并把完整 RB-SF-SAC/selector 冻结在旧仓库作为基线。这样只为真正的新研究对象编写新代码，同时避免第二次发明 provenance、hash、mask、duration 和 checkpoint 设施。

关键依据：

- 旧工程相关的 67 项测试在 2026-07-29 当前 dirty worktree 本地通过；其合同和反例具有复用价值，但正式抽取必须锁逐文件 hash，不能只引用 HEAD commit；
- 旧 `RBSFTransition`、`_PendingNeuralAction` 和 selector 只表达完整候选，没有 RFG 所需 fragment manifest 和逐片段 provenance；
- 旧 update 逐 transition 建 tensor，完整 process boundary 每次拉起子进程并 staging checkpoint，不能成为高吞吐训练内环；
- 旧 actor 具有 receipt direct projection，若直接沿用会污染“收益来自 fragment backup”的归因；
- 复杂旧合同与 route/archive ABI 耦合，适合迁移测试和语义，不适合整文件导入；
- 将旧完整方法作为独立基线，可以保留历史工作价值且不污染新 checkpoint/replay ABI。

## 少数立场

- ARG-22B7：能最快得到表面上可运行的旧 selector，但 fragment sidecar、双 replay、direct projection 和后续向量化会产生二次迁移；其有效回应最终已经收窄为“旧方法隔离作基线”。
- ARG-E971：正确提醒了旧 ABI 污染风险，但把纯 hash/finite/atomic-JSON 和已验证拒绝测试也全部重写，会增加时间与缺陷；其警告已被分级复用门吸收。

## 综合裁决

复用分成五类：纯函数源码抽取、语义与黄金测试迁移、旧 SAC 兼容核、完整旧基线隔离运行、禁止继承。只要某项源码复用迫使新包导入旧 `EpisodeSpec`、route candidate、realised archive 或 CityLite/RiverMark 场景，就把**源码复用方式**从“直接抽取”调整为“只迁移测试后重写”；这不是算法降级。当前 M0 同时建设最小 realised-QD 闭环与 RFG 正确性/toy；persistent worker、Isaac reset 等工程加速可在不阻塞核心诊断的前提下后移，SF/cost 则按权威计划分项调整和消融。

评价采用词典序而不是综合总分。第一层是零容忍正确性硬门；第二层是固定实际执行候选预算下的 held-out outcome 误差学习曲线，并用 action-selection regret 防止保守预测器钻空子；第三层是外部场景的任务质量与样本效率；第四层是 wall-clock、显存和图构建成本非劣门。接入 AeroCityBench 后不改官方主指标，直接使用时间归一化 confirmed-recall AUC、安全硬约束和 layout-level 统计。

阈值不能从最终结果倒推。零容忍正确性错误立即暂停当前运行、修复并从干净数据重跑，不冻结研究路线；其余 SESOI、非劣容差和确认性样本量由独立 pilot 的 layout-level 配对方差、实际节省的 rollout/时间价值与资源上限共同确定，并在确认性运行前写入 registry。三个 seed 只能用于开发信号和估计方差，不能冒充正式结论。

## 置信度

高。代码结构、测试行为和 AeroCityBench 当前公开评价合同都支持该裁决。剩余不确定性是 RFG 的真实可共享比例、fragment interaction 强度，以及外部 benchmark 上图构建开销；它们必须由 M0/M1 实验门诊断，不能靠文档论证替代。未通过时先调整和复验，首轮周期后仍未解决则提交用户审查。
