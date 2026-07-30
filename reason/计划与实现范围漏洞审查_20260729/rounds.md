# 计划与实现范围漏洞审查

问题：用户要求“补齐计划的所有漏洞，再按计划补齐所有代码”时，当前是否应一次性实现 M0--M5，还是完整实现当前权威阶段 M0/G0 并保持后续 admission gate？

参数：3 个立场，最多 4 轮；收敛要求为三个裁判均给最高立场至少 8/10，且没有未回答反驳。

## 初始立场

- `ARG-F590`：立即实现 M0--M5 的全部目录、第三方 adapter、Isaac 运行时和 blind 提交流程，只有这样才符合“所有代码”的字面含义。
- `ARG-996A`：完整实现当前权威阶段 M0-H、M0-V、M0-QD、M0-RFG 和 G0 的可运行闭环；后续只实现稳定接口、manifest 和 admission 状态，不伪造尚未获准的 adapter 或实验结果。
- `ARG-A55D`：先实现最小 toy archive 与 fragment graph 原型，validator、注册表、RB-SF-SAC、泄漏门和端到端 G0 可以等原型有正信号后再补。

## 第 1 轮：批判

### ARG-F590

- 最强假设：当前已经具备 M1--M5 所需的冻结外部版本、AeroCityBench schema、Isaac 资产和 blind 权限。
- 最弱环节：权威计划明确写明 AeroCityBench 尚在更新、public adapter pending，且 G0 前禁止 native session、长训练和复杂异步化；一次性实现会绕过自己的证据门。
- 反例：若现在写一个读取尚未冻结 schema 的 `AeroCityPublicAdapter`，benchmark 一次更新即可使接口失真；若写 blind runner，则会创造读取 private truth 的风险。
- 逻辑强度：4/10。

### ARG-996A

- 最强假设：M0/G0 能形成独立、有价值且完整的工程里程碑，而不是空壳。
- 最弱环节：“完整 M0/G0”的完成定义若不够机械，仍可能通过把未来功能标记 pending 来逃避必要实现。
- 反例：只创建目录和 dataclass、没有 CLI gate、实验注册、端到端 ask-rollout-tell 和学习更新，也可能自称 M0 完成。
- 逻辑强度：8/10。

### ARG-A55D

- 最强假设：越小的原型越快暴露算法问题。
- 最弱环节：历史总账表明候选无 headroom、artifact 不全、descriptor 无权限和 hidden leakage 会让 toy 正信号不可解释；把硬门推后会重复旧坑。
- 反例：archive coverage 上升，但候选执行被下游扁平化；此时原型成功不能证明 QD+RL 链成立。
- 逻辑强度：6/10。

## 第 1 轮：反驳

### ARG-F590

承认直接实现 blind 和未冻结 adapter 会违反权限。修正主张为：至少先创建所有 M1--M5 类和占位 CLI，以减少未来重构。

### ARG-996A

接受“pending 可能成为逃避”的批评，并把完整性定义收紧为：可安装包、版本化 schema、稳定 hash/序列化、M0-H/M0-V 机器报告、realised-QD ask-rollout-tell-next-ask、确定性 fragment graph、provenance fail-closed、masked duration-aware RL 兼容核、统一 replay、预算/失败账本、G0 CLI，以及单元/属性/集成/泄漏/性能测试全部实际通过。只有确实依赖外部冻结或昂贵环境的部分可以 pending。

### ARG-A55D

承认 validator、泄漏门和 artifact completeness 必须前置，但认为神经学习更新可以先用确定性 selector 代替。

## 第 1 轮：裁判

| 裁判 | ARG-F590 | ARG-996A | ARG-A55D | 最强立场 |
| --- | ---: | ---: | ---: | --- |
| A：逻辑一致性 | 4 | 8 | 6 | ARG-996A |
| B：证据与可证伪性 | 5 | 8 | 5 | ARG-996A |
| C：实际可执行性 | 3 | 8 | 7 | ARG-996A |

未收敛：`ARG-996A` 虽达到 8 分，但“哪些后续代码可以 pending”仍需回答，`ARG-A55D` 对学习核是否必要的异议尚未完全关闭。

## 第 2 轮：批判

### ARG-F590

- 修正后的“先写所有占位类”仍制造未经使用的 API，违反计划“不为目录完整写空壳”的约束。
- 反例：占位 adapter 被误导入正式矩阵，出现 `NOT_IMPLEMENTED` 被错误统计成方法失败。
- 逻辑强度：5/10。

### ARG-996A

- 当前主张已可机械验收，但还必须区分两类 pending：外部依赖未冻结与本地应实现却遗漏。只有前者允许 pending。
- 必须新增负向测试，证明 pending adapter 不能注册、不能进入 G0 矩阵、不能生成伪 episode 结果。
- 逻辑强度：9/10。

### ARG-A55D

- 用确定性 selector 代替学习核无法验证 mask、duration discount、target network、checkpoint/RNG 和 descriptor conditioning，这些恰是计划列出的 R3/G0 代码。
- 反例：确定性 selector 全部通过，但批量 actor 对 padding 赋予概率，正式训练首次运行才泄漏非法动作。
- 逻辑强度：5/10。

## 第 2 轮：反驳

### ARG-F590

承认空壳会扩大误用面。剩余主张缩为“为后续保留 manifest 条目”，不再要求创建未获准类。

### ARG-996A

接受区分规则：本地、纯 Python、由 M0/G0 明确要求的合同、archive、graph、replay、RL、validator、registry、gate 和测试必须全部实现；依赖未冻结 benchmark schema、第三方环境安装、原生 Isaac、blind 权限或论文确认性预算的功能不得伪造，只在 manifest 中标 `pending_admission`，并由注册拒绝测试阻止进入 G0。神经学习核使用可选 PyTorch，核心合同与 gate 保持无第三方依赖；没有 PyTorch 时明确 skip 学习专项测试而非伪成功。

### ARG-A55D

接受学习兼容核属于当前完整范围；保留意见仅为不应在 G0 前加入 distributional/high-UTD、复杂 GNN 或 native runtime。

## 第 2 轮：裁判

| 裁判 | ARG-F590 | ARG-996A | ARG-A55D | 最强立场 |
| --- | ---: | ---: | ---: | --- |
| A：逻辑一致性 | 6 | 9 | 6 | ARG-996A |
| B：证据与可证伪性 | 6 | 9 | 6 | ARG-996A |
| C：实际可执行性 | 7 | 9 | 7 | ARG-996A |

收敛：三个裁判均为 `ARG-996A` 给出至少 8/10；另外两个立场的有效部分已经被吸收，且没有未回答反驳。
