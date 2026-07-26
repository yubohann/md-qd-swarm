# 当前文档权威索引

- 生效日期：2026-07-27
- 适用分支：`main`
- 原则：一个问题只有一个现行权威；历史文档保留证据，但不能驱动当前实验或论文声明

## 1. 现行权威

| 问题 | 唯一权威 | 作用 |
| --- | --- | --- |
| 科研主张、方法、Gate、顺序和时间 | [STRONG_RESEARCH_EXECUTION_PLAN_2026-07-27.md](STRONG_RESEARCH_EXECUTION_PLAN_2026-07-27.md) | 唯一科研执行计划；R5，主算法为 `RB-SF-SAC` |
| 2025--2026 文献与 RL 决策 | [LITERATURE_REVIEW_2025_2026_RL_CORE.md](LITERATURE_REVIEW_2025_2026_RL_CORE.md) | 同行评审边界、开源实现、算法和强基线依据 |
| 当前是否允许正式运行 | [TERMINAL_VALIDITY_AUDIT_2026-07-27.md](TERMINAL_VALIDITY_AUDIT_2026-07-27.md) | 当前阻断项的直接证据；其中嵌入的旧 revision 只表示审计来源 |
| 实验运行纪律 | [EXPERIMENT_EXECUTION_POLICY.md](EXPERIMENT_EXECUTION_POLICY.md) | freeze、失败、重跑、身份和版本纪律 |
| 仓库文档治理 | [REPOSITORY_GOVERNANCE.md](REPOSITORY_GOVERNANCE.md) | 权威、归档和引用规则 |

上述文件冲突时，先以本索引确定职责，再按内容 hash 和落盘时间判断同职责文件；任何生成 artifact、
README 摘要、旧 freeze、旧 queue 或历史状态页都不能覆盖现行权威。

## 2. 证据型文档

以下文件保留为根因、失败或原生资产证据。它们能阻止错误结论，但不能自行改变当前方法或实验矩阵：

- `docs/ROOT_CAUSE_AUDIT_2026-07-24.md`；
- `docs/CONTRACT_RESTRUCTURE_AUDIT_2026-07-25.md`；
- `docs/NATIVE_CITYLITE_ASSET_AUDIT_2026-07-25.md`；
- `docs/HISTORICAL_FAILURE_REVIEW_2026-07-25.md`；
- `docs/SEARCH3D_RECALL_FIX_2026-07-25.md`。

证据文档中的 `formal=false`、CPU-only、planned-only、旧 hash、旧任务数和旧阈值保持原样，
不得被改写成当前成果。

## 3. 历史冷宫

被替代的计划、综述和状态描述已从 `main` 当前树删除。远端审计依据是删除前最后一个完整
commit `112601cfc461cc97b462ce881664c193659c22b7`；本机如需方便查阅，可放在 Git 忽略的：

`archive_noncore_20260718/historical_plans_pre_rl_core_20260727/`

该本机目录及 Git 历史中的旧文件：

- 只能用于追溯历史坑、回归 fixture 或了解设计演变；
- 不能作为当前实施入口、论文方法、冻结矩阵或结果依据；
- 不得重新上传到 `main`，也不得从 README、现行计划、CI 或运行脚本以“当前”语义链接；
- 需要恢复其中思想时，必须在现行计划中重新论证、实现、测试和获得新证据；
- 不删除 Git 历史中的失败记录，不覆盖旧 freeze，不篡改原始内容。

旧 `F1--F6`、route-conditioned target、线性 actor/TD 主方法、534-job 冻结矩阵、固定
`N5/N2` 点指标、同一隐藏任务重放适应、完整地图默认输入和 planned-QD 成果描述均属于历史坑。

## 4. 变更规则

新增计划不能与当前计划并列。若科学架构发生变化，必须在同一变更中：

1. 生成新的单一权威文件；
2. 更新本索引、README、治理和执行政策；
3. 将旧权威整体归档并修复现行链接；
4. 保留旧文件、commit、freeze、artifact 和失败证据；
5. 通过仓库检查和 Markdown 链接检查后才生效。
