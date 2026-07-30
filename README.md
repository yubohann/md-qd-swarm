# AeroCity 自有方法研究工作区

这是自有方法与外部 benchmark 实验工作区，不属于 `yubohann/AeroCityBench` 仓库。已审计的源码、合同、测试和聚合报告可在本仓库小步上传；私有目标/oracle、未审计 overlay、上游未许可源码和大体积原始 smoke 产物必须继续本地隔离。

当前状态：`GIT-TRACKED CORE / M0-G0 CODE COMPLETE / QD+RL FIXED BACKBONE / RFG IN-CHAIN / BCRR INACTIVE / LONG TRAINING NOT READY / FORMAL PROJECT G0 NOT EVALUATED`。

## 当前权威入口

首先阅读：

1. [自有方法权威科研执行计划](docs/自有方法权威科研执行计划.md)
2. [新对话权威交接书](docs/新对话权威交接书.md)
3. [历史踩坑文档总索引](docs/历史踩坑档案/历史踩坑文档总索引.md)
4. [历史踩坑禁止重犯清单](docs/历史踩坑档案/历史踩坑禁止重犯清单.md)
5. [旧代码复用审计](docs/旧代码复用审计.md)
6. [旧工程复用与评价指标历史审查](reason/旧工程复用与评价指标审查_20260729/verdict.md)
7. [对齐 AeroCityBench 的旧方法 2026 算法创新裁决](docs/对齐AeroCityBench的旧方法2026算法创新裁决_2026-07-29.md)
8. [MIQD 强化学习改进与开源近邻审计](docs/MIQD强化学习改进与开源近邻审计_2026-07-29.md)
9. [QD 加 RL 主链文档一致性审查](reason/QD加RL主链文档一致性审查_20260729/verdict.md)
10. [当前代码实现与全面测试状态](docs/当前代码实现与全面测试状态_2026-07-29.md)
11. [C²兼容三维训练与泛化执行说明](docs/C²兼容三维训练与泛化执行说明.md)

发生冲突时：AeroCityBench 的任务与权限以 `aerocity-bench/docs/权威科研执行计划.md` 为准；自有方法的路线、阶段和失败处理以本目录的权威执行计划为准。

## 我们现在的完整方法

主链固定为：

```text
QD 生成并保存多样候选
  -> RL 根据当前状态评价、选择并优化候选
  -> ActionToken + hard guard 执行
  -> receipt + applied trajectory
  -> realised descriptor/quality 更新 QD archive
  -> RFG 利用 provenance 一致的共享片段提高 RL/QD 样本效率
```

暂定完整工作名：`realised-QD + RFG-enhanced RB-SF-SAC`，可简称 `QD-RFG-SAC`。

- **QD**：负责候选多样性、archive、descriptor、emitter 和 elite 更新；
- **RL**：负责在当前 context 下评价、选择和优化候选；
- **RFG**：是链内 replay/credit 改进，不取代 QD；
- **realised feedback**：防止“计划看起来好、实际执行很差”的 elite 长期留在 archive；
- **MIQD-compatible**：强基线和 clean-room 参考，不是主链替代品；
- **BCRR**：继续失活，不进入当前实现。

## 当前 M0

M0 是“两个前置门 + 两条算法轨”，不是 no-QD 阶段：

1. `M0-H`：从历史档案登记相关 P01--P31/失败机制，运行预防控制和反证检查，防止旧坑回归；
2. `M0-V`：验证场景、目标/opportunity、任务、指标、预算/权限与统计设计是否适定；
3. `M0-QD`：建立最小 realised-QD archive/emitter/descriptor/selector 闭环并验证归档正确性；
4. `M0-RFG`：验证 fragment provenance、exact toy、未执行后缀零伪标签和 interaction residual。

`M0-H` 未通过时，不启动长训练、正式主表或方法归因；只允许修复、validator、最小反例和低成本 smoke。它暂停的是有问题的当前运行，不是删除 QD 或降级 RFG。

## 当前代码与验证结论

当前权威实现边界 `M0-H + M0-V + M0-QD + M0-RFG + G0` 已落成真实 Python 包，包含合同、realised-QD、三个 emitter、candidate-fragment graph、receipt-grounded provenance、fragment replay、masked duration-aware RB-SF-SAC、validator、registry、ledger、G0 gate、CLI、toy 和性能 smoke。

2026-07-29 的冻结验证结果：

- `148` 项测试通过：单元 `114`、属性 `7`、集成 `5`、泄漏 `21`、性能 `1`；无 skip/xfail；
- Ruff 全通过；`src/tests/scripts` 共 `99` 个 Python 文件编译通过；
- CLI 的 `0/2/3/4/5` 退出码及 dry-run 六条进程路径全部通过；
- frozen performance smoke 六项通过；
- UTF-8、JSON-compatible YAML、Markdown 本地链接、旧工程 10 个复用文件 hash 和当前源码快照检查通过；
- 标准 sdist/wheel 构建成功；wheel 已在仓库外临时目录完成真实导入、toy console entrypoint 和 G0 dry-run console entrypoint 验证；
- toy code gate 为 `GO_TO_M1`，但 `scientific_eligibility=false`，正式项目 G0 仍为 `NOT_EVALUATED`。

主要产物位于 `reports/toy-g0-report.json`、`reports/performance-smoke-report.json`、`reports/cli-matrix/cli-matrix-report.json`、`reports/repository-validation-report.json` 和 `reports/dist/`。完整解释见新增状态文档。

常用命令：

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m pytest -p no:cacheprovider
python -m ruff check src tests scripts
python scripts/run_toy_g0.py --output reports/toy-g0-report.json
python scripts/run_performance_smoke.py --config configs/toy/performance_limits.json --output reports/performance-smoke-report.json
python scripts/run_cli_matrix.py --output-directory reports/cli-matrix
python scripts/validate_repository.py --root . --output reports/repository-validation-report.json
python scripts/audit_c2_training_suite.py --output reports/benchmark-qualification/c2/training-suite-audit-v1.json
```

当前环境复用了 `md_qd_swarm/.venv` 的 Python 3.13.5 与 PyTorch 2.13.0 CPU。该环境未安装 NumPy，PyTorch 会发出初始化警告；现有代码不依赖 NumPy，所有学习测试和性能专项均实际运行，未被跳过。

no-QD、random ensemble 和单一 robust policy 只用于诊断 QD 的边际贡献。一次相当、少量 seed 不显著或一个场景失败，不能删除 QD 或降级 RFG。必须先复现并完成多层归因，再对确认的载体或算法问题做首个 2--3 轮有明确假设的调整周期和冻结 holdout 复验；这只是首次审查节点，不是最多只能改三次。仍未解决时只暂停扩大实验并进入 `USER_REVIEW_REQUIRED`；冻结、取消或转向必须由用户确认。

官方 C² 只有三张固定地图，不能单独充当深度 RL 训练集。`configs/external/c2_training_suite.json` 已冻结后续训练结构：官方 `cubicle_office/open_plan_office` 只作 development 接入检查，官方 `octa_maze` 作冻结外部检查；另需经过许可、hash、结构多样性与逐图 runtime admission 的 C²-compatible 三维地图族，才允许长 QD/RL 训练。当前审计状态是 `TRAINING_NOT_READY`，因为 C²b/C²c 和新地图族还未完成，详见训练说明。

“不成功”不等于“方法不行”。任何比较前先通过 `M0-V`：检查场景是否过易、过难或不够丰富，目标是否合法/可达/可观测，任务是否可解，指标是否有区分度，权限/预算是否公平，统计功效是否足够。只有这些层通过后才允许归因 QD、RL 或 RFG。也不能因为自有方法输了就宣布场景有问题；场景/任务问题必须由 validator、target/opportunity audit、oracle 和与方法身份无关的 baseline bracket 证明。

## 旧代码如何复用

`md_qd_swarm` 是工程母体，不是只读废料：

- 抽取 canonical hash、finite diagnostics、atomic JSON 等纯函数；
- 迁移 ActionToken、receipt、source-observation binding、hard mask、duration、checkpoint 与 realised-QD 黄金测试；
- 重写解耦的 `qd-archive-v0`、pad+mask RB-SF-SAC、fragment provenance 和统一 replay；
- 完整旧 selector 继续隔离运行作端到端回归基线；
- 不继承 RiverMark/CityLite 坐标、固定路线库、四机默认、目标真值和旧结果。

## 评价不能只看一个分数

QD 至少同时报告：archive 多样性、archive 质量、在线 selection gain/regret、任务质量与安全、archive/训练计算成本。RFG 另外报告 `CPE-LCA`、真实共享率、negative transfer、calibration 和 wall-clock。

## 历史与证据文档

`md_qd_swarm` 的历史踩坑材料已复制归档到 `docs/历史踩坑档案`：220 份 Markdown、1 份 P01--P31 JSON 注册表；另新增总索引与禁止重犯清单。原始 `md_qd_swarm` 文件未删除或改写。复制材料是历史证据，不是当前执行权威；每次实验必须把相关历史坑登记进 `M0-H`，而不是只把文档放在目录里。

所有 BCRR、MIQD-DIRECT、legacy-first 和早期 RFG/no-QD 裁决也继续保留为历史证据。它们顶部的“当前路线覆盖通知”优先于历史正文；任何“no-QD 相当即删除 QD”“QD 推迟到 M3”“RFG 必须先脱离 QD 成立”的旧命令均已失效。

## 不可突破的边界

- `aerocity-bench` 在本阶段严格只读，不读取 blind/private test；
- 不为方法结果修改 benchmark、场景、split、指标或权限；
- 不用距离自动发现替代 FoV、LOS、surface orientation、dwell 和 `source_observation_id`；
- 不删除困难 seed、失败运行、timeout、OOM 或慢地图；
- 不把参与调参的任务称为 blind holdout；
- 不复制无许可证第三方源码，不上传 GitHub；
- M0 前不启动 Isaac 长训练、完整 MIQD 大矩阵或 BCRR；
- 不通过无限调参、挑 seed 或不记账的额外预算强保某个具体机制。
- 不把一次失败写成 RFG-SAC 停止/降级；任何谨慎转向必须有独立复现、多轮调整、审查报告和用户确认。
