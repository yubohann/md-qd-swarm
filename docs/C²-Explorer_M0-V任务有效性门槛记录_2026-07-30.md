# C²-Explorer M0-V 任务有效性门槛记录

日期：2026-07-31

状态：VALIDITY_NOT_READY / PRECONDITIONS_PASS / C²a COMPLETE / C²b 公开传感子门 COMPLETE / LOCAL ONLY

## 结论

C²-Explorer/MARSIM 已通过三场景公开地图进度见证、公开传感接口、M0-H 历史防回归、场景资产闭包、A-B-A 冷启动 reset 与静态 overlay 动作合同。`cubicle_office` 上也已完成 C²a 三路可行性 bracket：冻结 8 个 evaluator-private 目标、30 秒、2 架上游 MARSIM 四旋翼下，构造性 evaluator oracle 为 4/8，原生 frontier 为 1/8，公开 sweep 为 0/8。

2026-07-31 更新：C²b 的**公开传感运行子门**已在三张官方图上闭合。每次均使用上游 MARSIM 双四旋翼、PID、frontier planner 和 30 秒观测窗，未修改 planner、控制或动力学；时间同步的 LiDAR pose/cloud witness 分别为 `cubicle_office=305`、`open_plan_office=152`、`octa_maze=281`，两架无人机均有有效 witness，且无输入错误、空点云或同步拒绝。公开报告只保存计数、状态和完整性哈希；私有 witness、目标、位姿、`source_observation_id` 和目标确认分数均不上传。

这仍不足以让 C² 成为自有方法正式算法对比 benchmark。可行性 bracket 不等于真实 runtime target-opportunity closure，也不等于运行时存在可供 QD/RL 选择的规范候选池。当前缺口不是 C² 或 QD+RL/RFG 失败，而是跨场景任务有效性、运行时候选/轨迹来源、overlay 准入、统一基线 bracket 和正式失败分母尚未闭合。

2026-07-30 更新：`scene-reset-gate-v1.json` 已在 `open_plan_office`、`cubicle_office`、`octa_maze` 三个冻结场景上通过。它只证明上游场景资产与公开启动状态在 A-B-A 冷启动下可复现；不证明目标任务、真实可观测机会、overlay 安全或任何方法效果。

本轮新增机器门槛：

- 配置：configs/external/c2_m0_v_validity_gate.json
- 审计器：src/aerocity_method/adapters/c2_m0_v.py
- CLI：scripts/audit_c2_m0_v.py
- 报告：reports/benchmark-qualification/c2/m0-v-validity-gate-v1.json
- 测试：tests/unit/test_c2_m0_v.py

本轮新增的公开传感接口门槛：

- 配置：configs/external/c2_observation_schema_gate.json
- 审计器：src/aerocity_method/adapters/c2_observation_schema.py
- 运行时探针：scripts/external_smoke_helpers/c2_observation_schema_probe.py
- 报告：reports/benchmark-qualification/c2/observation-schema-gate-v1.json
- 测试：tests/unit/test_c2_observation_schema.py

本轮新增的运行时公开传感证据门：

- 配置：configs/external/c2_runtime_observation_gate.json
- 审计器：src/aerocity_method/adapters/c2_runtime_observation_gate.py
- CLI：scripts/audit_c2_runtime_observation_gate.py
- 公共报告：reports/benchmark-qualification/c2/runtime-observation-gate-v1.json
- 测试：tests/unit/test_c2_runtime_observation_gate.py

本轮新增的静态 overlay 动作合同门槛：

- 合同：src/aerocity_method/adapters/c2_overlay.py
- 配置：configs/external/c2_overlay_schema.json
- 审计器：scripts/audit_c2_overlay_schema.py
- 报告：reports/benchmark-qualification/c2/overlay-schema-audit-v1.json
- 测试：tests/unit/test_c2_overlay.py、tests/unit/test_c2_overlay_schema_audit.py

## 已经满足的前置条件

M0-V 报告确认以下前置条件为真：

- C² 协议能加载，configs/external/c2_protocol.json 仍为 v3 合同。
- reports/benchmark-qualification/c2/audit-v5.json 状态为 PASS。
- reports/benchmark-qualification/c2/m0-h-history-gate-v1.json 状态为 PASS。
- reports/benchmark-qualification/c2/observation-schema-gate-v1.json 状态为 PASS：open_plan_office、cubicle_office、octa_maze 三场景中，每架无人机的公开 odometry、sensor pose 与 geometry cloud 都稳定存在；非空点云可产生唯一 source_observation_id。
- reports/benchmark-qualification/c2/runtime-observation-gate-v1.json 状态为 PASS：三张官方图均已在统一 12 秒 warmup、30 秒观测窗和 0.05 秒同步容差下，产生双机时间同步的公开传感 witness。该门只闭合 C²b 的输入链，不产生 target score，也不表示 C² 已可用于方法对比。
- reports/benchmark-qualification/c2/scene-reset-gate-v1.json 状态为 PASS；三场景的上游 PCD、launch 与地图 YAML 均已锁定哈希，并分别完成 `A → B → A` 的两机公开 odometry/sensor-pose 冷启动指纹一致性见证。
- reports/benchmark-qualification/c2/overlay-schema-audit-v1.json 状态为 PASS：动作只能选择已有的合法 candidate ID，且 snapshot、legal mask、candidate manifest、单一 trajectory owner 和 applied-route receipt 都有哈希或 ID 回绑。
- 三个 C² 场景都有公开地图进度 witness：open_plan_office、cubicle_office、octa_maze。
- 三个 witness 都只读取公开 /sdf_map/occupancy_all_<agent_id>，没有读取目标真值或隐藏 evaluator 信息。
- 每个 witness 都记录了 CPU、内存、swap、PID、warmup、observe 和速度上限。

三场景公开进度值如下：

| 场景 | 团队去重占据表面体素增长 | 状态 |
| --- | ---: | --- |
| open_plan_office | 84,121 | PASS |
| cubicle_office | 49,008 | PASS |
| octa_maze | 52,890 | PASS |

这些数值只表示公开 occupied-surface map 的团队去重增长，不是自由空间覆盖率、目标确认率、任务成功率，也不是 QD、RL 或 RFG 的收益证据。

## 仍然阻塞正式对比的六个问题

2026-07-31 状态对齐：C²a 已经提供了单场景的目标定义、8 个结构合法目标和 oracle 可行性 bracket。因此不能继续把“没有目标语义”或“没有 oracle”写成 blocker。它们仍不足以关闭 C²b/C²c，原因如下。

1. RUNTIME_TARGET_OPPORTUNITY_CLOSURE_MISSING：三图的 runtime LiDAR pose/cloud 与时间同步 `source_observation_id` 输入链已经通过，但它们尚未与同一份获准的 C² collision/LOS geometry、range、FoV、表面朝向、dwell 和实际 confirmation receipt 闭合。当前 PCD evaluator audit 不能自动替代 C² runtime collision/route adapter；因此报告仍保守地保持 runtime `reachable/observable/opportunity=0`。
2. MULTI_SCENE_TARGET_VALIDITY_MISSING：8 目标与 oracle bracket 只覆盖 `cubicle_office` 的一个独立场景单位，不能把三条策略路线误算为三份独立任务证据。`open_plan_office`、`octa_maze` 及冻结 holdout 都还没有同等 target/opportunity/difficulty 审计。
3. OVERLAY_RUNTIME_ADMISSION_MISSING：静态动作合同已就绪，但隔离 C++ overlay 还没有在运行时生成候选、验证路线并完成唯一轨迹所有权仲裁；仍绝不能从外部 Python 直接抢发 C² 的 B-spline 轨迹。
4. RUNTIME_CANDIDATE_DIVERSITY_MISSING：评估器私有侧的 PCD 几何候选数不能替代 C² 每个运行时决策窗的候选 manifest。只有每窗至少两个合法、非重复、同类、带路线/轨迹 lineage 的候选，并有 legal mask、重复拒绝与 applied receipt，QD/RL 才有真实选择空间。
5. BASELINE_BRACKET_MISSING：C²a 仅是 `public sweep / native frontier / evaluator-only oracle` 三路可行性证据，不是方法矩阵。random、greedy/auction 和学习基线还没有在同一 runtime opportunity 层、同一预算和同一失败账本下比较。
6. FORMAL_FAILURE_DENOMINATOR_MISSING：smoke 的失败和重试已有记录，但正式方法对比的 timeout、OOM、重试和排除运行分母还没有冻结。

公开传感接口的通过只说明方法将来可以从公开上游 topic 读取状态和几何观测，并在 receipt 中绑定 source_observation_id。它不证明目标可见、视线无阻、停留时间足够，也不允许读取 evaluator-private target truth。

## 为什么这是正确状态

如果现在把 C² 标成“adapter ready”或“方法可对比”，会犯两个错误：

- 把公开建图进度误当成目标搜索任务有效性；
- 把上游 C² 自主 FSM 的运行结果误当成自有 realised-QD + RFG-enhanced RB-SF-SAC 的算法结果。

因此 M0-V 的状态必须是 VALIDITY_NOT_READY。这不是否定旧方法，而是在保护旧方法：只有先把任务层、观测层、基线层和失败分母定义清楚，后续 QD+RL/RFG 的胜负才有科研意义。

## 下一步

下一步应优先补任务层审计、C² overlay 和任务语义，而不是启动长训练：

1. C²b：公开 runtime LiDAR pose/cloud 与时间同步 lineage 已完成；下一步把它接到获准的 C² collision/LOS geometry、私有目标确认、range、FoV、surface normal、dwell 和 receipt，形成真实 runtime target-opportunity closure。
2. C²b：设计隔离 overlay：`DecisionSnapshot -> existing candidate ID -> single trajectory owner -> applied route receipt`。
3. C²b：在该 overlay 内证明每个决策窗有至少两个合法、非重复且带 route lineage 的候选；评估侧 PCD 表面池不能用于解除这个 blocker。
4. C²c：再接入 random/frontier/greedy/auction/learning 的同预算对照，并冻结 timeout/OOM/重试分母；此时仍不启动大规模 QD 训练。
5. M1：只有 C²b/C²c 获得准入，才接入 realised-QD、RFG 片段复用和 RB-SF-SAC/RFG-SAC 选择器。

补充进展：目标的公开/私有字段与机会编译器的纯 Python、fail-closed 合同已完成，见 [C²-Explorer私有目标与机会编译合同](C²-Explorer私有目标与机会编译合同_2026-07-30.md)。它尚未拥有真实 C² 目标、LOS 几何或运行时 witness，故第 1--2 步仍未完成，两个 blocker 保持开启。

## 回归验证

本轮新增门槛通过以下验证：

- uv run --frozen --extra rl --extra dev pytest tests/unit/test_c2_m0_v.py tests/unit/test_c2_adapter.py tests/unit/test_c2_feasibility_bracket.py
- uv run --frozen --extra rl python scripts/audit_c2_m0_v.py --root . --config configs/external/c2_m0_v_validity_gate.json --output reports/benchmark-qualification/c2/m0-v-validity-gate-v1.json

针对性测试应包含 M0-V、场景/reset、M0-H 和 C² adapter；仅保留既有 PyTorch/NumPy 环境警告。
