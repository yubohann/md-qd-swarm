# C²-Explorer M0-V 任务有效性门槛记录

日期：2026-07-30

状态：VALIDITY_NOT_READY / PRECONDITIONS_PASS / LOCAL_ONLY

## 结论

C²-Explorer/MARSIM 目前已经通过了三场景公开地图进度见证、公开传感接口见证、M0-H 历史防回归门槛、场景资产闭包、A-B-A 冷启动 reset 审计，以及静态 overlay 动作合同审计；但还不能作为自有方法的正式算法对比 benchmark。原因不是 C² 失败，也不是 QD+RL/RFG 失败，而是任务有效性层仍缺少目标搜索语义、合法观测机会、oracle/bracket、运行时 overlay 准入、基线 bracket 和正式失败分母。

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

1. TARGET_SEARCH_SEMANTICS_MISSING：还没有把 C² 公开地图进度转换成自有三维目标搜索任务的目标定义。
2. TARGET_OPPORTUNITY_AUDIT_MISSING：还没有机器审计 range、FoV、LOS、表面朝向、dwell 和 source_observation_id。
3. ORACLE_BRACKET_MISSING：还没有 oracle 可行性和上界分数，所以不知道任务是否太简单、太难或不可行。
4. OVERLAY_RUNTIME_ADMISSION_MISSING：静态动作合同已就绪，但隔离 C++ overlay 还没有在运行时生成候选、验证路线并完成唯一轨迹所有权仲裁；仍绝不能从外部 Python 直接抢发 C² 的 B-spline 轨迹。
5. BASELINE_BRACKET_MISSING：还没有在同一任务层上跑 random、frontier、greedy/auction 和学习基线。
6. FORMAL_FAILURE_DENOMINATOR_MISSING：smoke 的失败和重试已有记录，但正式方法对比的失败分母还没有冻结。

公开传感接口的通过只说明方法将来可以从公开上游 topic 读取状态和几何观测，并在 receipt 中绑定 source_observation_id。它不证明目标可见、视线无阻、停留时间足够，也不允许读取 evaluator-private target truth。

## 为什么这是正确状态

如果现在把 C² 标成“adapter ready”或“方法可对比”，会犯两个错误：

- 把公开建图进度误当成目标搜索任务有效性；
- 把上游 C² 自主 FSM 的运行结果误当成自有 realised-QD + RFG-enhanced RB-SF-SAC 的算法结果。

因此 M0-V 的状态必须是 VALIDITY_NOT_READY。这不是否定旧方法，而是在保护旧方法：只有先把任务层、观测层、基线层和失败分母定义清楚，后续 QD+RL/RFG 的胜负才有科研意义。

## 下一步

下一步应优先补任务层审计、C² overlay 和任务语义，而不是启动长训练：

1. 定义 C² 目标搜索任务层：目标生成、公开/私有字段、合法确认条件。
2. 实现 opportunity compiler：range、FoV、LOS、surface normal、dwell、source observation lineage。
3. 做 oracle/bracket：先证明三场景任务既非无解，也不是 trivial。
4. 设计隔离 overlay：DecisionSnapshot -> existing candidate ID -> single trajectory owner -> applied route receipt。
5. 在 overlay 通过后，再接入旧方法链：QD 候选 archive、RFG 片段复用、RB-SF-SAC/RFG-SAC 选择器。
6. 最后再跑 random/frontier/greedy/auction/learning baselines 的同预算对照。

补充进展：目标的公开/私有字段与机会编译器的纯 Python、fail-closed 合同已完成，见 [C²-Explorer私有目标与机会编译合同](C²-Explorer私有目标与机会编译合同_2026-07-30.md)。它尚未拥有真实 C² 目标、LOS 几何或运行时 witness，故第 1--2 步仍未完成，两个 blocker 保持开启。

## 回归验证

本轮新增门槛通过以下验证：

- uv run --frozen --extra rl --extra dev pytest tests/unit/test_c2_m0_v.py tests/unit/test_c2_scene_reset.py tests/unit/test_c2_m0_h.py tests/unit/test_c2_adapter.py
- uv run --frozen --extra rl python scripts/audit_c2_m0_v.py --root . --config configs/external/c2_m0_v_validity_gate.json --output reports/benchmark-qualification/c2/m0-v-validity-gate-v1.json

针对性测试应包含 M0-V、场景/reset、M0-H 和 C² adapter；仅保留既有 PyTorch/NumPy 环境警告。
