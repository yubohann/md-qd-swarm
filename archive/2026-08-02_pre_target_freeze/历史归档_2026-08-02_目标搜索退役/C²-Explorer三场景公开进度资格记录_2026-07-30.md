# C²-Explorer 三场景公开进度资格记录

<!-- direction-aligned-2026-08-01 -->
> **2026-08-01 状态对齐：** 本文保留原始证据。当前论文主线、文献审计和执行优先级以[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)和[自有方法权威科研执行计划](自有方法权威科研执行计划.md)为准；AeroCityBench 保持只读，HM3D runtime 未验证不得写成正式结果。

日期：2026-07-30

状态：`THREE_SCENARIO_PROGRESS_SMOKE_PASS / NOT_A_METHOD_COMPARISON / LOCAL_ONLY`

## 本记录回答的问题

在不改动上游 C²-Explorer 规划器、控制器、动力学方程、地图、起点或任务逻辑的前提下，锁定的 C²-Explorer/MARSIM CPU/PCL 兼容链能否在三种结构不同的三维多无人机场景中持续运行，并通过公开 ROS 地图话题给出可审计的进度见证？

答案是能。本轮只订阅上游公开的 `/sdf_map/occupancy_all_<agent_id>`，将每条 `PointCloud2` 中的占据表面点以 `0.1 m` 栅格量化，再计算两个无人机当前栅格集合的并集。这个定义避免将两个无人机的点数直接相加而重复计数。

它是“团队公开占据表面体素并集增长”的进度代理，不能称为自由空间体积、真值覆盖率、目标确认率、任务分数，也不能作为 QD、RL、RFG 或多机协同优越性的证据。

## 固定运行条件

| 项目 | 固定值 |
| --- | --- |
| 上游提交 | `Robotics-STAR-Lab/C2-Explorer@fd1c76a49a4453f91da4984e123b56932c5382f3` |
| 无人机数量 | 2，使用上游场景给定起点 |
| 渲染兼容层 | 上游 PCL CPU 路径，不使用 OpenGL |
| 运行兼容改动 | 关闭 200 Hz 仿真/控制热路径日志；不改变规划、控制、动力学方程 |
| 观察协议 | 12 s warmup 后触发，连续观察 30 s |
| 通过门槛 | 团队去重占据表面体素并集增长至少 `1,000` |
| 资源上限 | 16 CPU、12 GiB memory、14 GiB memory+swap、2048 PIDs |

每个案例均由 `scripts/run_c2_qualification_case.ps1` 以 `-ProbeMode TaskProgress` 启动；资格脚本同时要求探针退出码为 0、产物存在、启动进程在探针结束后仍存活，且没有 OOM。

## 三场景结果

| 场景 | 案例 | 团队去重增长（体素） | 两条流就绪 | 探针 / 启动链 / OOM | 结果 |
| --- | --- | ---: | --- | --- | --- |
| `open_plan_office` | `open-plan-office-cpu-2uav-task-progress-v1-r4` | 84,121 | 是 | 0 / 存活 / 否 | PASS |
| `cubicle_office` | `cubicle-office-cpu-2uav-task-progress-v1-r4` | 49,008 | 是 | 0 / 存活 / 否 | PASS |
| `octa_maze` | `octa-maze-cpu-2uav-task-progress-v1-r4` | 52,890 | 是 | 0 / 存活 / 否 | PASS |

机器可复查产物：

- `reports/benchmark-qualification/c2/open-plan-office-cpu-2uav-task-progress-v1-r4/task-progress.json`
- `reports/benchmark-qualification/c2/cubicle-office-cpu-2uav-task-progress-v1-r4/task-progress.json`
- `reports/benchmark-qualification/c2/octa-maze-cpu-2uav-task-progress-v1-r4/task-progress.json`
- `reports/benchmark-qualification/c2/audit-v5.json`
- `reports/benchmark-qualification/c2/m0-h-history-gate-v1.json`

三例都有相应的 `case-summary.json`、`container-inspect.json`、`probe-output.log`、`roslaunch.log` 和 `resource-final.json`，用于复查资源限制、上游起点、探针状态和启动链状态。

## M0-H 历史防回归门

针对 `md_qd_swarm` 历史注册表中与外部 C² 实验相关的 15 个坑，机器 gate 已逐条登记控制、反证条件和证据路径：12 条为 `PASS`，3 条明确标记 `NOT_APPLICABLE`（小样本性能外推、精确状态 clone、真实性晋级）。报告状态为 `PASS`，但它只表示历史控制已登记并可复查，不表示 C² 任务有效性、方法性能或 overlay 安全已经通过。

## 可以与不可以得出的结论

可以得出：C²-Explorer/MARSIM 是可用的三维、多无人机、带传感与建图闭环的外部强基线载体；其三个上游场景在本机 CPU 兼容链下均能产生公开的、团队去重的占据表面进度见证。这满足外部场景资格审查中的最小场景多样性和可观测性证据，但仍只是 `smoke_passed_not_integrated`。

不可以得出：

- C² 的“探索覆盖率”或“目标搜索性能”已经被本记录测量；
- 两机比一机更好，或三个场景的增长值可以横向比较；
- 自有 `realised-QD + RFG-enhanced RB-SF-SAC` 已接入或优于 C²；
- C² 已经是可运行的自有方法 adapter。

后者仍受决策接口审查约束：C² 没有公开的候选池选择接口，外部发布完整 B-spline 会与其 FSM 重规划竞争。若未来建立 adapter，必须先在隔离 overlay 中提供受验证的 `DecisionSnapshot -> existing candidate ID -> single trajectory owner` 边界，不能把旁路探针变成控制入口。

## 后续工作

1. 以这三种场景和固定预算完成外部任务的 M0-H/M0-V：冻结团队地图并集规则、development/holdout 划分、可行性 witness、失败分母和任务指标。
2. 在不改动锁定上游 checkout 的条件下，设计并审计隔离 C++ overlay；仅在其输出候选清单和单一轨迹所有权可验证后才接入旧方法的 QD+RL 决策层。
3. 用同一场景、起点、预算和公开观测完成原生 C² 对照与 overlay 对照；任何 QD、RL 或 RFG 收益必须在此后才可评价。

## 回归验证

```powershell
uv run --frozen --extra rl --extra dev pytest tests/unit/test_c2_progress_metrics.py
uv run --frozen --extra rl --extra dev ruff check scripts/external_smoke_helpers/c2_progress_metrics.py scripts/external_smoke_helpers/c2_task_progress_probe.py tests/unit/test_c2_progress_metrics.py
```

完整验证结果：`pytest tests` 为 `200 passed`，Ruff 通过，外部基线锁定审计为 `PASS`（14 个注册项均 source-locked、10 个 smoke-passed），仓库 UTF-8/链接/注册表验证也为 `PASS`。PyTorch 报告环境中未安装 NumPy 的既有警告，没有跳过任何测试。
