# C²-Explorer 决策接口与自有方法接入审查

<!-- direction-aligned-2026-08-01 -->
> **2026-08-01 状态对齐：** 本文保留原始证据。当前论文主线、文献审计和执行优先级以[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)和[自有方法权威科研执行计划](自有方法权威科研执行计划.md)为准；AeroCityBench 保持只读，HM3D runtime 未验证不得写成正式结果。

日期：2026-07-30

状态：`SOURCE_AUDITED / ADAPTER_NOT_IMPLEMENTED / LOCAL_ONLY`

上游：`Robotics-STAR-Lab/C2-Explorer@fd1c76a49a4453f91da4984e123b56932c5382f3`

机器可复查结果：[决策接口审计 JSON](../reports/benchmark-qualification/c2/decision-interface-audit-v1.json)

## 结论

C²-Explorer/MARSIM 的原生运行链可作为三维多无人机探索的强基线，也已具备公开地图增长的旁路观测证据。但它**没有现成的“外部候选池输入或策略选择”接口**，因此尚不能诚实地写成 `realised-QD + RFG-enhanced RB-SF-SAC` 的可运行 adapter。

最重要的禁止项是：不得让 Python 方法向 `/planning/bspline_<drone_id>` 随意抢发完整轨迹。该话题虽然可被下游轨迹服务器订阅，但上游 C² 的 FSM 会自主重规划并发布到同一话题；两套发布者会竞争控制权。此外，接收回调只检查 `traj_id` 递增，当前没有在回调中完成数值有限性、点数/阶数/结点形状或碰撞可行性校验。它不能承担自有方法 ActionToken 的安全入口。

因此当前裁决是：`REQUIRES_ISOLATED_OVERLAY`，不是“C² 不可用”，更不是放弃 QD+RL。正确做法是保留锁定提交的原生 C² 基线，在独立构建 overlay 中增加明确的高层决策边界；待 M0-H/M0-V 通过后再实施。

## 实际数据流

```text
公开触发 /move_base_simple/goal
  -> C2ExplorationFSM
  -> C2ExplorationManager.planExploreMotion()
  -> C++ 私有 AllocationCandidateSet / region_tour_ / frontier 选择
  -> C++ 生成 bspline::Bspline
  -> /planning/bspline_<drone_id>
  -> traj_server
  -> /quad_<id>/planning/pos_cmd_<id>
  -> MARSIM 动力学、LiDAR、地图更新和下一轮 C² 自主重规划
```

这说明旧方法并非不能复用，而是其“选择完整联合候选”的位置必须放在 C² 的**候选生成后、轨迹执行前**。目前上游把这一步封装在同一个 C++ 进程中，且 `AllocationCandidateSet` 是私有结构，ROS 不会发布其可供外部选择的候选清单。

## 已核对的源码事实

| 对象 | 上游事实 | 对接含义 |
| --- | --- | --- |
| 启动 | FSM 订阅 `/move_base_simple/goal` | 这是启动探索，不是每一轮候选选择接口。 |
| 高层规划 | FSM 调用 `planExploreMotion()` | C² 自己决定网格、frontier、tour 和下一观测点。 |
| 候选集 | `AllocationCandidateSet` 在 `C2ExplorationManager` 私有区 | 外部 Python 不能得到规范候选 ID、成本矩阵和合法掩码。 |
| 执行轨迹 | FSM 发布 `bspline::Bspline` | 完整 B-spline 是低层执行物，不应直接充当未经验证的高层 action。 |
| 重规划 | FSM 在轨迹到期、frontier 覆盖或定时条件下返回 `PLAN_TRAJ` | 外部发布者会与原生 FSM 争夺 trajectory owner。 |
| 轨迹服务器 | 仅拒绝未递增 `traj_id` | 不能作为外部方法的充分安全检查。 |

源码锚点：

- `external/baselines/c2-explorer/src/swarm_exploration/exploration_manager/src/c2_exploration_fsm.cpp`：ROS 接口、`planExploreMotion()`、B-spline 发布和重规划状态机；
- `external/baselines/c2-explorer/src/swarm_exploration/exploration_manager/include/exploration_manager/c2_exploration_manager.h`：私有 `AllocationCandidateSet`；
- `external/baselines/c2-explorer/src/swarm_exploration/plan_manage/src/traj_server.cpp`：B-spline 接收条件；
- `external/baselines/c2-explorer/src/swarm_exploration/bspline/msg/Bspline.msg`：消息字段。

## 可复用什么，不能偷换什么

可复用的是 C² 的场景、MARSIM 动力学、LiDAR 点云、建图、候选/局部轨迹生成、上游 collision-aware planner 和原生 C² 基线。它们为旧方法提供了更真实的三维运行载体。

不能偷换的是研究对象：C² 原生自动完成了任务分配和路线选择，因此“只在外面观察它的 B-spline”不等于自有 QD+RL 做出了选择。旁路的 occupancy/known-map 点云也只能用于任务适定性和公开进度观测，不能冒充 confirmed recall、目标真值或 RFG 收益。

## 后续隔离 overlay 的最小合同

只有外部任务的 `M0-H` 历史回归审计、`M0-V` 可解性/指标/预算审计通过后，才允许建立 `c2-rfg-overlay`。它必须满足：

1. 原生 C² checkout、原生 launch 和 baseline 运行一字不改，继续用锁定提交比较。
2. overlay 在独立 build/worktree 中实现，记录 patch、commit、容器和输入输出 schema；不污染 `external/baselines/c2-explorer`。
3. 每个决策窗只产生一个公开 `DecisionSnapshot`：规范候选 ID、候选片段、合法 mask、公开地图/agent state、预算和 hash；不含场景真值、未来 frontier 结果或 evaluator-private 数据。
4. 自有 `realised-QD + RFG-enhanced RB-SF-SAC` 只返回一个已存在的 candidate ID 或受限参数，不能提交任意 B-spline。
5. C++ overlay 用现有 map、collision、动力学和约束路径生成器把选择变成 B-spline；失败时生成 receipt，并保持单一 trajectory owner。
6. 每一轮保存 ActionToken、candidate manifest、applied trajectory、fragment receipt、replan 原因和成本；RFG 只用 provenance 一致的已执行片段更新。
7. overlay 必须通过同一地图、同一起点、同一预算的原生 C² 对照 smoke，另做非法 candidate、重复 action、时序竞争和 reset 反例测试。

## 当前下一步

先完成 C² 外部 development task 的 M0-V：冻结团队地图并集规则、可公开观测的进度指标、真实可行 witness、1/2 UAV 公平预算、development/holdout split 和失败分母。这个任务审计会决定 C² 是否值得承载 QD+RL；它不能由某次方法分数决定。

本审查不修改 `aerocity-bench`，也没有开始自有方法训练、改写上游 C²、接入 BCRR 或读取任何 blind/private 测试。
