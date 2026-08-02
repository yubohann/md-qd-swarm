# C²-Explorer 隔离 Overlay 动作合同

日期：2026-07-30

状态：`SCHEMA_READY / RUNTIME_NOT_ADMITTED / LOCAL_ONLY`

## 这次完成了什么

已经完成一个只能选择既有候选、不能注入任意轨迹的高层动作合同：

```text
DecisionSnapshot
  -> OverlayAction（只选一个已有且合法的 candidate_id）
  -> C++ overlay 生成并验证轨迹
  -> AppliedRouteReceipt
```

其中 `DecisionSnapshot` 记录公开观测来源 ID、候选 ID 清单、合法掩码、公开状态哈希、候选清单哈希和固定决策预算。自有的 realised-QD + RFG-enhanced RB-SF-SAC 将来只能返回其中一个合法 `candidate_id`，不能返回 B-spline、控制点、knots 或任意路线。

## 已强制的规则

1. `candidate_id` 必须已经存在于 `DecisionSnapshot`，且对应 `legal_mask=true`。
2. 动作必须绑定 snapshot ID、candidate manifest hash 和 legal-mask hash，防止使用过期或被替换的候选清单。
3. 动作 JSON 字段严格白名单；`knots`、`pos_pts`、`yaw_pts`、`control_points`、`trajectory_points`、`bspline` 和 `full_trajectory` 一律拒绝。
4. `c2-overlay` 是唯一允许写入 applied route receipt 的 trajectory owner；receipt 必须回绑 snapshot、action、token、candidate 和 manifest。
5. 所有输入仍经 public/private boundary 检查，目标真值和 evaluator-private 字段不能进入方法输入。

## 这次没有完成什么

这不是已运行的 C++ overlay。当前没有声明：

- C² 已经导出真实候选清单；
- C++ 已把候选重新生成成合法 B-spline；
- 路线已经过 collision、动力学和时序验证；
- 原生 FSM 与 overlay 已在运行时完成唯一所有权仲裁；
- 任意目标搜索、QD、RL 或 RFG 的效果已经成立。

因此 M0-V 中原来的 `OVERLAY_ACTION_SCHEMA_MISSING` 已被更准确的 `OVERLAY_RUNTIME_ADMISSION_MISSING` 取代。静态 schema 通过是运行时接入的前提，不是运行时接入本身。

## 可复查对象

- 合同实现：`src/aerocity_method/adapters/c2_overlay.py`
- schema witness：`configs/external/c2_overlay_schema.json`
- 审计器：`scripts/audit_c2_overlay_schema.py`
- 审计报告：`reports/benchmark-qualification/c2/overlay-schema-audit-v1.json`
- 反例测试：`tests/unit/test_c2_overlay.py`、`tests/unit/test_c2_overlay_schema_audit.py`

## 下一步

在独立 worktree/build 中实现最小 C++ overlay，继续保持 `external/baselines/c2-explorer` 锁定且不修改。它必须从原生 C² 生成候选清单，校验路线并输出 receipt；随后在同一地图、起点和预算下运行 native C² 与 overlay 的配对 smoke。只有这些证据齐全，才能解除运行时 overlay blocker，并把旧方法链接到 C² 的真实候选选择位置。
