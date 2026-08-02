# C²-Explorer 视线走廊预筛选记录

日期：2026-07-30

状态：`DEVELOPMENT_ONLY`。本记录不关闭 M0-V，不构成 C² 运行时传感、碰撞、目标资产、oracle 或算法效果证据。

## 本次修复的具体问题

上一版私有目标生成器只检查目标表面外侧 `0.2 m` 的局部空隙。它可能把一个虽然能放置、但从合法观察距离向外看被 PCD 占据几何遮挡的表面选为目标。因此合成机会审计仅得到：

| 场景 | 上一版可观察目标 |
| --- | ---: |
| Cubicle Office | 4 / 8 |
| Octa Maze | 5 / 8 |
| Open-plan Office | 6 / 8 |

这不是 QD、RFG 或强化学习的失败，而是目标生成的前置合法性不足。

## 新的私有预筛选

开发期目标候选现在还必须存在一条固定的、表面法向观察走廊：

- 目标外侧 `2.0 m` 的观察位在冻结世界边界内；
- `2.0 m` 位于已冻结的 `0.5--8.0 m` 观测距离内；
- 从该观察位到目标的 PCD 直线采样（`0.05 m` 步长）不穿过占据体素；
- 该信息只保留在 evaluator 侧，方法输入、archive、replay、checkpoint 和公开聚合报告均没有目标坐标或目标 ID。

这是一条保守的 PCD 几何预筛选，不是飞行器碰撞检查，也不是 C² 运行时 LiDAR/相机的真实观测序列。正式机会仍须同时由运行时 pose、时间戳、唯一 `source_observation_id`、FoV、LOS、表面朝向与 dwell 证明。

## 重跑结果

在 `cubicle_office`、`octa_maze`、`open_plan_office` 三个冻结开发场景中，预筛选后的候选池分别为 `56,861`、`88,247`、`41,750`。按四个垂直法向均衡选择 8 个私有目标后，合成见证均为 `8 / 8` 可观察：

| 场景 | 合成机会 | 状态 |
| --- | ---: | --- |
| Cubicle Office | 8 / 8 | PASS |
| Octa Maze | 8 / 8 | PASS |
| Open-plan Office | 8 / 8 | PASS |

对应的可复现开发期聚合报告是：

- `reports/benchmark-qualification/c2/private-target-generation-v1.json`
- `reports/benchmark-qualification/c2/synthetic-opportunity-calibration-v1.json`

## 仍然未关闭的门槛

`TARGET_OPPORTUNITY_AUDIT_MISSING` 仍保持开启，直到真实 C² 运行时记录的传感器位姿和 observation ID 经同一套 evaluator 编译器验证。`TARGET_SEARCH_SEMANTICS_MISSING`、oracle/bracket、overlay 运行时准入、基线 bracket 和正式失败分母也均未关闭。

## 回归证据

`tests/unit/test_c2_private_target_candidates.py` 新增了：遮挡走廊拒绝、清晰面保留、观察位越界拒绝、传感距离不合法拒绝，以及缺失冻结传感合同拒绝。运行：

```powershell
uv run --frozen --extra rl --extra dev pytest tests/unit/test_c2_private_target_candidates.py tests/unit/test_c2_private_target_generator.py tests/unit/test_c2_private_opportunity_calibration.py
uv run --frozen --extra rl --extra dev python scripts/audit_c2_private_target_generation.py --root . --config configs/external/c2_private_target_generation.json --output reports/benchmark-qualification/c2/private-target-generation-v1.json
uv run --frozen --extra rl --extra dev python scripts/audit_c2_synthetic_opportunities.py --root . --config configs/external/c2_private_target_generation.json --output reports/benchmark-qualification/c2/synthetic-opportunity-calibration-v1.json
```
