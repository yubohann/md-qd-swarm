# C²-Explorer 候选池审计说明

<!-- direction-aligned-2026-08-01 -->
> **2026-08-01 状态对齐：** 本文保留原始证据。当前论文主线、文献审计和执行优先级以[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)和[自有方法权威科研执行计划](自有方法权威科研执行计划.md)为准；AeroCityBench 保持只读，HM3D runtime 未验证不得写成正式结果。

日期：2026-07-30

状态：几何候选有余量；任务有效性仍未就绪。

## 本轮做了什么

我们只读加载 C²-Explorer/MARSIM 的三张冻结 PCD 占用几何，从空闲表面和边界约束生成 evaluator-private 的几何候选。候选坐标、表面单元和候选 ID 没有写入报告，也没有进入自有方法进程。

Open Plan Office 使用 ASCII XYZ PCD，Cubicle Office 和 Octa Maze 使用 binary XYZ PCD。读取器现在严格校验三维 `x y z` 字段、float32 声明和点数，避免因为文件编码不同而把合法场景误判为失败。

## 实际聚合结果

| 场景 | 占用单元数 | 几何候选数 | 方向分布 | 结论 |
| --- | ---: | ---: | --- | --- |
| `cubicle_office` | 234,515 | 93,541 | -X 23,935；-Y 26,159；+Y 22,827；+X 20,620 | 有几何余量 |
| `octa_maze` | 267,805 | 158,577 | -X 39,549；-Y 39,719；+Y 39,690；+X 39,619 | 有几何余量 |
| `open_plan_office` | 219,652 | 49,130 | -X 13,770；-Y 11,990；+Y 9,600；+X 13,770 | 有几何余量 |

机器可读报告：`reports/benchmark-qualification/c2/candidate-pool-audit-v1.json`。

## 不能据此声称什么

这些数字只证明占用几何存在足够多的表面偏移候选，不证明候选是合格搜索目标，也不证明目标可被传感器观测。仍缺少：

1. evaluator-private 目标实例、目标资产和 invalid-target ledger；
2. 与 C² 碰撞几何一致的 LOS、FoV、距离、表面朝向和 dwell 审计；
3. 真实机会报告、oracle 可行性/难度 bracket、overlay action schema 和同任务基线 bracket；
4. 正式失败分母。

因此 C² 的 M0-V 仍必须保持 `VALIDITY_NOT_READY`。本轮结果只能作为后续目标生成器的候选头部数据，不能被当作搜索任务已经成立。

## 可复现实验入口

- 配置：`configs/external/c2_candidate_pool_audit.json`
- 审计脚本：`scripts/audit_c2_candidate_pools.py`
- 读取器：`src/aerocity_method/adapters/c2_private_target_candidates.py`
- 自包含读取器测试：`tests/unit/test_c2_candidate_pool_audit.py`

脚本需要本地存在被 `.gitignore` 排除的 C² checkout；GitHub 仓库只保存配置、代码和聚合报告，不上传外部 checkout 或 PCD 大文件。
