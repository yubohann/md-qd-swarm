# C²-Explorer 运行时 Overlay 准入记录

日期：2026-07-31

状态：`RUNTIME_INTERFACE_ADMITTED / CANDIDATE_DIVERSITY_NOT_READY / LOCAL_RAW_EVIDENCE`

## 这次实际证明了什么

隔离的 C² C++ overlay 已完成原生编译，并在 `cubicle_office` 进行了 2 架上游 MARSIM 四旋翼的真实运行。方法侧只能选择 C² 当时已发布且 `legal_mask=true` 的 frontier ID；它不能发布 B-spline、控制点或任意轨迹。上游 C² planner 仍是唯一的轨迹生成与执行者。

运行时聚合证据位于：

- `reports/benchmark-qualification/c2/overlay-runtime-admission-v1.json`
- `reports/benchmark-qualification/c2/m0-v-validity-gate-v1.json`

聚合结果：

| 项目 | 结果 |
| --- | ---: |
| 决策窗口 | 15 |
| 公开合法候选总数 | 29 |
| 被原生路径检查屏蔽的候选 | 1 |
| 有至少一个合法候选的窗口 | 15 / 15 |
| 有至少两个合法候选的窗口 | 9 / 15 |
| 绑定且已执行的原生回执 | 8 |
| 有控制命令和实际位移的无人机 | 2 / 2 |
| selector 解析或绑定错误 | 0 |
| OOM | 否 |

原始 `selector-runtime.json` 仅本机保存。它包含候选 ID、传感来源 ID、执行状态和位置类运行证据，不能上传 GitHub。公开汇总只保存上述数量、状态和原始证据的 SHA-256。

## 第二场景与多场景候选审计

同一隔离 overlay 随后在上游 `open_plan_office` 的原始安全起飞点 `(5, 1, 1)`、`(3, 1, 1)` 完成了第二次真实双机 smoke。该图在当前 `c2_protocol.json` 中是 `diagnostic_only`，所以它可以检查运行时接口是否只在一个地图偶然工作，**不能**充当第二张 development 图，也不能用于调参或主表结果。

| 场景 | 协议角色 | 决策窗口 | 有 ≥1 合法候选 | 有 ≥2 合法候选 | 合法/屏蔽候选 | bound / applied / rejected receipt | 状态 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `cubicle_office` | development | 15 | 15 / 15 | 9 / 15 | 29 / 1 | 8 / 8 / 0 | runtime admission PASS |
| `open_plan_office` | diagnostic_only | 14 | 14 / 14 | 6 / 14 | 27 / 0 | 9 / 8 / 1 | runtime admission PASS |

两份公开聚合和只读多场景审计分别是：

- `reports/benchmark-qualification/c2/overlay-runtime-admission-v1.json`
- `reports/benchmark-qualification/c2/overlay-runtime-admission-open-plan-v1.json`
- `reports/benchmark-qualification/c2/overlay-candidate-diversity-v1.json`

最后一份报告状态为 `NOT_READY`，原因只有两个：development 场景数仍是 `1 < 2`；`cubicle_office` 仍有 `6/15` 个窗口没有至少两个合法、路线血缘绑定的候选。`open_plan_office` 的 `8/14` 个此类窗口也被完整保留为诊断信息，但不会用它凑 development 数量。该报告只读取上述公共 aggregate JSON，既不读取也不输出私有原始 selector 记录。

## 这次没有证明什么

这不是目标搜索、覆盖率、QD、强化学习、RFG 或基线性能结果。尤其不能把“`cubicle_office` 为 9/15、`open_plan_office` 为 6/14 窗口至少两个合法候选”改写成“每一个窗口都有充足的 QD/RL 选择空间”。

仍保持打开的五项 M0-V blocker：

1. 三场景 runtime target-opportunity closure：LiDAR 证据尚未与同一 C² collision/LOS geometry、私有目标、FoV、表面朝向、dwell 和确认回执闭合。
2. 多场景私有目标合法性与难度审计。
3. 每窗口合法、非重复、同类型、带路线血缘的候选多样性。
4. random、sweep、frontier、greedy/auction、learning 的同预算基线矩阵。
5. timeout、OOM、重试和排除运行的正式失败分母。

## 对下一步的约束

下一步是扩展 C²b 的真实观察机会链和候选多样性审计，不是启动长时间 QD/RL 训练。任何将本次 smoke 用作方法胜负、目标确认率或论文主表的做法都不允许。
