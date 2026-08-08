# HM3D 适配与任务协议修订计划

<!-- direction-aligned-2026-08-01 -->
> **2026-08-01 状态对齐：** 本文保留原始证据。当前论文主线、文献审计和执行优先级以[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)和[自有方法权威科研执行计划](自有方法权威科研执行计划.md)为准；AeroCityBench 保持只读，HM3D runtime 未验证不得写成正式结果。

更新时间：2026-07-31（场景真实性与三维适用性审查版）

> **2026-08-01 方向对齐：** 论文主张已收敛为 `realised-QD + receipt-gated conservative fragment credit`，RB-SF-SAC 保留为候选级 RL 后端。最新 64/92 文献全文审计、传感器取舍和 GoalSwarm 定位见[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)。本计划的 runtime/ESDF/target/H15/P09 顺序不变。

配套风险登记见[室内 HM3D 主实验与室外验证风险登记及处置计划](室内HM3D主实验与室外验证风险登记及处置计划_2026-07-31.md)。所有 HM3D 长训练、室外载体选择和跨域结论必须同时满足该登记表与本计划；风险登记不授权提前进入只读的 AeroCityBench。

## 一、先把边界说清楚

HM3D 是真实室内扫描场景数据集，不是原生的多四旋翼搜索强化学习 benchmark。HM3D 提供建筑几何、官方场景版本和官方 train/validation/test 划分；本项目在这些场景之上公开定义多四旋翼搜索任务协议。因此论文中使用的准确名称是：

`HM3D-derived multi-UAV active-search task suite`

不能写成“HM3D 原生支持多无人机搜索”，也不能把 Habitat 的二维地面导航网格当作四旋翼自由飞行空间。

HM3D 原论文的规模是 1,000 个真实室内三维重建、超过 10,600 个房间、约 1,920 层和约
112,500 m² 可导航面积；官方 PointNav 划分是 800/100/100（train/validation/test）。单场景
floor area 约 49--2,172 m²、1--8 层、1--93 个房间。这里的“层数”和 Habitat 地面机器人
navmesh 不是四旋翼可飞体积的证明；四旋翼必须重新做净空、ESDF、跨高度连通和观测机会审计。

## 二、为什么采用外部场景加自定义任务

算法论文通常使用公认外部 benchmark，以便比较可信；只有当任务本身是论文贡献时，才承担完整 benchmark 的场景、任务、基线和长期维护。我们的核心贡献是 `realised-QD + RFG-enhanced RB-SF-SAC`，不是重新发布一个场景数据集，所以采用中间路线：

| 层次 | 来源 | 责任 |
| --- | --- | --- |
| 真实建筑 | 官方 HM3D 场景与官方 split | HM3D/Habitat |
| 三维飞行空间 | 从 HM3D 几何派生的 3D ESDF/距离场或等价体素表示 | 本项目预处理，并公开 hash |
| 飞行与传感 | 统一四旋翼动力学、碰撞几何、LiDAR/RGB-D 和控制频率 | 本项目协议 |
| 搜索任务 | 多机、自由高度、隐藏目标、确认规则、通信/故障事件 | 本项目协议 |
| 方法比较 | 相同物理时间、传感器频率、规划调用和计算预算 | 本项目评测器 |

## 三、必须完成的适配

### 1. 场景与划分

- 只读取官方 HM3D 场景文件和官方 scene-level split。
- 每个场景记录 `scene_id`、数据集版本、资产 SHA-256、坐标系、派生飞行空间 hash 和生成器版本。
- train/validation/test 的 scene ID 不能重叠；目标种子、布局种子和调参记录不能把 test 真值带入方法。
- 当前代码只完成 manifest 合同，HM3D 资产尚未在本仓库运行；状态是 `protocol_only`，不是 `runtime_admitted`。
- 官方仓库没有从零生成 HM3D 建筑的命令；它的 `scale_comparison/compute_scene_metrics.py` 和
  `quality_comparison/run_sim_extraction.sh` 都要求用户先取得授权的 `.basis.glb/.glb`，并且依赖
  Habitat-Sim。本机当前没有这两项，所以不能把官网预览视频冒充本地渲染或把空目录当训练集。
- 当前已保存的官方预览只用于人工检查：
  `E:/HM3D_2026_papers_and_repos/HM3D_official_scene_preview_00000/`。
  它们不是本机四旋翼运行证据；正式 admission 必须来自原始资产和可复核的审计 JSON。

### 2. 真正的三维飞行空间

- 必须由碰撞几何生成 3D occupancy/ESDF 或 mesh distance field。
- 必须验证机体尺寸、旋翼/机身碰撞、跨楼层高度和起降可行性。
- 2D navmesh 只能作为地面导航参考，不能授权自由飞行。
- 未通过三维碰撞和 reset 审计的场景只能留在开发阶段，不能进入正式主表。
- 每个场景必须生成并保存 `HM3DThreeDSuitabilityAudit`，至少包括：
  `vertical_span_m`、`free_flight_volume_m3`、`connected_height_band_count`、
  `vertical_opportunity_fraction`、相对固定高度控制的 `fixed_altitude_control_delta`。
  只有 `eligible` 才能进入 QD 三维压力集；只有 floor count、2D navmesh 或一张 dollhouse 图时保持
  `pending`，不能凭乐观判断放行。
- “三维”与“适合 QD”是两件事：如果固定高度控制与自由高度控制几乎没有差异，场景可以作为
  HM3D 任务，但不得用来宣称 QD 的三维优势；应进入 `no_material_difference` 记录或单独层级。

### 3. 目标与机会

目标不能是任意随机空间点。评测器应把目标绑定到合法表面或对象实例，并依据公开规则生成 evaluator-private 目标。一次确认必须同时满足：

`range + FoV + LOS + surface orientation + dwell + source_observation_id`

方法只能看到公开传感器观测和确认回执，不能读取目标坐标、目标 ID、目标数量、目标真值、故障真值或 test seed。

### 4. 多机和动力学

开发协议暂定 `N={2,4,6}`，与当前 HM3D 适配配置一致；最终主矩阵仍需和权威计划冻结的资源预算统一，不得在看到结果后临时改规模。所有方法使用同一四旋翼动力学、控制频率、机体碰撞几何、传感器模型、物理时间和规划调用预算。

### 5. 指标

HM3D 原生 ObjectNav 的 SR/SPL 不能作为唯一主指标。主任务报告：

- confirmed-recall AUC 或时间归一化确认率；
- 三维覆盖/观测机会质量和重复覆盖；
- 碰撞、能量、通信和恢复延迟硬约束；
- QD archive coverage、quality、selection regret；
- RFG receipt utilization、负迁移率和学习曲线样本效率；
- 团队规模变化、成员删除和通信丢失下的 paired resilience loss。

不能把这些指标任意加成一个总分，安全和隐私先作为硬门。

## 四、方法主链不改变

HM3D 适配不意味着删除 QD、RFG 或 RB-SF-SAC：

1. QD 产生并保存行为差异真实存在的候选；
2. RB-SF-SAC 在候选集合中评价和改进；
3. 只有真实执行的 ActionToken、applied trajectory 和 receipt 才能写回 realised archive；
4. RFG 只复用有 provenance 的已执行片段；
5. no-QD、单一 robust policy、random ensemble、greedy/auction repair 和图策略是同期对照，用于判断 QD/RFG 是否真的必要，而不是预先删掉主链。

若结果不好，必须按实现/集成、目标机会、任务可解性、场景丰富度、指标协议、统计和机制的顺序排查。场景太简单、目标无机会、飞行空间错误或预算不公平，不能直接归因于算法失败。

## 五、训练集、尺寸和可自定义边界

- **训练集不是 500 张新 HM3D 地图。** 主训练使用官方 train 场景（约 800 个），validation 用于
  选择 QD/RL/RFG 超参数，test/holdout 只在规则和代码冻结后使用。每个真实场景通过公开 seed
  生成许多 episode：起点、目标表面、目标数量、传感器噪声、通信丢包、故障时刻和 `N={2,4,6}`。
  这样扩展的是 episode 数，不是篡改建筑或伪造 HM3D 场景。
- **尺寸不是一个固定数字。** 每个 `.glb` 有自己的坐标范围，`bounds_m` 必须从资产读取并写入
  manifest；不能用示例场景的 131.77 m² floor area 推断全部 HM3D，也不能把 43.52 m² 地面机器人
  navmesh 当作无人机自由空间。
- **允许自定义的是任务，不是官方资产。** 可以统一加入四旋翼动力学、机体碰撞、LiDAR/RGB-D、
  隐藏目标确认、通信/故障和预算；不能移动墙体、改 test 场景、混入目标真值或改官方 split。
- **程序化场景的定位。** ProcTHOR/HSSD 等说明程序化生成可被社区认可，但本项目若使用，只能
  标成 `synthetic-pretrain` 或机制调试集，并与 `HM3D-only` 结果分开；程序化地图不计入 HM3D
  数量，也不能替代真实场景 holdout。

## 六、现实性与三维性裁决

本计划不是“HM3D 一定适合无人机”的乐观承诺，也不是“HM3D 只能二维”的悲观结论：原始数据是
三维扫描网格，但主流 Habitat 用法常把它降为固定高度的地面导航。是否有足够高度、遮挡和跨楼层
责任，必须逐场实测。若大多数场景 `ineligible` 或 `no_material_difference`，应收窄论文主张，
而不是偷偷把 2D 结果写成三维 QD 胜利。

## 七、三套载体的关系

- **HM3D-derived suite**：主开发和大规模训练/泛化场景来源；先完成协议和 manifest，再接入 Habitat/Isaac 运行时。
- **C²/MARSIM**：独立四旋翼动力学和控制链复核；当前仍是 `VALIDITY_NOT_READY`，不能替代 HM3D 的大规模训练，也不能提前写算法胜负。
- **AeroCityBench**：高保真城市验证，按用户要求只读；不修改地图、目标、split、私有真值或指标来迁就结果。

## 八、阶段门

| 阶段 | 允许做什么 | 当前状态 |
| --- | --- | --- |
| M0-HM3D-contract | manifest、split、隐私、三维飞行空间、传感公平和风险证据合同 | `CONTRACT_PASS`；只代表失败闭合代码可用 |
| M0-HM3D-risk | 对 H01--H15、D01--D09 运行统一机器审计 | `RUNTIME_NOT_READY`；禁止正式训练 |
| M0-HM3D-runtime | 授权资产、Habitat-Sim、3D flight-space、reset、目标机会 closure | 待做；本机当前缺资产/依赖 |
| M0-HM3D-3D-audit | 逐场 suitability audit 和固定高度对照 | 待做；未通过不得训练 |
| M1-development | train/validation 训练与基线矩阵，冻结预算 | 待做 |
| M2-mechanism | 调整 QD emitter、descriptor、RFG 粒度和 RB-SF-SAC，保留预注册记录 | 待做 |
| M3-holdout | 只在冻结 test/外部载体上一次性评测 | 待做 |

在 M0-HM3D-risk 与 M0-HM3D-runtime 都通过前，不启动长训练，不生成正式论文主表，也不宣称
HM3D 结果证明算法有效。统一审计命令为：

```powershell
.\.venv\Scripts\python.exe scripts/audit_indoor_outdoor_risks.py `
  --output reports/indoor-outdoor-risk-audit-current.json
```

当前无真实 evidence manifest 时返回码 `2` 和 `RUNTIME_NOT_READY` 是预期的失败闭合结果，不是
脚本故障。只有合同语义检查可使用 `--contract-only`；其 `CONTRACT_PASS` 不授权真实训练。

## 九、对文献审查的落地

`E:/HM3D_2026_papers_and_repos/HM3D_2026论文逐篇任务与复用审查.md` 中的复用原则已落实为代码约束：

- 借鉴 ReCuriosity/RVN-Bench 的 scene-level split 和 episode manifest；
- 借鉴 safety-critic 的候选轨迹与安全距离审计，但不把训练期 ESDF 当作测试时私有真值；
- 借鉴 DeCoNav 的同步多机器人 rollout、通信 freshness 和失败分母；
- 借鉴 Uni-LaViRA 的地面 Habitat 分支与空中动力学分支隔离；
- 借鉴 FloVerse/TopoExplore 的派生场景和选择困难分析，但不把其二维导航任务冒充自由飞行搜索。

本文件描述的是适配计划，不是已经完成的 HM3D 实验结果。

## 十、正式实验前置实施对齐（2026-07-31）

具体执行、代码产物和 fail-closed 条件已经统一到 [HM3D 正式实验前置实施与代码落实计划](HM3D正式实验前置实施与代码落实计划_2026-07-31.md)。该文档把本计划的运行准入收紧为 P01--P10，并明确拆开两个门：

- P01--P09 是正式实验启动门；全部真实通过后才是 `FORMAL_EXPERIMENT_READY`。
- P10 是冻结 test 主矩阵完成门；分母和原始结果完整后才是 `FORMAL_RESULTS_READY`。

当前已实现 `evaluation.hm3d_preflight`、冻结配置、审计脚本、H15 JSON loader 和相应拒绝测试。它们完成的是合同和取证接口，不是 HM3D runtime。没有合法资产 manifest、A-B-A 回放、3D ESDF、真实机会、H15 15 行实测、基线/机制 validation 矩阵和协议 freeze artifact 时，状态继续为 `RUNTIME_NOT_READY`。

<!-- HM3D_EXPLORATION_V2_CODE_SYNC_2026_08_02 -->
## 2026-08-02 HM3D exploration-v2 代码同步状态

本轮已将 HM3D 主任务从旧的 `legacy_target_search / confirmed-recall` 单次目标确认链，迁移为 `hm3d-multi-uav-exploration-v1` 在线多步三维探索链。旧目标搜索只保留为 `secondary_semantic_confirmation`，不再作为 P07 主任务准入门槛。

已落地的代码与配置：

- 公共合同：`src/aerocity_method/contracts/exploration.py` 定义 belief、frontier、team candidate、execution receipt 和 transition。
- 在线运行时：`runtime/hm3d_belief.py`、`runtime/hm3d_frontiers.py`、`runtime/hm3d_candidates.py`、`runtime/hm3d_trajectory.py` 实现公开传感回执、稀疏 belief、3D frontier、候选组和连续轨迹参数化。
- 评价层：`evaluation/hm3d_exploration.py`、`evaluation/hm3d_exploration_metrics.py` 将主指标切换为 `Explored-Free-Flight-Volume-AUC_time`，并保留 `Final-Coverage@Budget`、`Success@90%-Coverage`、右删失 T90、地图正确性、通信和能耗诊断。
- RL 基线层：`learning/vanilla_sac.py`、`learning/masked_ppo.py` 新增同候选接口的严格 vanilla masked discrete SAC 与 masked PPO；`learning/rb_sf_sac.py` 新增 `enable_cost_critics`，避免把带 cost heads 的 RBSFSAC 伪装成普通 SAC。
- 正式实验配置：`configs/external/hm3d_multi_uav_exploration_protocol.json`、`hm3d_exploration_metric_registry.json`、`hm3d_exploration_baseline_matrix.json`、`hm3d_exploration_mechanism_matrix.json`。
- 正式实验入口：`scripts/run_hm3d_p07_exploration_smoke.py`、`assemble_hm3d_p07_exploration_pilot.py`、`run_hm3d_p08_mechanism_matrix.py`、`train_hm3d_exploration_selector.py`、`freeze_hm3d_p09_protocol.py`、`run_hm3d_formal_exploration_matrix.py`。

当前仍不是正式实验结果。P07/P08/P09 脚本会在缺少真实 Isaac/HM3D runtime identity、完整失败分母、H15 传感器证据或 P09 freeze 条件时输出 `RUNTIME_NOT_READY` / `P09_FREEZE_REFUSED`，不会生成正式主表。AeroCityBench 继续严格只读，不进入 HM3D 主实验链。
