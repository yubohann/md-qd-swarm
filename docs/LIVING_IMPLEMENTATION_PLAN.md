# MD-QD-Swarm 活实施计划

- 最后更新：2026-07-27（本轮收口：强科研主张、旧证据复用边界和 E0-E6 执行顺序）
- 当前阶段：benchmark 重构
- 当前审计基线：`main`（本轮代码与文档同步；精确 SHA 以 `git rev-parse HEAD` 为准）
- 状态值：`not-started`、`active`、`blocked`、`validated`、`retired`

### 2026-07-26 四天半执行锁

从 2026-07-26 起只推进四条会直接决定论文实验是否成立的链，不再新增烟雾矩阵、
合同层或无关重构：

1. 固定 32 目标 manifest，完成水平 `16/8/4 m`、垂直 `2/4/8` 区间的原生 N1；
2. 在同一 N1 上完成 evaluator-private bounded N2 和任务负载校准；
3. 完成至少一个强基线与 Q1R1 的 32 目标原生 N3->N4->N5 receipt 闭环；
4. 完成 realised QD occupancy 和 RL 双 episode 动作变化，再启动冻结队列。

当前预运行审计没有放宽任何 Gate。16 种子、1/2/4/8 机、五种非对称故障加四档
统一截断的 CPU 压力 artifact 共 576 行，最低 realised QD cell 为 5，SHA-256 为
`103F00683A03496EB0A52963309E6F41DBEB8464A76AA2923D2618491D0BB37D`。
它只排除了修正坐标后的 CPU 路线表示必然坍缩，不能替代原生 applied-pose receipt。
旧 `12/6/4 m` N1 因水平网格不嵌套且垂直层缺失，只保留为根因诊断。
包版本、schema、representation 和 tool 版本字符串保持原值；新旧 artifact 只以落盘
时间、source commit 和内容 hash 区分。

本文档是项目唯一的实时执行状态页。它不替代
[重构决策](RESTRUCTURE_DECISION_2026-07-24.md)，而是把决策拆成可执行工作、
实验、验收门和反思记录。架构变化先更新重构决策；进度、证据、阻塞和下一步
在同一个提交中更新本文档。

本轮强科研方案不推翻现有 benchmark，而是把正式矩阵前的科研判定收紧为 E0--E3；
详细复用映射、方法结构、数据划分、统计和剩余时间安排见
[强科研方案执行计划](STRONG_RESEARCH_EXECUTION_PLAN_2026-07-27.md)。旧 534-job queue
尚未启动且未通过终局有效性审计，因此不得直接运行；包及既有 schema/version 字符串保持不变。

## 0. 当前唯一 authority 边界

- 工作空间唯一 authority 是本仓库及其
  `examples/citylite_native_adapter_v1.json` 所绑定的项目内 City-Lite 静态资产。
- `C:\Users\Administrator\rivermark-benchmark` 只允许参考合同思想；项目运行时代码
  和 native 工具禁止导入 `rivermark_benchmark`。
- `E:\rivermark-runs` 是另一个尚不成熟数据集的运行产物，只能用于回顾历史故障，
  不得进入本项目的场景 identity、N0、N1-N5、Gate PASS、admission 或论文结果。
- v1-v14 原生诊断均未通过本项目自有 adapter，现统一标为 `retired external
  diagnostic`。其中发现的三维格点、FOV、render budget 等 bug 可以保留为工程依据，
  但旧计数和 hash 不能继承为新实验结果。
- `30505d9` 的路线协作准入和 `2ddd0df` 的三轴端点采样、步长配置、公开 ViewPose
  hash 继续复用；只撤销外部场景装载与外部 artifact authority。

## 1. 更新规则

所有正式运行首先服从
[实验执行冻结纪律](EXPERIMENT_EXECUTION_POLICY.md)：五天硬时间窗、运行中错误处理、
不机械重跑和版本号绝对冻结均以该文件为准。

### 1.1 实验冻结纪律（必须遵守）

实验在开始运行前必须完成一次集中审计，并冻结实验矩阵、ScenarioSpec、EpisodeSpec、
方法版本、预算、随机种子、基线和统计终点。冻结后不得因为历史上发现了一个非致命
问题就边跑边改设计；否则同一实验会被反复重定义，结果无法比较，也会把时间消耗在
浅层试错上。

运行期间只允许三种处理：

1. **记录**：将问题、复现命令、task/episode hash、影响范围和出现次数写入失败账本，
   保留原始 artifact，不改变正在运行的配置。
2. **隔离**：把受影响 episode 标记为失败或不可用，保留在统计分母中；未受影响的
   episode 继续使用同一个冻结版本完成。
3. **暂停并隔离**：只有发现会使结果失去科学效力的致命错误时才暂停，例如 N0 被
   方法或传感器改变、target/manifest 泄漏、N4/N5 证据伪造、跨 episode receipt
   混用、物理执行与记录不一致，或安全约束未生效。修复保持版本字符串不变，用新的
   文件落盘时间、独立目录和内容 hash 隔离，不能覆盖已开始的运行。

审计未通过时不得启动正式实验。审计通过并开始运行后，新的想法、非致命重构、指标
   偏好和文献启发进入后续 backlog，不得中途改变当前矩阵。每次冻结都要保存冻结
   清单和审计结果，保证之后可以只重跑受影响层，而不是推倒整个实验链。

这不是按日期锁死的甘特图。工作按依赖和证据推进，满足以下任一条件时立即更新：

- 一个 Gate 通过、失败或被撤销；
- 一批 pilot 结束，方差、失败类型或 N0-N5 漏斗发生实质变化；
- 新论文、正式出版版本或作者 GitHub 推翻了关键假设；
- 同类错误连续出现三次，需要进入失败账本；
- ScenarioSpec/EpisodeSpec/MethodSpec、生成器、oracle、runtime、感知或方法合同发生改变；
- 即使没有上述事件，距上次文献和 GitHub 增量审查也不得超过 14 天。

每次更新必须同时改四处：状态快照、对应工作包、决策/失败日志、最后更新日期。
不允许只把任务勾成完成而不附可复现实验、产物路径和内容哈希。

## 2. 最终目标与不可破坏约束

最终目标是建立一个方法独立、真正三维、可在原生 Isaac 中执行的
Rivermark City-Lite SAR benchmark，并验证一个有因果证据的
**context-conditioned online QD archive generation plus constrained RL selection**
方法。只有真实双 episode 更新和配对消融成立后，论文才使用简称
“contextual online QD+RL”。

以下约束优先级高于方法得分：

1. 隐藏目标不得依赖任何被测路线、候选生成器、QD archive 或 RL policy。
2. 方法只能读取公开任务、公开场景和在线观测；目标坐标、N0-N5 loss set
   只对 evaluator 可见。
3. 任务保持三维，不允许把高度、相机视锥、遮挡或飞行动力学压成二维代理。
4. 覆盖、进入相机视锥和语义确认是三件事，分别报告，不能互相代替。
5. 所有方法在同一隐藏任务、起点、物理随机种子和资源预算上配对比较。
6. 失败 episode 必须保留；超时、碰撞、感知失败和通信失败不能从统计中删除。
7. 论文结论由 Gate 和统计证据决定，不因预先选定了 QD、RL 或 VLA 而保留。

## 3. 当前状态快照

### 已验证

- `ScenarioSpec`、方法独立的 `EpisodeSpec` 与单独 `MethodSpec` 已实现；N0/目标 ID 绑定
  `scenario_hash` 和目标生成 seed，fleet/sensor/communication/budget 改变 `episode_hash`，方法 arm 只改变 `method_hash`。
- `generate_targets` 只有 `scenario` 和 `catalogue` 两个输入，N0 只检查传感器无关的
  结构暴露度，不读取任何实验 sensor；scene/layout/overlay 字段和 canonical catalogue 内容摘要均验证。
- 方法只接收 seed-free public spec 和 PublicContext，输出无私有身份的 ActionProposal；
  runtime 单独授权 ActionToken；只有 evaluator 的 N3 集合准入 receipt 后，才投影不含 target ID 的
  count-only public outcome。
- N3 不再读取路线声明的 `target_ids`，只由 evaluator 将选中 ViewPose 路线私下投影到目标几何。
- ActionToken/ActionReceipt 已强制完整 heading、episode/token 绑定、完整 lifecycle、
  有限非负 telemetry 和集合包含关系；伪造证据不能进入 N4/N5。
- QD archive 和 RL value 已按可复用 context cell 条件化，拒绝 receipt replay；frustum descriptor
  使用 scenario 目标数，不再固定除以 8。
- CLI 已分开输出 public/private scenario、episode、public method 和 private manifest；验证时重新生成 manifest、
  核对 manifest hash 和完整 public ViewPose，旧单 TaskSpec bundle 明确拒绝。
- CPU contract bundle 的顶层 envelope 现在显式写入 `benchmark_admission=not-admitted`
  和 `geometry_evidence_kind`，validator 会拒绝任何篡改；这只是防误报，不是 native admission。
- 2026-07-25 最新复核：143 个 pytest case、38 文件 repository checker 和
  Ruff 全部通过；
  新生成器已用连续三维采样、硬核分散选择、显式聚簇中心和几何遮挡证据替代旧的半径/编号逻辑；
  目前 63/63 个结构条件校准行可直接生成；64 目标聚簇的默认半径为 6 m。只有显式
  请求 `cluster_radius=4 m` 且真实容量不足时才会 fail closed，必须改用 6 m 或降低目标数，不能复制目标补数。
- 完整代码与反例记录见
  [2026-07-25 合同重构与复查](CONTRACT_RESTRUCTURE_AUDIT_2026-07-25.md)。
- 历史失败的 100 项防回归清单见
  [历史失败复核](HISTORICAL_FAILURE_REVIEW_2026-07-25.md)。其中只有
  `confirmed`/`guarded` 项可作为当前证据，`open` 项仍禁止写成论文结论。
- 项目自有 City-Lite adapter 已实现 direct-asset hash、工作空间路径、静态选择性
  reference 和 artifact 根约束，见
  [原生资产审计](NATIVE_CITYLITE_ASSET_AUDIT_2026-07-25.md)。完整间接 USD layer
  closure 尚未冻结，所以 `formal_admission=false`，B 仍为 `active`。
- 旧 8-step target-free smoke 已撤销为本项目证据；它来自另一个仓库和数据集，见
  [retired external smoke](NATIVE_TARGET_FREE_SMOKE_2026-07-25.md)。本项目 runtime
  compatibility 子门需要通过自有 adapter 重跑。
- 新增 `native_evidence.py`、`native_n0_n1.py` 和原生证据回归测试：只接受带
  mesh/voxel 证据类型、protected geometry、scene content hash 的 native scan；
  目标 ID 现在绑定 `scenario_hash + generation seed`，manifest 必须可从 seed 完整再生成；
  N1 diagnostic 强制 `coarse/medium/fine`、每目标每分辨率唯一一行，并完整记录
  raycast candidate、rendered-positive、rejected 和 unchecked witness；target-level
  fine-medium membership 仍须在容差内。所有诊断产物明确 `formal=false`。
- `tools/native_geometry_scan.py` 已改为从项目自有 adapter 的 City-Lite selective
  composition 读取原生 USD `Cube`/`Mesh`，通过 stage traversal、`UsdGeom.XformCache`
  和有界三角面表面采样生成结构域 mesh hash、保护几何和 voxel occupancy。
  该工具绕开 Isaac Sim 5.1 中会导致 Kit 进程退出的 `Prim.GetDescendants`、
  `BBoxCache.GetLocalToWorldTransform` 和薄片网格 solid-fill 路径；这只是 native
  geometry scan，仍不是 N1/N2/N3-N5 或 formal admission。旧外部 scan 的 13 域、
  目标容量和 witness 计数全部撤销；adapter v4 已产出新的非正式 geometry artifact，
  但尚无与其 scene hash 匹配的 N1 artifact。
- 本文档已建立为唯一活执行状态页，并从 README、重构蓝图和文献审查互相链接。
- 历史对照（修复前）：11 个 pytest、21 文件 repository checker、Ruff、sdist/wheel 构建均通过，
  81 组 CLI 生成器扫掠也曾通过；随后增加的对抗性最小反例证明现有测试没有覆盖安全边界。
  这些绿色结果仅证明常规合法输入不崩溃，不是合同正确性证明，更不是论文实验。

### 正在进行

- `active`：实现真实三维分布诊断和 benchmark 校准协议；合同 v2 的 CPU 身份链已关闭。
- `active`：从项目自有 City-Lite adapter 导出结构、collider、可飞域和 SAR overlay；
  direct asset 已完成哈希审计，但完整 layer closure、公开结构支撑域和目标生成合同仍未冻结。
- `active`：持续核验 2024-2026 论文正式出版状态与作者代码。

### 尚未完成或被阻塞

- `active`：项目自有 adapter 已核验 direct asset、选择性静态 composition、结构域
  mesh occupancy 和 material subclosure；尚未冻结完整间接 asset inventory、SAR
  结构容量、no-fly/slow zone 和运行时 admission，CPU 圆柱 catalogue 不能替代它。
- `active`（CPU only）：bundle 已输出 evaluator-private N0→N1 audit；旧外部 v1-v14
  sweep 已退休，本项目尚无原生 N1，位置/yaw/pitch 分辨率收敛仍未完成。
- `active`（CPU bounded；依赖 E 才能 formal）：已加入带上下界、路线、动力学、
  通信、避碰、返航和能量约束的 `bounded-oracle-v1`；原生 N1 收敛与正式 N2
  admission 仍未通过。新增 `exact-two-agent-partition-v1` 只做小规模 CPU
  分区诊断，明确 `formal=false`，不能替代 native joint solver。
- `active`（依赖 A/C/F）：N3 到 N4 的原生多机动作执行及 token lineage 仍需接入 Isaac executor；CPU perception core 已完成。
- `active`（依赖 G）：N5 的 semantic/depth、多帧确认核心已完成，但尚未在 taskgen-4 私有 manifest 上完成原生归档闭环。
- `not-started`：1/2/4/8 机和经过 N2 校准的正式任务矩阵。
- `not-started`：原生 contextual online QD+RL 双 episode、因果消融、盲测和功效分析。

### 当前事实、假设和已排除说法

| 类型 | 内容 |
| --- | --- |
| 事实 | `dispersed/mixed/clustered` 已改为连续三维硬核/中心聚簇/混合选择；结果通过最近邻和 close-pair 统计回归。 |
| 事实 | `occlusion` 已由 eligible/blocked ViewPose、遮挡比、可见方位范围和最近 witness 距离计算；CPU 来源明确标为 cylinder-ray。 |
| 事实 | 高度已改为 low-heavy/balanced-3d/high-access 的连续概率分布；每个正式 profile 至少覆盖三个高度带，`stratified-4` 仅诊断。 |
| 事实 | CPU 生成和 N0→N1 审计已经完成；这不等于原生 Isaac 的 N4/N5 搜索确认。 |
| 事实 | 当前 ScenarioSpec/EpisodeSpec/MethodSpec 接受 1/2/4/8 机、8/16/24/32/48/64 目标和四个方法 arm；`stratified-4` 仅诊断。 |
| 假设 | 1/2/4/8 机足以回答单机、多机协作和 8 机扩展性问题；12/16 机暂不增加。 |
| 事实 | `scenario_hash` 与 `episode_hash` 已拆分；跨 fleet/sensor 条件复用同一 ScenarioSpec 和 generation seed 时 N0 和目标 ID 稳定；换 seed 会得到新 ID。 |
| 事实 | Q1R1/Q1R0/Q0R1/Q0R0 共享同一物理 `episode_hash`，只改变 `method_hash`。 |
| 事实 | N0 生成只使用冻结结构几何和传感器无关的结构暴露度；Episode range/FOV/pitch 只影响 N1-N5。 |
| 事实 | PublicContext、heading、proposal/token/receipt/outcome 和 evaluator 绑定的对抗反例均已成为回归测试。 |
| 假设 | 8/16/24/32/48/64 是合理候选数量，但只有分别通过可见性 `N1/N0` 与资源负载 `N2/N1` 校准的配置才能进入正式实验。 |
| 假设 | 平衡资源负载初值为 `0.65 <= N2/N1 < 0.90`；同时单独报告 `N1/N0` 和 `T_oracle/T_budget`，阈值由 pilot 修订。 |
| 已排除 | “81 组 CLI 全通过，所以 benchmark 已完成”。它只证明当前合同没有崩溃。 |
| 已排除 | “增加路线宽度、相机距离或换 VLA 就能修复目标过少”。这些不能修复 benchmark 循环依赖。 |
| 已排除 | “地图覆盖率等于目标搜救成功率”。覆盖不等于 N4，更不等于 N5。 |

## 4. N0-N5 可测漏斗

| 层 | 严格定义 | 必须保存的证据 | 当前状态 |
| --- | --- | --- | --- |
| N0 | 冻结 `scenario_hash` + generation seed 私有 manifest 中的全部合法目标；不随 fleet/sensor/communication/method 改变 | ScenarioSpec、manifest hash、生成器版本、generation seed、稳定目标 ID | CPU 合同已验证；原生资产域待 Gate B/D |
| N1 | 在指定 EpisodeSpec 传感器下，由版本化、多分辨率收敛验证的合法 ViewPose 近似集合判定为可见的 N0 子集 | 采样版本/分辨率、误差区间、ray/depth、FOV、姿态、可见面积、遮挡指标 | CPU bundle audit 已实现且标记 `formal=false`；Isaac 收敛证据待 B/E |
| N2 | 目标知情的多机在同一 EpisodeSpec 的起点、时间、动力学、安全、通信、能量和返航预算下可达的 N1 子集 | 每机轨迹、到达时刻、约束、上下界或最优性 gap | CPU `bounded-oracle-v1` active；formal 依赖 E |
| N3 | evaluator 将方法选出的一个纯几何多机动作链私下投影到 N2/ViewPose 后得到的机会子集 | 一个 token、每机完整 waypoint-heading 链、候选预算、archive/version；路线中无 target ID | CPU 几何投影已验证；原生执行待 Gate G |
| N4 | 物理执行后按实测相机 pose 和 frame timestamp 真正进入渲染视锥的 N3 子集 | 绑定 episode/token 的 applied action、相机 pose、RGB/depth/semantic frame、guard 变更 | `active`：`runtime/perception.py` 已实现投影核心，Isaac executor 接线未完成 |
| N5 | evaluator 私下匹配并满足语义、深度、多帧和去重规则后确认的 N4 子集 | 类别置信度、深度一致性、连续帧、私有目标匹配、误报记录 | `active`：semantic/depth + consecutive-frame 核心已实现，原生归档接线未完成 |

每一层必须输出 retained ID 和相邻层 loss set，不能只存六个计数。正式主表至少报告：

- `N5`、`N5/N0`、`N5/N2`；
- `N1/N0` 可见性轴、`N2/N1` 资源负载轴和 `T_oracle/T_budget` 时间压力；
- `N3/N2` 路线机会效率；
- `N4/N3` 物理执行兑现率；
- `N5/N4` 感知确认率；
- N1 的 ViewPose 数、可见角、可见面积、深度遮挡和最近 witness 距离；
- makespan、每机路程/能量、重复覆盖、空闲时间和负载不均衡；
- 通信字节、延迟、丢包、地图陈旧度、连通时间和 rendezvous/relay 成本；
- 碰撞、最小间距、guard 干预、返航失败、假阳性和重复确认。

## 5. ScenarioSpec / EpisodeSpec / MethodSpec v2 候选设计

旧版一个 `TaskSpec` 同时装目标场景和实验资源条件，这是已确认并在 v2 修复的设计错误。
它曾使目标 ID 随 fleet/sensor/communication 改变，也允许传感器单因素实验换掉隐藏目标。
当前实现已经拆成：

| 层 | 只允许包含 | 明确禁止 | 身份 |
| --- | --- | --- | --- |
| `ScenarioSpec` / `TargetScenario` | scene/layout/overlay 内容 hash、生成器版本与 seed、目标数量与分布、结构/高度/聚簇参数、传感器无关的结构暴露规则 | fleet、实验 sensor、communication、time budget、method arm、路线/archive | `scenario_hash` + generation seed；目标 ID 由两者派生 |
| `EpisodeSpec` / `ResourceCondition` | `scenario_hash`、起点、physics seed、fleet、sensor、communication、时间/能量/计算预算 | method arm、目标坐标、witness 对应、oracle 路线、N0-N5 loss set | `episode_hash`；一个方法独立的物理实验单元 |
| `MethodSpec` / `TreatmentCondition` | `episode_public_hash`、method ID/version、descriptor/context bins、Q1R1/Q1R0/Q0R1/Q0R0 arm | physics seed、目标真值、oracle/N0-N5 | `method_hash`；四个 arm 共享同一 `episode_hash`，配置变化必须改 hash |

同一 `scenario_hash` 必须能在 1/2/4/8 机、不同相机和通信条件下配对复用；这些条件有
不同 `episode_hash`，但 N0 与目标 ID 完全相同。N1 按具体 EpisodeSpec 的传感器重新计算，
因此传感器可以改变“看得见多少”，不能改变“隐藏了什么”。`PublicContext` 必须从已验证的
EpisodeSpec 构造或逐字段比对，不能只比较一个可伪造的 public hash。

三层规范已有 canonical record；Scenario/Episode 有去 seed 的 public projection，MethodSpec 本身公开。方法只能看到
`scenario_public_hash`、公开 scene/分布标签、资源条件和在线观测；目标 seed、physics seed、manifest、
witness mapping 和 evaluator loss set 在 episode 运行期间保持私有，盲测结束后才随复现实验包发布。

### 参数面

下表是需要实现并由校准确认的参数面，不是要求跑完整笛卡尔积。

| 参数 | 初始允许值或范围 | 作用与限制 |
| --- | --- | --- |
| `fleet_size` | `{1,2,4,8}` | 1 是必要单机基线；8 未闭环前不增加 12/16。 |
| `target_count` | `{8,16,24,32,48,64}` | 64 只有在合法空间、分离和 N1 witness 充足时启用。 |
| `spatial_pattern` | `dispersed/mixed/clustered` | 改为真实抑制或聚簇点过程，不再代表支撑圆柱半径。 |
| `cluster_count` | `{0,2,4,8}` | dispersed 必须为 0；其余模式必须与目标数和可用结构容量相容。 |
| `cluster_radius_m` | `{0,2,4,6}` | dispersed 必须为 0；三维半径受结构边界、clearance 和 target 间距裁剪。 |
| `cluster_fraction` | `{0.25,0.50,0.75,1.00}` | `mixed` 中聚簇目标比例；`dispersed` 固定为 0。 |
| `vertical_profile` | `low-heavy/balanced-3d/high-access/stratified-4` | 前三者用于正式任务；`stratified-4` 只做几何诊断。 |
| `structural_context` | `rubble_edge/facade/alley/roof/entrance/elevated_platform` | 目标必须绑定一个可验证结构，不得来自路线。 |
| `occlusion_target` | `low/medium/high` | 是生成后的几何筛选目标，不是按 ID 贴标签。 |
| `recognition_range_m` | `{6,10,14}` | EpisodeSpec 的单因素和遮挡交互变量，不能进入目标生成。 |
| `camera_pitch_deg` | `{0,15,30}` | 正值沿用当前“向下俯视”合同；原生相机外参必须核对。 |
| `time_budget_s` | `{120,300,600}` | 最终难度由 `N1/N0`、`N2/N1` 和理想完成时间共同校准。 |
| `confirmation_frames` | `{1,3,5}` | 3 为中心候选；必须报告延迟和误报权衡。 |
| `communication` | `full/delayed/limited` 加连续参数 | 固定带宽、延迟、丢包、范围并保存实际 packet trace。 |

生成器的固定合法性约束从当前值起步：目标间三维距离至少 1.75 m、障碍物
surface clearance 至少 0.75 m 且不超过配置的 4/6 m、结构邻域 occupancy 至少 0.08。
CPU fixture 使用有限圆柱 proxy；原生 mesh 仍必须重新测量。若某个 cluster 半径和目标数
在真实空间中容量不足，CLI 必须 fail closed 并要求换参数，禁止复制目标或静默放宽约束。

### 分布实现原则

- `dispersed`：在全部合法三维结构支撑域上使用连续采样加硬核最远点选择，
  同时检查区域熵、最近邻距离和高度熵。
- `clustered`：先从公开 SAR 结构中选中心，再在局部三维邻域采样；中心不得
  来自候选路线、历史 archive 热点或隐藏方法输出。
- `mixed`：按 `cluster_fraction` 组合独立的 clustered 和 dispersed 过程，
  最后统一做几何合法性和分离验证。
- 高度按 profile 的概率分布抽样，并要求正式 task 至少覆盖三个高度带；
  不再强制每个带平均轮转。
- CPU 阶段按 cylinder ray 实测 witness 数、可见方向角、遮挡比和最近 witness；
  原生阶段按 raycast 和 rendered depth 实测 witness 数、可见方向角、可见表面积、
  深度遮挡比例、最近 witness 距离和俯仰敏感性，再分箱。
- `local_occupancy` 由目标邻域 mesh/voxel 实测，不再复用 support-site 常量。

## 6. A-J 工作包

### A. 基线、合同和治理

- 状态：`validated`（CPU 合同范围）；原生进程隔离继续在 G/H 验证。
- 科学问题：能否保证任务、方法和 evaluator 的信息边界不可被绕过？
- 已完成：ScenarioSpec/EpisodeSpec/MethodSpec、public/private projection、逐字段和内容摘要 scene/PublicContext、
  完整 waypoint-heading、proposal/runtime authorization、episode/token receipt、public outcome、
  target-ID-free 且 heading-aware 的 N3、N3-admitted count-only outcome、context-cell/replay 防护、
  manifest/ViewPose/catalogue/envelope 防篡改、N2 子集一致性、防御性不可变和静态包边界
  均已实现并进入 CPU 回归测试。静态边界不是进程隔离。
- 待做：在原生多进程 runner 中验证同一边界，并为 split 发布包增加最终盲测泄漏审计。
- Gate A：方法包无法导入私有 manifest；同一 ScenarioSpec 生成同一 N0/目标 ID；只改
  fleet/sensor/communication/method 不改变 scenario；method arm 不改变 episode；错误 layout/overlay/catalogue、伪造 context、
  不完整/负数/跨 episode receipt 和空 heading 全部被拒绝；文档只指向一个现行架构。
- 失败判据：任何 EpisodeSpec 或方法输入改变 N0；route/token 携带 ground-truth target ID；
  evaluator 接受未完成 lifecycle、错误 digest 或不匹配 episode 的 receipt。
- 替代路线：收紧包边界和 evaluator 进程隔离，在恢复实验前先补泄漏测试。

### B. City-Lite SAR overlay

- 状态：`active`；原生 Isaac 场景资产审计是当前工作，不是外部阻塞。
- 科学问题：City-Lite 是否包含足够多、足够多样且可复现的 SAR 结构支撑域？
- 实施：增加瓦砾边缘、倒塌入口、屋顶避难点、狭窄街道、立面/阳台、临时救援点，
  冻结 collider、语义 class、no-fly/slow zone、起降区和公共结构 ID。
- Gate B：overlay 与 layout 有内容哈希；六类结构均有合法三维支撑域；无漂浮、穿模、
  贴障碍或极空旷目标；不同方法读取到完全相同的公开场景。
- 失败判据：某结构只能靠放宽 clearance 生成，或 48/64 目标无法满足分离和 N1。
- 替代路线：减少正式最大目标数或增加公开 SAR 结构，不能通过复制目标补数量。

### C. ScenarioSpec / EpisodeSpec / MethodSpec v2 与 taskgen v4 统一 CLI

- 状态：`validated`（CPU 合同和分布参数面）；原生 catalogue 参数仍待 B/E。
- 科学问题：一次命令能否完整、无歧义地定义任务难度、机群、传感器和通信预算？
- 已完成：三层 spec、1/2/4/8 机、8/16/24/32/48/64 目标、public/private bundle、旧 bundle 拒绝、
  hash/确定性再生成验证；空间模式、聚簇、连续高度、分离和结构 clearance 参数均已进入 CLI 和 scenario hash。
- 待做：连续通信参数；CLI 分两步冻结 scenario、实例化 episode，构建后立即 validate，
  分别输出 `scenario_hash`、私有 manifest hash 和 `episode_hash`。
- Gate C：所有允许值有边界测试；非法组合 fail closed；help、schema、序列化和 hash 一致；
  同一 scenario 可跨资源条件复用且目标 ID 稳定；旧 `taskgen-1` bundle 不被静默解释为 v2。
- 失败判据：同一任务存在两个规范表示，或私有 seed/target 泄漏进公开包。
- 替代路线：先发布最小 v2 子集，未校准参数保持禁用而不是给默认假值。

### D. 三维目标生成器

- 状态：`active`（CPU 点过程和诊断已实现；原生 mesh/raycast/depth 尚未关闭 Gate）。
- 科学问题：分布标签是否真的对应可测的三维空间差异和 SAR 结构语义？
- 已完成：连续三维候选、硬核最远点分散、显式中心/半径聚簇、mixed 组合、概率高度 profile、
  cylinder-ray 遮挡筛选、结构 provenance、私有分布/N0→N1 diagnostics 和容量失败。
- 已完成：原生 mesh/voxel occupancy、Isaac collider raycast、bounded rendered-depth/semantic checks；待做：可见面积/遮挡统计和完整 ViewPose 收敛。
- Gate D：不同 pattern 的最近邻距离、区域熵、Ripley K/配对相关和高度熵方向正确；
  同 seed 可复现；任何方法路线变化不改变 manifest；每个目标有结构与几何证据。
- 失败判据：标签分类准确率接近随机、目标数靠重复/放宽约束补齐、或退化到少数高度平面。
- 替代路线：使用预计算合法支撑域加条件点过程；仍不足则降低 task count，不伪造难度。

### E. 收敛验证的 ViewPose 近似集合与 N1

- 状态：`not-started`，依赖 B/D。
- 科学问题：N1 是真实可见上限，还是离散 ViewPose 太稀造成的假漏失？
- 实施：在公开可飞域中按位置、yaw、pitch 多分辨率采样；用 collider raycast 粗筛，
  用 rendered depth/semantic 精验；保存 witness 几何和相机外参。
- Gate E：加密 ViewPose 后 N1、每目标 witness 数和遮挡分箱在预注册容差内收敛，并报告
  离散近似误差/不确定区间；独立渲染复核一致；
  低/中/高遮挡在实测指标上显著可分。
- 失败判据：N1 随分辨率持续大幅上升，或 raycast candidate→rendered-positive/rejected
  分区出现无法由几何/标定解释的系统性异常。
- 替代路线：自适应细化边界 ViewPose，使用置信区间而不是宣称单一精确 N1。

### F. N2 oracle 与任务负载校准

- 状态：`active`（CPU bounded）；formal Gate F 仍依赖 E 和原生证据。
- 科学问题：在同一物理和时间预算下，理想目标知情机群究竟能到达多少目标？
- 实施：建立含加速度、速度、避碰、相机姿态、通信/返航约束的多机 oracle；小实例求精确解，
  大实例给可核验上下界和 optimality gap。
- 本轮修复：CPU oracle 对每个活动无人机对使用分段线性相对运动的连续最小距离，
  不再依赖一秒采样判定碰撞；嵌套 fleet 记录 incumbent 来源并避免有界贪心使更大机群
  静默丢失较小机群已达目标。该修复仍是 CPU diagnostic，不能替代 native guard/collision receipt。
- Gate F：小任务对精确 solver 一致；大任务重复稳定并报告 gap；先按 `N1/N0` 报可见性，
  再按 `N2/N1` 把资源负载分成可行、平衡、过载，初始阈值分别为 `>=0.90`、
  `0.65-0.90`、`<0.65`，同时报告 `T_oracle/T_budget`，最终由 pilot 冻结。
- 失败判据：oracle 比可执行强基线更差，或 N2 对 solver seed/时间上限高度不稳定。
- 替代路线：不称“ideal optimum”，改称有界 oracle 并把上下界都带入结论。

### G. N3 候选动作与 N4 原生执行

- 状态：`not-started`，依赖 A/C/F。
- 科学问题：一个候选多机动作能否原样进入 controller、guard 和仿真，并留下完整因果链？
- 实施：RouteCandidate 只含公开几何、每架无人机完整 waypoint-heading、region subtask、
  通信/rendezvous 事件和当次剩余预算，不含 `target_ids`；写入绑定 episode/method/action budget 的单一 token；保存
  selected/admitted/commanded/guarded/applied 差异、相机 pose 和 frame timestamp。
- Gate G：1/2/4/8 机均可重放同一 token；N3 只取一个兼容链；N4 由渲染帧计算；
  guard 修改动作时仍可追溯；碰撞/超时也产出 receipt。
- 失败判据：执行器暗中重规划却不记账，或多条路线取并集制造不存在的观测机会。
- 替代路线：缩小动作 horizon、增加闭环 retask 频率，但每次重规划都生成新 token。

### H. N5 感知、安全和通信

- 状态：`not-started`，依赖 G。
- 科学问题：进入视锥后能否可靠确认目标，并在有限视野、未知障碍和通信退化下安全完成？
- 实施：方法可见的检测 track 与 evaluator 私有 ground-truth matching 分离；实现
  semantic+depth+多帧确认、目标去重、误报注入和 perception-aware guard；保存 packet trace、
  map staleness、连通图、relay/rendezvous 和 guard 干预。
- Gate H：在标注帧上给出 precision/recall、校准误差和确认延迟；N5 必为 N4 子集；
  full/delayed/limited 条件可复现；安全失败不被过滤。
- 失败判据：只用真值 ID 确认、把进入半径当识别、或安全层改变任务却无 receipt。
- 替代路线：先使用冻结且独立评测的视觉模型；VLM/VLA 只能作为感知或高层规划消融。

### I. Context-conditioned online QD + constrained RL

- 状态：`not-started`；CPU scaffold 的 context/receipt/固定分母漏洞已修复，但没有原生双 episode 因果证据。
- 科学问题：多样候选 archive 和在线约束选择是否在相同计算/感知预算下产生互补因果收益？
- 实施：公共 context 条件候选生成和 context-conditioned value/selector；descriptor 分母来自
  ScenarioSpec/EpisodeSpec，禁止硬编码目标数；只从已验证 receipt 的 realised descriptor 和确认比例学习；
  archive 项绑定 representation/version 并周期复评；奖励显式处罚碰撞、误报、重复、能量和超时。
- Gate I：真实 episode 1 的 receipt 改变 episode 2 的 archive/selector 和实际动作；Q1R1、Q1R0、
  Q0R1、Q0R0 行为可区分；计算量配平；held-out 任务上 Q1R1 有预注册的实际效应。
- 失败判据：archive 只改分数不改动作、R0 仍学习、Q0 仍调用 archive、或收益只来自更多计算。
- 替代路线：先分别修正 QD 候选生成或约束 RL；若因果试验否定互补性，重定义方法，不靠改名掩盖。

### J. 正式实验、统计和发布

- 状态：`not-started`，依赖 A-I。
- 科学问题：结论能否跨任务和随机性复现，而不是由少数目标、无人机或成功 episode 驱动？
- 实施：冻结 train/validation/test、配对 seeds、pilot 方差、功效分析、正式矩阵、失败账本、
  一次盲测和 artifact manifest。
- Gate J：所有主结果可从冻结 ScenarioSpec、EpisodeSpec 和 receipt 重算；报告配对差、95% CI、效应量、随机效应、
  多重比较修正和所有失败；代码、配置、模型、数据与图表都有 hash。
- 失败判据：目标或无人机被当独立样本、测试集用于调参、或只报告最好 seed。
- 替代路线：减少因素、保留统计功效；不得用更多但低质量 episode 替代配对设计。

## 7. 实验设计

### 7.1 先做的合理测试：benchmark 校准

不训练方法，先回答题目本身是否成立：

1. **合法性测试**：每个目标的结构类型、clearance、局部 occupancy、三维分离和 mesh 接触。
2. **分布辨识测试**：比较 pattern 的最近邻分布、区域熵、高度熵、cluster purity、Ripley K；
   检验不同标签能否被这些指标区分。
3. **N1 收敛测试**：逐级加密 ViewPose 位置和角度；当 N1 和 witness 分布变化低于预注册容差时停止。
4. **遮挡真实性测试**：raycast 与 rendered depth 交叉验证；人工抽样复核低/中/高遮挡。
5. **双轴校准测试**：固定 scenario 后先测各 sensor 的 `N1/N0`，再对 target count、fleet、预算
   和分布分层求 oracle，以 `N2/N1` 和 `T_oracle/T_budget` 建立可行/平衡/过载档。
6. **复现与泄漏测试**：同 ScenarioSpec 同 `scenario_hash` 和目标 ID；改变 fleet、sensor、
   communication、method、archive 或路线不改变 N0；只允许 sensor 改变 N1。
7. **对抗合同测试**：错误 layout/overlay、伪造 PublicContext、空 heading、负数/不完整/cross-episode
   receipt、错误 token digest 和 route `target_ids` 必须 fail closed。

该阶段才决定 32 目标、300 秒、10 m 和 15 度能否作为中心任务。任何中心值在 Gate F 前
都只是候选配置。

### 7.2 机群规模实验

正式使用 `1/2/4/8`：1 机回答“协作是否必要”，2 机是最小协作，4 机是主要规模，
8 机测试扩展性、重复覆盖、冲突和通信压力。

两组实验不可混为一谈：

- **固定任务规模**：同一 `scenario_hash` 的 32 目标分别实例化 1/2/4/8 机 EpisodeSpec；
  `episode_hash` 不同但目标 ID、physics seed 和嵌套起点集配对（1 机使用公共起点 1，
  2/4/8 机在保留已有起点的基础上追加起点），比较时间、召回、
  重复覆盖、通信和避碰成本。
- **固定单机负载**：候选为 1机/8目标、2机/16目标、4机/32目标、8机/64目标，
  比较单位无人机效率。64 目标必须先过 B-F；不通过就以 N2 校准后的最近规模替代。

为了区分“协作算法”与“总传感器时间”，补充等资源分析：固定总飞行秒数、总候选评估数
和总通信预算，报告原始结果与资源归一化结果。

### 7.3 单因素实验

校准后的中心任务一次只改一个因素：fleet size、target count、spatial pattern、
vertical profile、真实遮挡、time budget、recognition range、camera pitch、通信条件、
confirmation frames。候选中心为 4 机、32 目标、mixed、中遮挡、300 s、10 m、15 度、
delayed、3 帧，但只有 Gate F 可以冻结它。

### 7.4 关键交互实验

优先研究三组有机制含义的交互，不跑完整笛卡尔积：

1. `fleet_size x target_count`：协作增益、过载点和重复覆盖。
2. `occlusion x recognition_range/camera_pitch`：几何机会与感知确认的耦合。
3. `fleet_size x communication`：规模扩大后延迟、丢包、陈旧地图和 rendezvous 成本。

发现强交互后才增加三阶实验；无效交互从主矩阵退休并记录依据。

### 7.5 方法因果实验

在完全相同的 `scenario_hash`、`episode_hash`、起点、物理 seed 和预算上配对运行；方法组只拥有不同
`method_hash`，共享隐藏目标和物理随机性：

| 组 | QD archive | RL selector | 要回答的问题 |
| --- | --- | --- | --- |
| Q1R1 | 有 | 有 | 完整方法是否最好，二者是否互补 |
| Q1R0 | 有 | 无 | 多样候选本身贡献多少 |
| Q0R1 | 无 | 有 | 在线约束选择本身贡献多少 |
| Q0R0 | 无 | 无 | 无学习/无 archive 的匹配预算基线 |

同时做 context 去除、intended/realised descriptor、archive 复评、计算预算和 reward penalty
消融。强基线按问题分层：覆盖规划、frontier/region allocation、通信/rendezvous、
FOV-aware exploration、安全 guard 和目标知情 oracle，禁止把二维覆盖方法称为 N5 基线。

### 7.6 泛化、感知、安全和通信专项

- 按地图/overlay、起点、目标 seed、机群、传感器、密度、遮挡、通信和预算隔离 split；
  test 只运行一次盲评。
- 感知专项改变光照、材质、距离、遮挡和误报干扰，报告 N4 到 N5 的独立变化。
- 安全专项增加未知障碍、窄通道、制动距离和无人机交汇，报告 guard 代价和任务损失。
- 通信专项改变带宽、延迟、丢包、范围、base-station 可达性和 robot failure，比较
  always-connected、rendezvous 和 relay 策略。
- 同质 CF2X 完成全部 Gate 后，才加入有真实每机 sensor/speed/energy/radio vector 的异构机群。

## 8. 统计设计

一个独立样本是：一个冻结 ScenarioSpec/manifest 与一个 EpisodeSpec（含起点和物理随机种子）
下的完整多机 episode。32 个目标不是 32 个样本，8 架无人机也不是 8 个样本。

正式样本数不先拍成 10 或 30。流程是：

1. 在 train split 跑小规模 paired pilot；
2. 估计主要终点 `N5/N2` 的 episode 级方差、配对相关和失败率，同时检查 `N1/N0`、
   `N2/N1` 是否在预注册任务档内；
3. 预注册最小实际效应和允许的 I/II 类错误；
4. 做功效分析并冻结每个 block 的 seed 数；
5. validation 只用于选择和校准，test 只运行一次。

分析报告配对差、bootstrap 或模型型 95% CI、标准化和原始效应量；使用场景/任务 seed
随机效应和方法、fleet、load 固定效应；对多个主终点预先排序，对次要比较做 FDR 或
family-wise 修正。零目标、碰撞、超时、仿真崩溃分别编码，不得统一删除为 missing。

## 9. 方法创新的保留、重构与停止条件

核心创新候选不是“给现有路线套 QD+RL 名称”，而是：

1. 以公开 scene/belief、机群、传感器、通信、安全和剩余预算为 context；
2. 在线生成覆盖不同区域、风险、能量、通信和观测几何的完整多机候选；
3. archive 只用 physical receipt 得到的 realised descriptor 和质量更新；
4. constrained RL 在候选间选择/retask，并对碰撞、误报、重复、通信、能量和超时负责；
5. representation/version 变化后强制重评 archive，旧 fitness 不得静默沿用。

以下证据决定方法路线：

- 若 Q1R0 提高 N3/N2 而 Q0R1 提高 N4/N3 或 N5/N4，保留组合并研究互补机制。
- 若 Q1R1 只因更多候选计算获益，先配平预算；配平后无效则不能宣称 QD 增益。
- 若在线更新不改变下一 episode 的动作，不能称 online RL，回到状态/奖励/更新链排查。
- 若主要瓶颈稳定在 N0-N2，暂停学习，先修 benchmark/oracle；若在 N3-N4，先修执行；
  若在 N4-N5，先修感知。
- VLM/VLA 只有在语言指令、开放词汇目标或语义高层规划被实验证明是瓶颈时才加入。
  它是可检验消融，不是对几何、执行或 benchmark 缺陷的替代品。

## 10. 文献与 GitHub 证据循环

证据审计使用 OpenAlex 发现、Crossref DOI 元数据核验、Semantic Scholar 引用/出版交叉核验、
arXiv 版本核验和作者 GitHub 代码核验。检索命中不等于阅读全文；预印本不写成顶会顶刊；
作者仓库固定到 commit；无法合法取得全文时只使用摘要和元数据层面的结论。

2026-07-25 的增量检索覆盖 `multi robot exploration 3D search rescue`、
`multi UAV search rescue task allocation target distribution benchmark`、
`quality diversity reinforcement learning robotics adaptation` 和对应标题检索。OpenAlex 的
宽查询分别返回 3144、745 和 11021 个结果，噪声很高，因此只纳入人工核验记录。
宽泛 OpenAlex 检索再次证明关键词全文搜索噪声很高；本轮 Crossref DOI 与 arXiv `id_list`
精确查询成功。已有本地全文/版本记录不受影响；API 失败不得记成“零结果”。

| 新增证据 | 核验状态 | 对本计划的实际影响 |
| --- | --- | --- |
| SPACE, IEEE RA-L 2025, DOI `10.1109/LRA.2025.3627118` | Crossref 正式论文；作者仓库 `herolab-uga/SPACE-MAP@a96cd9e42eae23f6956e05edb3d2e4614edffeea` | 支持原生三维 mapping/coverage、动态 robot filtering 和重叠指标；不证明语义 N5。 |
| Cellular-enabled Collaborative Robots Planning and Operations for SAR, ICRA 2024, DOI `10.1109/ICRA57147.2024.10611179` | Crossref 正式会议论文；相关 `herolab-uga/cqlite` 已固定 | 通信网络条件必须进入任务和 receipt，不能只用 `full/limited` 标签。 |
| Communication-Constrained Multi-Robot Exploration with Intermittent Rendezvous, IROS 2024, DOI `10.1109/IROS58592.2024.10802343` | 既有全文审查；作者 sandbox 当前 HEAD `50e0d2079ca2abc56f8cea64932e0eb61f52b269` | 增加等待、连通、rendezvous 和完成时间，不把通信失败藏进最终得分。 |
| A Review of Multi-UAV Task Allocation Algorithms for SAR, 2024, DOI `10.3390/jsan13050047` | Crossref 正式综述 | 支持系统化比较分配机制；许多已知目标分配设定不能冒充未知目标搜索。 |
| Cooperative Aerial Robot Inspection Challenge, arXiv:2501.06566 | 预印本；本轮未核实作者 GitHub | 只作为异构 benchmark 和规模设计线索，正式出版/代码未核实前不作为强基线。 |
| QDAC, ICML 2024, arXiv:2403.09930；RefQD, arXiv:2406.03731 | 既有全文与固定作者代码 | 支持 quality/descriptor 分离、约束更新、archive 版本和周期复评；不提供多机 SAR 证据。 |
| Probabilistic Frontier Prioritization, IEEE RA-L 2026, DOI `10.1109/LRA.2026.3703222`，arXiv:2604.03042v2 | Crossref 正式论文；全文/源码已读 | 其 1/3/4/6/8/10 机、clutter、10/20/30 m 通信和每条件 10 次设计，直接支持 fleet x environment 与 fleet x communication 交互；coverage 仍不等于 N5。 |
| SEAMLiS, arXiv:2607.09959v1 | 预印本；全文与作者代码已读 | 每设置 100 个随机环境、共享 trial 障碍/起点、分别报告碰撞与成功时间；支持配对安全 trial 和失败分类，不支持真正三维相机确认。 |
| PRoID, arXiv:2604.10433v1 | 预印本；全文已读 | 5 个测试地图 x 5 个起点、2-5 机器人、固定/自适应 relay 与 failure 因素，支持把“发现”和“送达 base station”分开。 |

### 10.1 论文实验设计如何约束本项目

| 证据 | 原文实验设计 | 本项目必须照着改的部分 | 不能外推的部分 |
| --- | --- | --- | --- |
| QDAC, ICML 2024 | Walker/Ant/Humanoid，多类 descriptor，多个 QD/QD-RL 基线与消融；10 seeds；IQM 和 bootstrap 95% CI；每个 skill 用 10 rollouts 估计距离与 return | descriptor 达成、quality 和稳定性分开；Q/R 消融真实改变行为；主结果用稳健聚合与区间 | 单机 Brax locomotion 不能证明多机 SAR、通信或 N5 |
| Communication-Constrained MRE, IROS 2024 | 20 城市地图、4 机器人、每条件 10 次、随机聚簇起点、50,000 steps、5-cell 视野、4-cell 通信直径；另有 2 次 Gazebo proof-of-concept | 地图/起点/通信/重复数写进合同；等待、rendezvous、交换量和完成时间单报；仿真 proof 不能代替统计主表 | 二维栅格覆盖不能当三维语义搜索 |
| Probabilistic Frontier, RA-L 2026 | 4 个 `50 x 50 x 2 m` 森林；多档树密度/mixed；1/3/4/6/8/10 机；每条件 10 次；10/20/30 m 通信；双机实机 3 次 | 保留 fleet x clutter、fleet x communication；报告路径重叠、总距离、计算负载和规模饱和 | 95% coverage 与双机 3 次实机不能证明隐藏目标 N5 |
| SEAMLiS, 2026 preprint | 1/2/3 机器人；每设置 100 个随机环境；同一 trial 共享已知/隐藏障碍与初始状态；分报 success、collision、unknown-overlap 和 successful-only time | 安全实验配对同障碍/起点；失败类型单列；成功时间只能与全体失败率一起解释 | 固定高度、Vicon 几何 FOV 和代表性 Isaac rollout 不是原生三维相机证据 |
| PRoID, 2026 preprint | KTH floor-plan train/test；5 test maps x 5 starts；2/3/4/5 机器人；1000-step horizon；10 m 通信；failure 与 relay 周期消融 | scenario、start、fleet、failure 分层；发现、缓存、relay、最终送达分开计量 | 二维 occupancy information delivery 不是语义目标确认 |

完整证据边界和本地 corpus 位置见
[2024-2026 文献审查](LITERATURE_REVIEW_2024_2026.md)。每次增量审查必须回答：

1. 新工作解决的是 coverage、mapping、allocation、communication、safety、perception 还是 search？
2. 是二维、三维还是固定高度？是否有真实相机、semantic/depth 和多机物理执行？
3. 它改变哪个 Gate、指标或基线？若不改变，为什么仍保留？
4. 正式出版、预印本和 GitHub 是否一一对应？代码 commit 和 license 是什么？

## 11. 决策日志

| ID | 日期 | 决定 | 依据 | 再审触发器 |
| --- | --- | --- | --- | --- |
| D-001 | 2026-07-24 | benchmark 先于方法重建 | 路线条件目标导致循环评价 | 只有独立 N0/N1 证明失败才重开 |
| D-002 | 2026-07-25 | 正式 fleet 候选改为 1/2/4/8 | 需要单机拆分协作收益；8 机尚未原生闭环 | Gate G 通过且 8 机不再是控制瓶颈 |
| D-003 | 2026-07-25 | target count 候选为 8/16/24/32/48/64，但由 `N1/N0` 与 `N2/N1` 双轴校准准入 | 数量不等于难度，64 受合法空间限制 | Gate B-F 的容量与负载结果 |
| D-004 | 2026-07-25 | `stratified-4` 降为诊断分布 | 当前平均轮转不符合自然 SAR 分布 | 三个正式 vertical profile 校准失败 |
| D-005 | 2026-07-25 | 方法名称保持工作假设 | 现有 QD/RL 只有 CPU 合同，无原生因果证据 | Gate I 的 paired 结果 |
| D-006 | 2026-07-25 | TaskSpec v2 拆成 ScenarioSpec、EpisodeSpec 与 MethodSpec | 完整 task hash 导致目标随 fleet/sensor 改 ID；把 method arm 留在 episode 又破坏方法配对身份 | 三层模型无法通过跨条件稳定性测试 |
| D-007 | 2026-07-25 | 难度从 `N2/N0` 拆成 `N1/N0`、`N2/N1` 和时间压力 | 原比值混合“根本看不见”和“预算内来不及”两个机制 | pilot 证明替代指标有更强可解释性 |
| D-008 | 2026-07-25 | CPU 合同撤销 validated 状态，正式训练暂停 | 对抗反例可伪造 context/receipt/N4/N5，常规 11 tests 未覆盖 | Gate A 对抗回归全部通过 |
| D-009 | 2026-07-25 | method outcome 只给计数，且必须先通过 N3 准入 | evaluator target ID 和未准入 receipt 都会污染在线学习 | 原生 track ABI 证明需要公开稳定 ID 时再设计独立检测 track，不复用真值 ID |
| D-010 | 2026-07-25 | N2 证据矛盾必须拒绝，不能在 evaluator 内静默与 N1 求交 | 求交会把错误 oracle 包装成较小但看似合法的 N2 | 原生 N1/N2 ABI 改为带证书且能独立验证时再调整入口 |
| D-011 | 2026-07-25 | 所有 hash 输入先规范化并防御性冻结 | `frozen=True` 不会冻结内部 list/set，数值别名会破坏身份唯一性 | schema 迁移时必须重新跑 JSON round-trip 与 hash 等价类测试 |

## 12. 失败账本

### 12.1 2026-07-25 对抗审计

以下不是静态猜测，而是对修复前 `main@1cc0274` 运行的最小反例。F-006 至 F-012 的
首次/最近出现日期均为 2026-07-25，本轮各复现至少一次；修复后要把反例改成永久回归测试。

| 反例 | 当前实测结果 | 直接证据位置 |
| --- | --- | --- |
| Task 使用正确 `scene_id` 但错误 layout/overlay hash | `accepted=true, manifest_count=8` | `src/md_qd_swarm/taskgen/generator.py:74` 只比较 scene ID |
| 相同目标 seed/位置改 fleet | `same_positions=true, same_ids=false, same_manifest_task_hash=false` | `contracts.py:137` 的完整 task hash 被用于 `generator.py:120` 的 target ID |
| `seed=0,count=8,dispersed` 只改 pitch `0 -> 30` | 目标位置和 ID 均改变；hash 从 `b2c7...65de` 变为 `e0f6...3d0e9` | `generator.py:20-25` 用 Episode sensor 筛候选 |
| 多机 route/token 提供空 heading tuple | `accepted=true` | `qdr.py:51-59`、`receipts.py:35-43` 仅在 heading 非空时校验 |
| 用另一个 fleet/sensor/communication 内容伪造 PublicContext，只保留正确 public hash | `accepted=true` | `qdr.py:122` 只比较 hash，不比字段 |
| 直接构造不完整、任意 digest/负指标 receipt 并送 evaluator | `accepted=true, is_complete=false, N0=8, N4=8, N5=8` | `receipts.py:66-79` 可直接构造；`funnel.py:59-66` 不验 complete/episode/token |
| 输入 support occupancy `0.0` | 目标输出的最小 occupancy 被改成 `0.08` | `generator.py:127` 使用 `max(0.08, ...)` |
| 非 8 目标或相同 candidate 在不同 context 下更新 | frustum descriptor 固定除以 8；value key 只有 candidate ID | `qdr.py:96,137,168,185-186` |

| ID | 症状 | 已确认根因 | 已排除 | 当前动作 | 关闭条件 |
| --- | --- | --- | --- | --- | --- |
| F-001 | 旧流程 3D 目标过少 | 目标接受依赖被测路线；合法 ViewPose、路线机会、物理视锥和感知被混在一起 | 单纯调大范围/路线宽度 | 用独立 N0-N5 重建 | 独立生成、N1 收敛、N2 校准通过 |
| F-002 | 分布标签名义上变化但几何差异弱 | 半径档、round-robin 高度/区域、预设 occupancy | “已经是真实 dispersed/clustered” | D 中实现点过程和统计辨识 | 分布诊断达到预注册方向和效应 |
| F-003 | 遮挡难度不可解释 | 按索引贴标签，没有 ray/depth 量测 | 用标签本身当真值 | E 中实测并分箱 | ray/depth/人工复核一致 |
| F-004 | N2 可能被误称理想最优 | 当前只是贪心距离 scaffold | 用 N2 数字直接定义难度 | F 中做精确小实例和有界大实例 | 有 optimality gap 或明确改称上界 |
| F-005 | 论文方法无法形成结果 | N3-N5 原生链和双 episode 未实现 | CPU 11 tests、81 sweep 不能替代 | 按 G-H-I 顺序闭环 | 四因子组在 held-out 物理 episode 可区分 |
| F-006 | 错误 scene 内容仍被接受 | generator 只检查 `scene_id`，未核对 layout/overlay hash | “scene 字段进 hash 就已绑定” | ScenarioSpec 逐字段/内容 hash 验证 | wrong-layout/overlay 对抗测试 fail closed |
| F-007 | 单因素实验会换隐藏目标 | task hash 混合 scenario/resource，generator 又用实验 sensor 筛目标 | 仅固定 seed 不能配对 | 拆 ScenarioSpec/EpisodeSpec；固定 generation contract | 改 fleet/sensor/communication 时 N0/ID/hash 稳定 |
| F-008 | 空 heading 与伪造 PublicContext 被接受 | heading 校验是条件式；context 只比 public hash | 常规合法输入测试未覆盖缺字段/错字段 | 强制每机等长 heading；context 从 EpisodeSpec 构造/逐字段验证 | 缺失/错配字段全部被拒绝 |
| F-009 | 伪造 receipt 可得到 `N4=N5=N0=8` | receipt 无完整 lifecycle/数值约束；evaluator 不验 episode/token/complete | `is_complete=false` 没有阻止计分 | receipt 绑定 episode+token，有限值/范围/唯一 lifecycle 校验 | 伪造、负数、跨 episode、错误 digest 均 fail closed |
| F-010 | N3 泄漏隐藏目标 | RouteCandidate/evaluator 从 `target_ids` 直接计机会 | 单路线约束只修了并集，没修信息边界 | 路线只含几何；evaluator 私下做 ViewPose/target 投影 | method 包/API 无 ground-truth ID 字段 |
| F-011 | `local_occupancy=0` 被改写为 `0.08` | generator 使用 `max(0.08, site.occupancy)` 伪造下限 | 预设 occupancy 不能代表实测 | 原生 mesh/voxel 实测，低于阈值就拒绝并记原因 | 输出值可追溯原始测量，无 floor |
| F-012 | QD/RL 指标和 context 不成立 | descriptor 分母硬编码 8；value 只按 candidate ID 存储 | 因子分支分开不等于 contextual learning | 分母来自 spec；value/selector 显式条件化并测 context ablation | 非 8 目标测试与 context 反例通过 |
| F-013 | 方法 arm 改变 `episode_hash` | method treatment 被放进物理 EpisodeSpec | 仅共享 scenario/seed 不等于共享实验单元身份 | 独立 MethodSpec | 四个 arm 同 episode、不同 method hash |
| F-014 | public outcome 泄漏 evaluator target ID | receipt ID 集被直接复制给 method | “已进入视锥”不是公开真值身份 | outcome 只投影 N4/N5 计数 | method API 无 evaluator ID 集 |
| F-015 | 未准入 receipt 可污染学习 | outcome 投影发生在 N3 几何验证之前 | token 绑定不能证明观测几何成立 | 投影强制接收 N3 allowed set | outside-N3 receipt fail closed |
| F-016 | exact context hash 令学习无法复用 | 动态连续值每步变化，archive/value key 几乎永不重复 | “key 含 context”不等于能泛化 | 预注册离散 context cell，防 replay | 邻近 context 共享、显著不同 context 分离 |
| F-017 | scene 标签不绑定真实几何 | layout/overlay 只是自报字符串 | 同名 catalogue 仍可被篡改 | canonical catalogue hash 进入 ScenarioSpec | 内容变化但标签不变也 fail closed |
| F-018 | 同一 method hash 对应不同分箱配置 | `bins` 是未哈希构造参数 | method version 字符串不能自动记录运行配置 | descriptor/context bins 进入 MethodSpec | 改 bins 必须改 method hash |
| F-019 | reward 与动作时限未绑定证据 | caller 可任意传 AUC；receipt 只检查总 episode budget | 合法 token 不等于合法 reward/时长 | reward 由准入确认计数计算；action budget 进入 token | 任意 reward 输入面消失，超时 receipt fail closed |
| F-020 | method 可绕过私有导入检查 | checker 只识别少量 `ImportFrom` 名字 | 黑名单覆盖当前文件不等于边界闭合 | 最小公开 ABI 白名单和导入反例测试 | 直接/相对/包级/常见字面动态私有导入均失败；文档不声称进程隔离 |
| F-021 | N2 错误声明被静默修剪 | evaluator 使用 `reachable_ids & N1` | 集合嵌套结果正确不代表 oracle 证据正确 | 要求 reachable 是 N1 子集；proxy 按 episode witness 计算 | outside-N1 reachability 整份拒绝 |
| F-022 | funnel/CLI 接受局部替换的冻结输入 | evaluator 不重验 manifest；CLI 忽略 envelope hash/未知字段 | 内层对象可重算不等于完整 artifact 未变 | 重生成 manifest 并全量核对 JSON envelope/metadata | 重排 manifest、伪造外层 hash、额外字段均失败 |
| F-023 | 冻结合同可被外部容器突变 | frozen dataclass 原样保存 list/set | 属性不可赋值不等于深层不可变 | tuple/frozenset 防御性复制，数值规范化 | 外部突变不改变内容/hash；bool 整数被拒绝；等价数值同 hash |
| F-024 | 超时 receipt 仍能投影给在线学习 | funnel 拦截了超时，但 `project_outcome` 没拦 | 最终计分拒绝不等于学习链未污染 | outcome 投影也检查 token action budget | 超时 receipt 无法产生 PublicActionOutcome |
| F-025 | exact single 在不可行实例丢失 unresolved IDs | 空路线没有回写剩余目标 | 空结果可能被误读成没有目标 | 返回 manifest 全量差集并回归断言 | 1 J 单机保留全部 unresolved |
| F-026 | exact two 重复 DP 导致诊断卡顿 | 每个 partition 重算相同 solo subset | 运行时间随分区重复指数膨胀 | 每个 agent 只建一次 Pareto subset cache | 8 目标分区在预算内完成 |
| F-027 | exact two 第二架路线错误标为 agent 0 | route evidence 使用固定索引 | 无法证明完整 fleet lineage | 使用真实 agent index 并要求 `range(fleet)` | route indices 恰为 0,1 |
| F-028 | exact two 偷用总能量预算 | 两个 solo solver 共享 episode 总预算 | 多机可达上限被虚增 | 每机使用 `total/fleet` 并联合复核 | 1 J 双机均为空路线 |
| F-029 | solo Pareto 被误称联合多机最优 | 逐机最优不保证联合碰撞/通信最优 | optimality gap 语义错误 | evidence 明确 `formal=false` | 只能作 CPU diagnostic |
| F-030 | 默认 `python` 不是 IsaacLab Python | 系统 PATH 曾指向 Inkscape | native 命令可能假成功或报错 | native 命令记录绝对解释器路径 | `env_isaaclab` 导入通过 |
| F-031 | 文档发布状态落后于真实 remote | 旧 ship-log 保留未推送结论 | 本地/远端状态被误报 | 提交前核对 HEAD、origin/main、branch -a | 两者一致才写已发布 |
| F-041 | N0 被 episode 传感器预筛 | ScenarioSpec 保存 generation camera/range，隐藏目标随观测条件变化 | 固定一套“生成相机”仍会让 N0 定义依赖传感器 | taskgen-4 仅使用冻结结构暴露度；传感器移到 N1 | 同 scenario/seed 跨 range/FOV/pitch 的 manifest hash 与 ID 完全一致 |
| F-042 | 高度标签掩盖实际薄层 | 只数 `altitude_band` 标签，不核对真实 z | “四个标签都有”不证明三维 | 按真实 z 重算 band、跨度和标准差 | 伪造标签的薄层 manifest fail closed |
| F-043 | 小绕行或反向路径绕过平移复制检查 | 低分辨率均值/RMS 可被局部偏移稀释 | 两条 ID 不同的路线不代表分工 | 64 点、正反方向、median/inlier/overlap 联合判定 | 平移、反向平移和小绕行复制均被拒绝 |
| F-044 | 空间相交被误记为通信协作 | 路径不同时间经过同一区域仍形成静态 contact graph | 静态连通图不是 packet delivery | 连续时间接触区间、带宽/延迟和全源时序传播 | 错时接触和短于传输时长的接触 fail closed |
| F-045 | 8 机继承 4 机 incumbent 后 loss set 冲突 | 采用新路线后沿用旧 greedy unresolved 账本 | 对旧集合做局部增删仍可能遗留脏状态 | 从最终 route evidence 重新计算差集 | 1/2/4/8 均满足 resolved 与 unresolved 精确互补且不相交 |
| F-046 | 相同 candidate 名称污染不同路线的 RL value | value key 使用可复用字符串 ID | action ID 唯一不等于候选几何唯一 | versioned route-geometry digest；archive 按表示版本隔离 | 同名异几何分离、异名同几何同一身份、升级表示必须重评估 |
| F-047 | 正式 receipt 可直接注入 target IDs | `ReceiptBuilder.observe()` 默认接受集合 | lifecycle 完整不证明 ID 来自相机 | 默认只接受 `ConfirmationSnapshot`；直接 ID 仅显式 test-only | 未标记直接注入被拒绝，perception snapshot 路径通过 |
| F-048 | CPU exact-single 被误写为正式 N2 | “CPU 模型内精确”与“原生 benchmark formal”混为一谈 | 零 gap 不能跨几何/动力学模型外推 | `formal=false`，精确范围写入 metadata | CLI、funnel 和文档均不再给出 formal N2 |
| F-049 | 候选低报成本却申请整段剩余预算 | proposal 使用 episode remaining budget | runtime 只查 token budget 会掩盖低报 | action budget 固定为被选候选 expected cost，CPU preflight 重算 | 超候选预算执行不能投影成学习 outcome |
| F-050 | 完整执行也会落入不同 QD cell | planned 第三维是通信事件/航点，realised 第三维却是成功/命令通信 | 两者数值都在 `[0,1]` 不代表同一坐标 | realised 改为成功通信事件/实际位姿样本；完整执行做恒等回归 | 计划与完整执行 descriptor 完全一致；原生 receipt 再验证 |
| F-051 | N1 加密混入换格点误差且垂直漏层 | `12/6/4 m` 非嵌套；8.9--15.0 m 用 6 m 步长只有 8.9/14.9/15.0 m | `6 m -> 4 m` 新增目标不能直接解释为收敛 | 水平固定 `16/8/4 m`，垂直独立为 `2/4/8` 个嵌套区间 | 固定 N0 原生 sweep 的 membership 在容差内收敛 |
| F-052 | 明确禁用碰撞的 prim 被当成 collider | 仅检查应用了 `PhysicsCollisionAPI`，忽略 `collisionEnabled=false` | 有 schema 不等于 PhysX 启用 | 显式 false 优先；原生 PhysX 六轴 ray 审计结构域 | 原生 artifact 报告 collision prim 与覆盖率；动态接触仍单列 |
| F-053 | 普通修复漂移内部版本字符串 | 未提交代码曾把 route representation 和 N1 schema 各升一级 | 版本号不能代替落盘时间和内容 hash | 提交前恢复全部既有版本字符串，并加搜索/回归 | `0.1.0`、既有 schema/representation/tool 字符串不变 |
| F-054 | 原生 raycast 全部 miss | IsaacLab `SimulationCfg.enable_scene_query_support` 默认 false，两个工具未显式开启 | `raycast_closest` 的全 miss 会伪造 N1/碰撞稀疏 | 两个原生工具显式启用 scene query，并做源代码回归 | 控制射线和 City-Lite 结构域 raycast 都产生可解释结果 |

新失败必须记录最小复现、受影响 task hash、首次/最近出现时间、出现次数、证据路径和
处置结果。同类失败连续三次后停止扩大实验矩阵，先做根因排查。

### 12.2 2026-07-25 原生资产与环境复核

> 边界更正：本节原先混合了另一个仓库和 `E:\rivermark-runs` 的证据。
> 所有 native PASS、域数量、witness 数和 artifact hash 均已撤销为本项目证据。
> 仅 CPU 测试和由本仓库可重算的合同结果可以继续引用。

| 项目 | 结果 | 证据 |
| --- | --- | --- |
| Isaac Python | `C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe`；`isaaclab`/`isaacsim` 导入通过 | 本轮环境命令输出 |
| CPU pytest | 160 个用例通过 | `env_isaaclab\python.exe -m pytest -q`；包含 project adapter、native evidence、N1 sweep、bounded/exact oracle、动作准入、QD/RL 几何身份与路线协作回归 |
| repository checker | 通过，40 个 Python 文件 | `python tools/check_repository.py` |
| Ruff | 通过 | `python -m ruff check src tests tools` |
| build | wheel/sdist 通过 | `python -m build` |
| editable install | 通过；`build<1.4` 防止覆盖 Isaac 的 `packaging==23.0` | `python -m pip install -e ".[dev]"` |
| bundle admission envelope | 通过；CPU fixture 明确 `not-admitted` 并绑定几何证据来源 | `tests/test_cli.py` |
| City-Lite project adapter | direct asset hash、原生 composition 与 13 域 geometry scan 通过；完整 layer closure 未准入 | [原生资产审计](NATIVE_CITYLITE_ASSET_AUDIT_2026-07-25.md) |
| native target-free smoke | NOT PASSED；旧外部 smoke 已退休 | [retired external smoke](NATIVE_TARGET_FREE_SMOKE_2026-07-25.md) |
| native N1 diagnostic | 已生成 non-admitted artifact；fine 仍有 2,105 个 unchecked candidates，formal N1 NOT PASSED | `debug/native_runs/n1/n1_8targets_steps8_4_2.json`；仍需完整预算、yaw/pitch 与遮挡统计 |
| native runtime/N1-N5 | NOT PASSED | N0-N5 无项目自有 native 闭环 |

旧外部 checkout 的 preflight 和 smoke 不再计入本项目状态。它们只说明历史上应检查
disk、GPU、runtime lock、CF2X 和资源上限，不能说明当前 adapter 可以加载或执行。

本轮没有生成 formal task 或可公开的 private manifest。项目 adapter 已生成新的
`formal=false` geometry scan，并在同一 frozen scan 上完成一组 non-admitted N1
诊断；旧外部 scan、AABB、mesh occupancy 和 raycast/depth witness 仍不能进入新
证据链。当前 scan 只有 facade/rubble 两类结构，且 CityTaskObstacles 的材质绑定
出现 reference scope 警告，故 B/D overlay 与完整间接 layer closure 仍未通过。
N1 fine resolution 还有 2,105 个未渲染候选，不能用 8/8 target membership 暂代收敛。

本轮提交（`d6e1a7b`）前检查发现并修复了三个可复现问题：目标 ID 未绑定 generation seed、
N1 未强制 coarse/medium/fine 及逐目标唯一行、校验 CLI 直接信任可篡改 manifest。
修复后 manifest 必须从 scan、scenario hash、seed 和参数完整重生成，N1 未收敛会
fail closed；raycast 只作为候选筛选，rendered depth/semantic 才是接受证据。
随后 v1/v2 原生诊断补齐了 bounded raycast/depth
证据，并发现目标感知 look-at 与渲染预算两个独立偏差，但仍不等于正式 N1。该提交已推送到 `origin/main`；远端分支核对仍只有
`main`。

### 12.3 2026-07-25 原生几何扫描竖切

> 历史外部诊断，当前状态为 `retired`。下列旧计数只保留为失败复盘，不能作为
> 本项目 City-Lite、N0 容量或 Gate B/E 的 PASS。

| 项目 | 结果 | 证据 |
| --- | --- | --- |
| Isaac stage composition | PASS，City-Lite selective composition 成功，13 个结构域 | scanner stdout：`city-composed`、`domains=13` |
| 原生 USD 几何读取 | PASS，4 个 task obstacle Cube 和 9 个结构 Mesh 被读取 | artifact `domains[*].mesh_prim_paths` |
| 有界 voxel occupancy | PASS，13 个域均有正 occupancy；低于 0.08 的域仍保留在 scan，但默认 target adapter 不选它们 | artifact `occupancy_fraction` |
| scan 内容校验 | PASS，`NativeGeometryScan.from_payload()` 与 `scan_sha256` 一致；类型为 `native-mesh-voxel-v1` | `geometry_scan_final_clean.json` |
| N0 target smoke | PASS，8/16/24/32/48/64 均能生成指定数量 | Isaac Python 调用 `generate_native_targets` |
| N1/N2/N3-N5 | NOT STARTED；无 raycast/rendered-depth、理想多机路线或物理 receipt | 不能据此训练、排名或正式 admission |

新增失败记录：同一 native scanner 进程曾连续复现三类退出，均已定位并修复：
`GetDescendants`、`BBoxCache.GetLocalToWorldTransform` 和 `trimesh.fill`；另修复
`CityLiteAuthority.scene_id` 不存在的普通 Python 异常。保留的扫描器现在使用 stage
遍历、`XformCache` 和原生三角面采样，并有 2,000,000 voxel grid 上限。最小回归测试
覆盖确定性、非三角面拒绝和超大网格 fail-closed。

### 12.4 2026-07-25 N1 scene-query 接口探测

> API 可用性是本机环境事实；当时未通过项目 adapter 发射射线，不是本项目 N1 证据。

使用项目实际的 `env_isaaclab` Python 启动 headless Isaac Sim 5.1，探测
`omni.physx.get_physx_scene_query_interface()`。结果为
`omni.physx.bindings._physx.PhysXSceneQuery`，并确认存在
`raycast_closest`、`raycast_all`、`raycast_any` 以及 sphere/box sweep 接口。
这只证明原生 collider raycast 的 API 可用；本次没有在 composed City-Lite
场景上发射射线，没有生成 raycast 命中记录，也没有生成 N1 receipt，因此
不能关闭 Gate E 或把接口探测写成 N1 完成。下一步最小实验是固定同一份
native N0，在两类结构上执行一个目标、三档 ViewPose 分辨率的 raycast 与
rendered-depth 对照，并把候选 ViewPose 采样范围和相机标定写入 artifact。

## 13. 下一段可执行工作

1. A/C 的 CPU 合同已通过 F-006 至 F-024 回归；原生进程隔离仍在 G/H 验证，不再重复扩写合同脚手架。
2. 用项目 adapter 重新生成 native geometry scan 并接入 B/D 的结构支撑域导出；先对低 occupancy 域、
   目标 clearance 和真实结构 provenance 做容量审计，不把“能生成 64 个坐标”写成
   “64 个目标可见或可达”。
3. 完成 D/E 的最小竖切：只选两类结构和 8/16 目标，跑真实点过程、raycast/depth 和
   ViewPose 收敛，先证明指标链正确。
4. 在小规模 1/2 机任务实现精确 N2，再扩展到 4/8 机有界 oracle。
5. N0-N2 Gate 通过前不启动正式训练；可以写接口和单元测试，但不得产出方法排名。

## 14. 项目完成定义

项目不是在“代码能跑”时完成，而是同时满足：

- A-J 的 Gate 全部通过且没有未处置的高严重度失败；
- 至少一套独立、冻结、可复现的 City-Lite SAR benchmark 被正式 admit；
- 1/2/4/8 机与可行/平衡/过载任务有完整 N0-N5、资源、安全和失败报告；
- Q1R1/Q1R0/Q0R1/Q0R0 在相同任务上完成配对实验和功效充分的统计分析；
- train/validation/test 隔离，盲测只执行一次；
- 代码、配置、数据、模型、receipt、图表和论文表格均可由 hash 追溯；
- 文献结论、GitHub commit 和论文 claim boundary 经过最终增量复核。

## 12.5 2026-07-25 Native N1 diagnostic sweep

> `retired external diagnostic`：本节 v1-v14 均来自另一仓库/数据集的运行链。
> 只保留其中暴露的 target-directed look-at、render budget、FOV 和三维格点故障，
> 所有目标数、witness 数、路径和 hash 不再是本项目实验结果。

Update / commit: 2026-07-25 / local work after `c2f77f8` (to be published with this update).

The first native sweep failed before producing a witness because it compared a
directly USD-authored camera pose with IsaacLab's stale Fabric pose cache. The
failure artifact was retained outside the repository at
`E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep.json` and
reported `camera pose closure failed: 49.477268 m`.

The sweep now closes the render-facing USD transform and optical axis, records
Fabric error separately, and requires semantic IDs whose metadata says
`class=search_target`; nonzero structure/background IDs are rejected. The
bounded v7 diagnostic completed coarse/medium/fine resolution passes with
artifact SHA-256
`D6E4953B63ED49A5F0974658A548627233F89DA816D0FBC09CA6773D73C34F3B`.
Per-witness USD closure was `0.0 m` with forward cosine `1.0`; raycast
candidate totals were 8/18/171 (coarse/medium/fine), with 19 render checks and
14 depth/semantic-positive witnesses. The artifact remains `formal=false`,
uses a sparse public lattice and one render check per target, and therefore
does not close Gate E or admit N1.

The native process also exposed a reproducible shutdown issue: IsaacSim's
default `app.close()` waits for Replicator completion and can hang after a
bounded diagnostic render. Cleanup now clears the simulation context and calls
`app.close(wait_for_replicator=False)`; v7 exited without a residual Python
process.

Gate status: B/native geometry scan PASS; E diagnostic evidence PASS; E formal
convergence NOT PASSED; F through J NOT STARTED. CPU tests now cover semantic
target-ID extraction, 3-D lattice sampling, and pitch-band rejection. The
larger-budget follow-up below is the current falsifiable evidence for render
coverage sensitivity.

The budget-4 follow-up used exactly the same geometry scan, scenario hash,
target seed, camera and scene contract. Its artifact is outside the repository:
`E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_v8_budget4.json`,
SHA-256
`D603D6B8E1D1327F7ADA73125A361CD9ADB627F0D9850B4F0418D5799B54B149`.
Raycast candidates stayed fixed at `8/18/171`, while render checks increased
to `8/18/32` and depth/semantic-positive witnesses were `5/12/22` for
coarse/medium/fine. The budget-1 positive set (14 witnesses) was a strict
subset of the budget-4 set (39 witnesses), with 25 newly retained witnesses.
This falsifies the assumption that one rendered candidate per target is a
stable N1 approximation. Rows now explicitly record `render_complete`,
`render_unchecked_witness_ids`, and `render_rejected_witness_ids`; unrendered
candidates are not treated as invisible. The next minimal falsifiable
experiment is now complete: all fine candidates were rendered in v9 and
compared against v8. The full-candidate artifact is outside the repository:
`E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_v9_fullcandidate.json`,
SHA-256
`50C5017E17CBE38A93F242496C13BBABBA887F689CD334D2BC31CFD7C023FE87`.
All coarse/medium/fine raycast candidates were rendered (`8/18/171` checks);
depth/semantic-positive witnesses were `5/12/104`, with 3/6/67 rendered
candidates rejected. The v8 budget-4 positive set (39 witnesses) was fully
retained, but v9 added 82 witnesses. This closes the specific diagnostic that
render budget was suppressing the observed count, but it does not close formal
N1: the lattice still has no yaw/pitch resolution convergence, no rendered
target surface-area/occlusion statistics, and no independent public ViewPose
universe proof. The next falsifiable experiment is a pose-resolution sweep
with the full candidate render budget, starting from the same frozen N0.

### v2 target-independent orientation diagnostic

The v1 sweep used a target-directed `look_at` for every candidate, which is not
a valid public ViewPose orientation universe. The tool is now schema
`md-qd-swarm.native-n1-diagnostic-sweep.v2`: it samples yaw independently of
target coordinates (default 45 degree spacing), admits targets through fixed
horizontal/vertical FOV checks, and renders using the sampled camera forward
vector. Existing v1 artifacts remain historical and are not silently relabeled.

The v2 budget-1 smoke artifact is outside the repository:
`E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_v10_yaw45_budget1.json`,
SHA-256
`090A03FCA9FB10591D7C1A696CED7541B32B40A94215393F5ABDD15874D206A9`.
It used the same frozen N0 and produced raycast candidate totals `19/42/383`
with USD pose error `0.0 m` and forward cosine `>=0.9999999999999999` for all
19 rendered witnesses. The full-candidate v2 artifact is
`E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_v11_yaw45_fullcandidate.json`,
SHA-256
`DF5291D8B40A872385FA32B43BE39787F600038DA31389DB825911C4255C95AC`.
It rendered all `19/42/383` candidates and retained `3/7/65` depth/semantic
witnesses. Both artifacts remain `formal=false`: position spacing is still
coarse/medium/fine only, yaw has not been resolution-swept, pitch remains a
single sensor setting, and N2-N5 are not implemented.

### FOV aspect calibration guard and compatible smoke

The v12 run failed closed because the requested `104 x 74` degree pair
disagreed with the `96 x 72` pinhole render aspect. Isaac measured
`104.000 x 87.659` degrees. The failed artifact hash is
`8C950BDCCE97B111D318541E472B59514D773EC95A0B6F9742583476371833E1`.

The native CLI now derives vertical FOV from image aspect when the option is
omitted and rejects an explicit mismatch (tolerance `0.5` degree) before Kit
allocation. The compatible v13 budget-1 smoke was written outside the
repository to
`E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_v13_yaw45_aspect_budget1.json`
with SHA-256
`6EC4DE542D7E755701B33D61C6CDCA69E1B63FA78422F01A422E383A7CA470FE`.
It measured `104.0000016 x 87.6591124` degrees for the requested/resolved
`104.0 x 87.6591108` pair. Candidate totals were `21/44/405` at
coarse/medium/fine; budget-1 rendered `6/6/8` candidates and retained
`2/5/4` depth/semantic witnesses. The artifact remains `formal=false` and is
only a calibration/runtime diagnostic; position/yaw/pitch convergence and
N2-N5 remain open.

The explicit-mismatch preflight was retained at
`E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_fov_preflight_reject.json`
with SHA-256
`20777DBC691A2912210F01D3DB023623B9E11CDDB2C7016D14E013B03EE1B5B0`; it
returned exit code `1` without allocating Isaac Kit.

The calibrated full-candidate rerun is
`E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_v14_yaw45_aspect_fullcandidate.json`
with SHA-256
`AB9BA2CFE88646286E04201275194D274ADCE03B55AFF64A1C9EEB8617AB4D49`.
Every candidate was rendered (`21/44/405` coarse/medium/fine), with
`6/24/203` depth/semantic-positive witnesses. Measured FOV was
`104.0000016 x 87.6591124` degrees. This replaces v11 only as a calibrated
diagnostic comparison; it remains `formal=false` because ViewPose convergence,
surface/occlusion statistics, and N2-N5 are still open.

## 12.3 2026-07-25 bounded N2 oracle implementation

- Implementation commit: `6a12f69` (`Add auditable bounded N2 oracle`).
- Work package: F moved from `not-started` to `active` at the CPU-contract
  level only. `EpisodeSpec` now freezes `energy_budget_j` into both private and
  public episode identities, with a deterministic default of fleet size times
  time budget times 25 W and an explicit CLI override.
- New implementation: `compute_bounded_oracle` emits
  `bounded-oracle-v1`. It constructs one coherent route per agent using public
  ViewPose geometry and private target witnesses, finite speed/yaw/dwell costs,
  static segment clearance, return-to-base, per-agent energy, sampled
  collision clearance, communication connectivity, bandwidth, latency, and
  expected packet retries. It reports per-agent pose/target/arrival chains,
  makespan, an optimistic lower bound, the realized executable upper bound,
  relative gap, communication totals, minimum clearance, and unresolved IDs.
- Admission boundary: this is a bounded diagnostic, not an optimum and not a
  native N2 certificate. `formal=false`; the old `capacity-proxy-v1` remains
  unchanged. The funnel now rejects bounded artifacts whose route evidence does
  not match reachable IDs or whose joint route is not executable.
- Reproducible command: `rivermark-task bounded-oracle --bundle <frozen-bundle>
  --output <private-evidence.json>`.
- Tests added: explicit energy-hash regression, bounded-route/bound checks,
  energy-constrained unresolved-target check, invalid bounded-evidence
  rejection, CLI evidence generation, and exact single-agent cross-checks.
- Added `compute_exact_single_agent_oracle` and CLI selector
  `--solver exact-single`. It exhaustively maintains a time/energy Pareto
  frontier over target subsets and legal witness ViewPoses for one agent, up to
  12 targets. Its `formal=true` and zero gap are scoped strictly to this CPU
  model; it is not multi-agent or native Isaac evidence. A fixed state budget
  fails closed if the Pareto frontier would exceed the exact search scope.
- Current local pilot on the default CPU fixture: 2 agents / 8 targets / full
  communication retained 8 targets, makespan about 26.17 s, lower bound about
  13.14 s, relative gap about 0.99; delayed communication retained 8 with a
  larger makespan; limited communication retained none because the sampled
  joint route could not maintain the declared 20 m topology. These are
  diagnostic values only and are not native benchmark results.
- External CPU artifact (local-only; not committed), private bounded evidence
  SHA-256 `ED96DA1A77A205387B8296DDD9BFAA13CDD32F4B5CC2493E6C1008BE9FB7E6ED`.
  It retained 8/8 targets with makespan 18.901645 s and lower bound 11.807856 s;
  `formal=false`.
- CPU cross-check on the frozen 8-target fixture retained all 8 with the exact
  single-agent solver in about 27.03 s versus about 38.06 s for the greedy
  bounded planner. This confirms feasibility and non-optimality of the bounded
  route, not native N2.
- Failed or unresolved: formal N1 convergence, native City-Lite target
  support-domain admission, exact 2-agent solver, native N3-to-N4 execution,
  N5 semantic/depth receipts, and QD/RL paired episodes.
- Reflection: the previous `not-started` label hid a usable but non-formal
  CPU construction path. The correct update is `active` with an explicit
  bounded claim boundary, not renaming a greedy route as an ideal optimum.
- Next falsifiable experiment: extend exact checking to a bounded 2-agent
  partition on the same frozen manifest, then report target-set agreement and
  lower/upper-bound coverage before expanding to 4/8 agents.
- Historical publication note (superseded): the earlier bounded-oracle update
  recorded local commits `6a12f69`/`4824b18` while the remote was temporarily
  unreachable. The current remote state is always determined by the latest
  `git rev-parse HEAD`, `git rev-parse origin/main`, and `git branch -a` check,
  not by this historical paragraph.

## 15. 每次更新模板

```text
更新时间 / commit：
工作包与状态变化：
新证据或反证：
运行的 task hash / seed / artifact hash：
通过或失败的 Gate：
新增失败及出现次数：
这次反思改变了什么：
下一步最小可证伪实验：
```

## 16. 2026-07-25 exact-two 与历史失败复核

更新时间 / commit：2026-07-25 / 本轮工作树（待提交）。

本轮在 `src/md_qd_swarm/oracle/contracts.py` 增加
`exact-two-agent-partition-v1`：对两个 agent 的不相交目标分区复用每机 Pareto
子集缓存，再对联合路线执行时间、每机能量、碰撞、返航和通信连通性检查。它的
`formal=false` 是有意的：逐机 Pareto 最优不能证明联合多机最优，CPU 直线模型也
不能替代原生 Isaac 动力学。CLI 入口为：

```powershell
rivermark-task bounded-oracle --solver exact-two-partition `
  --bundle <frozen-two-agent-bundle> --output <private-evidence.json>
```

旧外部目录中的 bounded/exact-two 数值现已撤销为本项目证据。求解器实现及其
CPU 单元反例继续有效，但 makespan、8/8 结果和 artifact hash 必须在本仓库冻结的
bundle 上重算后才能进入项目结果；即使重算仍为 `formal=false`，不是 native N2。

历史复核新增 F-025--F-031，并建立 100 项清单
[HISTORICAL_FAILURE_REVIEW_2026-07-25.md](HISTORICAL_FAILURE_REVIEW_2026-07-25.md)。
清单将 127 个历史提交中的已确认根因、当前 validator 防护和仍开放风险分开，
不把“有测试”写成“有科学结论”。

该历史提交当时的最小回归命令与结果：`env_isaaclab\python.exe -m pytest -q` 通过 116 个用例；
exact single/双机低能量反例均保留完整 `unresolved_ids`；repository checker、
Ruff、build、editable install 和 `git diff --check` 仍需在提交前重新执行。

当前阻塞不变：native N1 位置/yaw/pitch 收敛、native joint N2、N3→N4→N5 receipt、
双 episode online QD+RL 和正式统计尚未完成。下一步最小实验仍是固定公开姿态网格、
只增加位置分辨率，比较 raycast/depth witness 的收敛并保持 `formal=false`。

## 17. 2026-07-25 N1 contract correction

Implementation commit: `42b0658` (`Fix native N1 diagnostic evidence contract`).

Work package: E remains active at the diagnostic level and is not formally
admitted. This update retires the old native-viewpose-sweep.v1 assumption that
raycast and rendered-depth witness IDs must be equal.

The v2 native sweep has two evidence stages. PhysX raycast produces candidates;
rendered depth plus semantic `search_target` pixels accept or reject checked
candidates. The normalizer now verifies the complete partition and preserves
both loss types:

```text
raycast candidates = rendered checks + unchecked candidates
rendered checks = positive depth/semantic witnesses + rejected checks
```

The diagnostic evaluator reports target IDs at every resolution, raycast-only
targets, rejected and unchecked witness counts, and medium-to-fine target-level
membership convergence. It never returns a formal N1 admission. The strict
receipt path rejects the v2 diagnostic until all public ViewPose axes (position,
yaw, pitch), full coverage, rendered surface/occlusion statistics, and the
declared convergence tolerance are independently satisfied.

The retired external v14 artifact was once re-analysed without copying its
private manifest into the repository. Its historical result was `7/8` rendered targets at
fine resolution, with one target changing between medium and fine (`0.125` of
N0 versus the `0.02` tolerance). Raycast/rendered witness totals are
`21/6`, `44/24`, and `405/203` for coarse/medium/fine; all candidates were
rendered, and the remainder are explicit rejections. Formal blockers remain
position membership non-convergence, no yaw/pitch sweep, no proof of the full
public ViewPose universe, and absent surface/occlusion statistics. After the
authority correction, these counts are failure-history context only and no
longer form any project evidence.

Verification:

- `C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe -m pytest tests/test_native_evidence.py tests/test_native_n1_sweep.py -q`: passed.
- The same interpreter's Ruff check over the changed native adapter, CLI, and
  tests: passed.
- The v14 re-analysis used the artifact SHA-256
  `AB9BA2CFE88646286E04201275194D274ADCE03B55AFF64A1C9EEB8617AB4D49`.

Reflection: the earlier validator was stricter in the wrong dimension and
could not represent a legitimate raycast false positive. It is now strict on
evidence completeness and explicit about why a diagnostic cannot be formal.
The next falsifiable experiment remains a fixed-scenario position-resolution
sweep with complete renders, followed separately by yaw and pitch sweeps.

## 18. 2026-07-25 multi-agent route cooperation guard

User requirement: fleet routes must not be translated copies and a result may
not call independent duplicated flying "cooperation".

The current CPU/public-geometry guard resamples each path from its frozen agent
start, checks both traversal directions under translation-only alignment, and
records RMS/max/median residuals, inlier fraction and symmetric path overlap. A
multi-agent route fails N3 geometry preflight when any pair is a translated copy,
including a copied sweep hidden behind a small local detour. It also fails when
an agent has less than the versioned fraction of spatially exclusive commanded
work, even if duplicate positions use different IDs. Potential static contacts
are retained only as diagnostics. A separate continuous-time action preflight
checks that a fixed packet can traverse time-ordered contact intervals from every
source agent to every peer. Neither check reads target IDs, manifest, N2 witness
assignment, or discovery outcome.

This guard is necessary but not sufficient evidence of cooperation. Geometric
contact is not synchronized communication, and different routes do not prove
online task allocation. Gate G/H must additionally retain time-aligned applied
trajectories, packet traces, connectivity, relay/rendezvous events, duplicate
coverage, retask decisions, and the causal action change following shared
observations. Until those native receipts exist, the project may say only
"geometry and timed-contact preflight admitted", not "planned cooperation" or
"the agents learned to cooperate".

New regressions cover exact/reversed translated paths, small-detour evasion,
duplicate commanded work, time-misaligned contacts, insufficient contact
duration, and zero-energy idle fleets. The thresholds
are ABI constants and must undergo a preregistered sensitivity sweep before
formal experiments; they cannot be tuned on method test performance.

Boundary correction: the oracle records the same audit but it does not remove
targets from N2 or change physical `executable`. N2 remains a method-independent
physical reachability bound. The cooperation requirement becomes fail-closed at
N3, where the evaluated method selects its route. Otherwise a preferred route
style would contaminate the N2 denominator and recreate a benchmark/method
dependency.

Method-independence correction: `MethodSpec.cooperation_requirement` is part of
the method hash. The contextual QD/RL treatment defaults to `required` and fails
N3 admission on a bad audit. A classical independent-coverage baseline may be
registered as `diagnostic-only`; its N3-N5 remains measurable, while the report
retains `formal_cooperation_evidence=false`. This avoids erasing comparison
baselines while preventing them from being presented as cooperative methods.

## 19. 2026-07-25 N1 3-D lattice root-cause correction

Incremental audit found that the native v2 position lattice did not cover both
ends of an axis. It generated `floor(extent / spacing) + 1` values from the
minimum and therefore omitted the maximum whenever the extent was not an exact
multiple of the step. The frozen City-Lite flight volume has
`z=8.9..15.0 m`, an extent of only `6.1 m`; its old 12 m and 8 m resolutions
each sampled only `z=8.9 m`. Consequently, v14's coarse/medium/fine labels did
not constitute a valid three-dimensional position-convergence experiment.
This is a confirmed implementation cause of under-sampling, not evidence that
all historical low recall came from this one bug.

The v3 diagnostic contract now:

- includes both lower and upper bounds on x/y/z;
- accepts explicit `--position-steps-m COARSE MEDIUM FINE` values and rejects
  non-positive or non-decreasing schedules before Isaac starts;
- freezes and hashes every target-independent position/yaw ViewPose universe;
- uses public ViewPose witness IDs without target IDs or target indices;
- records position/ViewPose counts per resolution;
- fails native collection on an uncommitted or dirty tree and records source
  revision plus tool hash;
- continues to read historical v2 evidence without relabeling it as v3.

The next minimal falsifiable experiment starts from a new geometry scan made by
the committed project adapter, freezes a new scenario hash and 8-target N0,
then holds seed, range, FOV, pitch and yaw spacing fixed while comparing the
position schedule `8/4/2 m`. It must render every raycast candidate. Its result
may either converge or falsify the proposed schedule; no tolerance will be
changed after seeing it. Yaw resolution is a separate later sweep. Camera
pitch is a fixed Episode sensor configuration, so position/yaw convergence
must be repeated for the allowed `0/15/30` degree mount settings rather than
pretending pitch is a freely controllable ViewPose action.

Gate boundary remains unchanged: v3 sampling correctness alone does not close
Gate E. Formal N1 still requires the native artifact, target membership and
witness-distribution convergence, rendered visible-area/occlusion statistics,
yaw refinement, and fixed-pitch configuration coverage. N2-N5 and method
training remain blocked.

## 20. 2026-07-25 项目自有 City-Lite 换根

边界错误：`native_geometry_scan.py` 和 `native_n1_sweep.py` 曾在运行时导入另一
仓库的 scene resolver/capture helper，并把 `E:\rivermark-runs` 中另一数据集的
产物写成当前证据。这会把两个项目的场景 identity、代码版本和 artifact authority
混在一起，因此 v15 已终止且没有生成可准入结果。

本轮修复：

- 新增 `md_qd_swarm.citylite_adapter` 和小型 adapter JSON，只绑定项目内 v3.3
  静态 City-Lite 三件套、选择性静态 prim、飞行域和 provisional SAR overlay；
- native 工具不再导入 `rivermark_benchmark`，repository checker 增加禁止回归；
- native artifact 只能写入本项目 ignored `debug/native_runs`；
- geometry scan 与 N1 运行时必须核对同一 `scene_id` 和 `scene_content_sha256`；
- 修复 N1 生成目标球时漏传 `target_id` 的错误，确保 semantic authoring 与私有
  manifest 身份一致；
- 保留三维端点格点、ViewPose hash、raycast/render partition 和路线协作 Gate。

当前 Gate：A 的仓库依赖边界增加保护；B 仍为 `active`；E 仍为 `not passed`；
F-J 无变化。direct asset hash 通过不等于完整 resolved-layer closure，更不等于
native composition 或 benchmark admission。

新增失败 F-032：跨项目 scene/capture runtime 耦合；出现 1 次，已由禁止 import
和项目 adapter 守护。F-033：N1 native target manifest 丢失 `target_id`；静态排查
确认，已由 manifest 单测守护。下一步最小可证伪实验不是训练，而是在干净提交后
只运行项目 adapter 的 native geometry scan，核对 composed prim、结构域容量、
间接 layer closure 和 artifact hash；失败则回到 B，不启动 N1 sweep。

## 21. 2026-07-25 项目自有 geometry scan 首次实跑

运行命令（提交 `5e8895d`，项目实际 Isaac Python）：

```powershell
& 'C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe' tools/native_geometry_scan.py `
  --scene-contract examples\citylite_native_adapter_v1.json `
  --output debug\native_runs\geometry\geometry_scan.json `
  --voxel-resolution-m 0.75 --headless
```

原生 stage 成功组合了项目 adapter 选定的 City-Lite 内容，但结构域导出得到
22 个候选后在第 3 个候选停止：`.../rivermark_plaza_building_b/Cube` 的
`RectLight` 同时带有 building 路径，旧筛选将它误当成 facade；scanner 只支持
Mesh/Cube，因此报 `support domain has no triangle mesh`。未生成可用 scan，未启动
N1。另一个可复现问题是 Isaac Kit 的 `app.close()` 在异常路径中提前结束进程，命令
返回 0 且原外层没有写 failure artifact，属于失败被吞掉而非成功。

新增 F-034：结构域类型过滤过宽；出现 1 次。处置是 adapter 只把 scanner 支持的
Mesh/Cube 作为结构域，RectLight 等 Boundable 但无三角面的 prim fail closed 且不进入
容量。新增 F-035：Kit 关闭掩盖异常；出现 1 次。处置是 scan 在关闭 Kit 前写 failure
artifact，并由 Isaac-free 父进程同时检查子进程返回码和 artifact schema/status；任何
缺失、失败或不完整 artifact 都返回非零。下一步仍是提交修复后重跑同一 geometry scan，
然后审计域数量、mesh/voxel hash 和完整间接 layer closure；无 scan 通过前不启动 N1。

## 22. 2026-07-25 项目自有 geometry scan 与 N1 诊断结果

geometry scan 修复后在提交 `d14b582` 的 clean tree 上成功运行：

- `scene_id=RIVERMARK_CITY_LITE_MDQD_v1`；`scene_content_sha256=71b6bea4...89f1a`；
  `scan_sha256=f6435275...f02e`；`formal=false`；
- 13 个 Mesh/Cube support domains，结构类型为 `facade=9`、`rubble_edge=4`；
  occupancy 范围 `0.02..0.5833`；native collision prim 数为 4,811；
- 8/16/24/32/48/64 的 CPU candidate-capacity smoke 均能生成，但 64 个候选中
  53 个来自 rubble domains，不能作为 64 个自然 SAR 目标的容量证明；
- 同一 scan 上的 8 目标、seed `20260725`、`8/4/2 m` position lattice、45 度
  yaw、15 度 pitch、10 m range 诊断已生成；coarse/medium 候选 100/627 全部
  render，fine 候选 4,153 中 2,048 render、2,105 unchecked；fine 暂时 8/8
  target IDs，但因为完整分区未覆盖，位置收敛仍不能宣称；
- 相机实际 FOV 与声明误差小于 `2e-6` 度，target-independent ViewPose hash、
  raycast→render partition 和 public orientation contract 通过 CPU/native parser；
- Isaac 记录了 CityTaskObstacles material binding 指向 selective reference scope
  外部路径的警告。这不改变本次 non-admitted artifact，但阻止完整间接 layer closure。

新增 F-036：结构域类别/容量不代表 SAR overlay；出现 1 次。当前仅有 facade 与
rubble_edge，64 候选严重由四个 rubble domain 提供，roof/entrance/alley 等结构
必须在 B/D 增加并重新测量。新增 F-037：N1 fine render budget 不完整；出现 1 次。
2,105 个 raycast candidates 未进入相机检查，8/8 target membership 只能作诊断观察，
不能作为 N1 收敛。新增 F-038：selective reference 的材质关系越 scope；出现 1 次。
必须冻结完整间接 layer closure 或调整 adapter composition 并重新 hash，不能用
`formal_admission=false` 掩盖它。

下一步最小可证伪实验：先在不改变场景 identity 的前提下完成 public SAR overlay
结构域清单和间接 layer inventory；然后固定同一 8-target manifest，按可复现分块或
提高 render budget 覆盖 fine 全部 4,153 candidates，保留各 target 的 visible-area、
occlusion、raycast-only 和 rendered loss sets。任何一项失败都停在 B/E，不启动 N2
或 QD/RL 训练。

## 23. 2026-07-25 F-038 最小修复与待证伪原生复核

静态文本审计确认 `/World/CityTaskObstacles` 只含四个碰撞障碍物（south collapsed
facade、midblock service wall、west tower rubble screen、north skybridge debris）和
四个 warning lights；旧 SearchRegion、StartPads、RouteTubes、Targets 等 Mission
对象不在被选择根中，且禁止整棵 `/World` reference。问题仅在这八个静态 Gprim 使用
绝对 `/World/Materials/...` 关系，而选择性 composition 没有该材质作用域。

提交 `2216ac1` 的首次原生复核按设计失败，并发现原假设不完整：城市建筑的选择性
reference 也会丢失一部分位于已批准静态树内的局部 `Looks` target。首个反例位于
`rivermark_plaza_building_b/.../Cube_01`，其 target 仍在
`/World/StaticScene/City/Rivermark/.../Looks/...` 内，并不是 Mission 或外部数据。
新增 F-039：选择性 reference 的静态局部 Looks 丢失；出现 1 次。失败 artifact 保存在
ignored 的 `debug/native_runs/geometry/geometry_scan_material_v2.json`，不得提交或当作 scan。

adapter v3 的最小边界修复为：只在 stage 的 strongest project layer 覆盖两类不存在的
direct material binding，即排除的 `/World/Materials/...` 和已批准静态根内部的局部
`Looks`；两者均绑定到 `/World/MDQDStaticMaterials/NeutralStructural`。其他缺失 target
仍立即失败，有效源材质不改动。scan artifact 现保存缺失 Gprim、两类 target、未知
target、替换 Gprim 和残留未解析 target 的可审计计数，包括：
`static_gprim_missing_material_binding_count`、
`excluded_world_material_target_count`、
`approved_static_local_look_target_count`、
`unexpected_missing_material_target_count`、
`static_gprim_rebound_to_project_material_count`、
`static_gprim_unresolved_material_binding_count`。

该代码在提交前完成 145 项 CPU pytest、38 文件 repository checker、Ruff、wheel/sdist
build、editable install 和 `git diff --check`。它不关闭 F-038；下一步最小可证伪实验是
在 adapter v3 clean commit 用同一 `0.75 m` geometry scan 命令重跑，要求未知/残留
绑定为零、无
materials scope 警告、无 Mission/route/target prim，且仅把新 scene-content hash 的 scan
作为后续 N1 诊断输入。失败则保留 F-038 并停止 N1/N2/QD/RL。

## 24. 2026-07-25 F-040：USD 丢弃 target 后的零计数假象

提交 `14b7617` 的 adapter v3 原生 scan 生成了 non-formal artifact，但没有通过本轮
验收。artifact 报告 2 个 approved static-local Looks、0 个 unknown target 和 0 个
最终残留；与此同时 Isaac stdout 明确打印 8 个 CityTask material relationship 越
reference scope 警告。原因是 USD 在 `GetTargets()` 返回前已经丢弃这些 source target，
所以“枚举到 0 个”不等于“源 binding 不存在”。该 artifact 的 internal scan hash 是
`725c3bde...eb6d`，file SHA-256 是 `0217baf4...995e`，只作为失败诊断，不得进入 N1。

新增 F-040：被 USD 丢弃的关系造成零计数假象；出现 1 次。adapter v4 把
`neutral_material_roots` 写入项目合同和 scene-content hash，目前只允许
`/World/StaticScene/CityTaskObstacles`。composition 在读取任何源 binding 前先对该根
下 Gprim author 项目中性材质；配置逃出 support roots 或重复根均拒绝。scan 另记录
`neutral_material_policy_gprim_count`。下一步仍是 adapter v4 clean commit 上重跑同一
scan；必须同时满足 policy count 与实际静态 Gprim 一致、unknown/residual 为 0、stdout
无 material scope warning。只满足 artifact 数值而日志仍警告，继续判失败。v4 提交前
146 项 CPU pytest、repository checker、Ruff、build、editable install 和 diff check 通过。

随后复核发现 material 计数虽已写入 scanner，但项目 binding validator 尚未强制读取；
这会允许同 scene hash 的缺字段 artifact 绕过这一子门。`project-native-geometry-scan-v3`
现强制保存 composition diagnostics 及全部 material 计数；validator 要求中性策略计数
为正、missing Gprim 与 rebound Gprim 相等、unknown/residual 均为 0，缺字段或布尔值
冒充整数也拒绝。新增对抗测试将 residual 从 0 改为 1，必须失败。当前 147 项 CPU
pytest 通过；需要在新的 clean commit 重新生成 artifact，旧 v4 文件不能补字段沿用。

## 25. 2026-07-25 adapter v4 material subclosure 原生通过

在 clean source `1805e3461cac9ac0b32d062478cbf07a643fdbba` 上运行
`project-native-geometry-scan-v3`，命令退出 0，并同时保存 JSON 和完整 log：

- scene content SHA-256：`639a2ac61eb867b83e016a82d91666ed60d59dcf81b25e6ccee969b1e4309243`；
- internal scan SHA-256：`5803ea9251e44f8ab1f168074f32c01ea8b68acf1a5e64756d928b2775503c05`；
- artifact file SHA-256：`cce2d07a918975d9be1cae6de6cf591547df5d16abe0f73bce40000404a9ea24`；
- log file SHA-256：`8d3cd1e4c2505c557366b6d1636e0ad44cbb10e2064291c60ae5d966b7b9997a`；
- 13 个 domain、4,811 个 native collision prim、occupancy `0.02..0.5833`；
- material policy Gprim 8、静态局部缺失/修补 2/2、unknown 0、residual 0；
- composition diagnostics 0，log 中 material-scope/material-binding warning 均为 0；
- parser、adapter binding 和 forbidden Mission/route/target domain path 检查通过。

因此 F-038/F-039/F-040 的**材质子门**关闭。Gate B 仍为 `active`：当前结构仍只有
`facade=9`、`rubble_edge=4`，完整间接 NVIDIA layer inventory、roof/entrance/alley
支撑域、no-fly/slow zone 和 SAR capacity 尚未冻结。旧 N1 artifact 绑定旧 scene hash，
不得继承；下一步最小可证伪实验是先扩展并测量项目自有 SAR overlay，再从本 v5 scan
重跑完整分块 N1，不能启动 N2 或训练。

## 26. 2026-07-25 低耦合实验流水线与本轮最小推进顺序

### 26.1 不再按“大实验脚本”整体重跑

每层产物不可变、按内容寻址，并保存 `input_hashes`、代码 commit、工具版本、命令、seed、
状态和失败类型。下游只引用上游 hash，不覆盖上游文件。失效规则如下：

| 变化 | 必须失效 | 可以保留 |
| --- | --- | --- |
| City-Lite asset、layout 或 SAR overlay | E0 及全部下游 | 文献、CPU 单元测试 |
| taskgen 代码、ScenarioSpec 或 generation seed | E1 及全部下游 | 同 scene hash 的 E0 geometry scan |
| range/FOV/pitch、ViewPose sampler 或相机标定 | E2 及其下游 | E0 geometry 与 E1 N0 manifest |
| oracle 动力学/约束/solver | E3 与使用 N2 分母的统计 | E0-E2；已保存的原始物理 frame/trajectory 可重新计分 |
| controller/guard/action ABI | E4 及物理下游 | E0-E3 |
| semantic/depth/确认阈值 | N5 和依赖 N5 的分析 | RGB/depth/semantic 原始帧、N0-N4；从帧离线重算 N5 |
| QD archive、RL selector、reward 或表示版本 | E7 及方法实验 | benchmark E0-E6 和基线原始证据 |

任何上游 hash 不变时禁止无理由重跑。任何阈值变化都保持内部版本字符串不变；若变化发生
在冻结运行开始前，则重新落盘配置和结果，若发生在运行开始后则进入后续 backlog。任何情况
都不能原位修改 JSON。失败 episode 与成功 episode 使用相同 artifact schema。

### 26.2 E0-E10 执行顺序

| 阶段 | 只回答一个问题 | 最小输入与 Gate | 失败后的动作 |
| --- | --- | --- | --- |
| E0 环境/资产 smoke | 项目 adapter 能否稳定组成自己的 City-Lite？ | clean commit；8/4/2 m geometry scan；资产/hash/material/forbidden prim 全部核对 | 修 adapter/overlay，不启动 N0 |
| E1 N0 容量与三维性 | 能否自然生成合法 SAR 目标而非平面点阵？ | 先 `8/16` 目标、三 pattern、三 vertical profile；真实 z span/std、结构分布、最近邻、熵、Ripley/配对相关通过 | 降规模或增加公开结构，禁止复制/放宽 clearance |
| E2 N1 收敛 | 目标过少是否来自 ViewPose/FOV/render budget？ | 同一 N0 做 position `8/4/2 m`、yaw `90/45/22.5 deg` 和预注册 pitch sweep；所有 raycast candidates 完整 rendered；成员集合/每目标 witness 收敛 | 只加密不确定区域或修标定，不动 N0 |
| E3 N2 与难度 | 在相同物理预算内理论能完成多少？ | `1 UAV/8 targets` exact CPU 交叉检查，再做 `2 UAV/8` 小实例，最后 `1/2/4/8` bounded；每层 loss set 精确互补、gap/边界明确 | solver 不稳则只称 bounded，停止难度定级 |
| E4 单机原生竖切 | N3 能否在 Isaac 中兑现为 N4/N5？ | `1 UAV/8 targets/120 s`；一条 token 链；applied pose、frame、semantic/depth、多帧、返航和全部失败 receipt | 只修 controller/camera/perception 对应层 |
| E5 双机真实协作 | 两机是否真的交换信息并改变任务？ | `2 UAV/8 targets`；非平移路线、独占工作、实际 packet send/receive、handoff、一次 discovery-driven retask；共享信息必须导致新 token | 没有 action 变化就只能叫并行搜索 |
| E6 基线 screening 与适用性 Gate | 这个任务是否能区分策略且适合 QD+RL？ | 同一批少量 train seeds 比较 3-D coverage、frontier/region allocation、FOV-aware、communication/rendezvous、safety guard 和 target-aware oracle；统一候选/计算/感知预算 | 全部饱和则加难；全部近零则降难；上下文/行为无多样性则暂停 QD+RL |
| E7 四臂双 episode | QD、RL 和组合是否各自改变行为并提高结果？ | Q1R1/Q1R0/Q0R1/Q0R0 配对；episode 1 receipt 改变 episode 2 archive/selector 和实际 token；表示版本/hash 绑定 | 动作不变则不得称 online；只多算力则不得称 QD 增益 |
| E8 paired pilot/power | 正式实验需要多少 seed？ | train-side paired pilot 估计 `N5/N2` 方差、配对相关、失败率和效应量，随后冻结样本数 | 方差过大先按失败类型分层，不直接加完整矩阵 |
| E9 冻结矩阵 | 哪些因素和交互进入正式实验？ | 先固定 8 目标做 1/2/4/8 fleet；再做 fleet×target、occlusion×range/pitch、fleet×communication；仅通过 B-F 的 32/48/64 可启用 | 不跑全笛卡尔积；无主效应依据的因素留作诊断 |
| E10 因果比较/盲测 | 结论能否在 held-out 条件复现？ | 冻结 train/validation/test；同 scenario/episode/seed 配对；一次 blind test；报告全部失败、95% CI、效应量和多重比较 | 失败如实进入结论，不调阈值重测 blind set |

### 26.3 “机群越大效率越高”是待检验假设

固定同一份 `8-target` N0，比较 1/2/4/8 机，预注册三个方向：固定时间内 `N5` 不下降、
达到 50%/75% N2 的时间缩短、确认吞吐 `N5/makespan` 提高。同时报告速度提升
`S_k=T_1/T_k`、并行效率 `S_k/k`、重复覆盖、通信、guard、能耗和失败率。更大机群可保持
较小机群的路线作为机会下界，但真实 N5 不能靠代码强制单调；如果 8 机因避碰、通信或
重复覆盖更差，正确结论是存在饱和点或协调瓶颈，而不是修改数据。

另做固定单机负载的 `1/8、2/16、4/32、8/64` 扩展实验，但 32/64 只有在 E1-E3 证明
自然容量、N1 和 N2 后才启用。固定任务实验回答“多加无人机有没有用”；工作负载扩展
回答“系统扩大后单位无人机效率是否保持”，两者不得混成一张单调曲线。

### 26.4 本轮结束后的唯一下一步

完成 CPU 全量验证、提交并推送 clean `main` 后，先重跑项目自有 E0 geometry scan。
旧 `E:\rivermark-runs`、旧 scene hash 和 dirty-tree artifact 一律不用。E0 通过后先用
`8 targets` 做最小原生链路 smoke，但它不是主实验，也不能外推到 32/48。随后必须按
`16 -> 32 -> 48` 逐级推进：16 做小规模校准，32 做主实验候选，48 做压力候选；64
只有在原生容量、N1 收敛和 N2 证据都通过后才启用。N1 收敛前不启动 N2 排名，单机
N3-N5 未闭环前不启动四臂训练。

本轮 CPU Gate 使用
`C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe`：187 项 pytest、
54 个 Python 文件 repository checker、Ruff、wheel/sdist build、editable install 和
`git diff --check` 全部退出 0。它只批准进入 clean-commit E0，不批准任何 native N1、
N2、N5 或方法结论。

## 27. 2026-07-25 封板前队列与执行协议复核

本轮只做封板修复，没有改变 `0.1.0`、N0-N5 定义、任务参数、seed 划分、方法四臂或统计
终点。发现并修复一个会影响在线实验的队列排序问题：旧排序把所有 episode 1 排在 episode 2
之前，导致同一 pair 的临时 archive/RL state 可能跨大量 job 暂存；现在按
`split -> scenario_seed -> physics_seed -> condition -> method/arm -> episode_index` 排序，
并由回归测试要求 episode 2 紧跟其依赖的 episode 1。

冻结配置和队列重新计算为：

- freeze SHA-256：`2fcb21338b6502e69fe0bfe63440a276ab34cc7141ab0fd039791a5f6002d9ff`；
- 物理去重队列：522 jobs（train 60、validation 282、test 180）；
- queue SHA-256：`c3309b52b2f76a929be40ba3b56ec2f526137a350aa1447cdfe8b617953ad071`。

本轮结构条件生成修复改变了 catalogue content hash，因此旧 freeze/queue
（`279d542...` / `44f663...`）只能作为历史审计记录，不能用于执行；当前
freeze authority 绑定 catalogue hash
`245c9a297236af5b7b194a6b80afbd85ede6f711643813974c917dc2cfa38c50`。

正式运行协议已固定为 batch backend：一次加载 Isaac 场景、连续 reset，多 job 写入独立
result；`--backend-protocol job` 只用于单 job smoke/debug。成功且证据完整的现有 artifact
通过 queue/job/schema/hash 校验后直接采用；仅缺可选日志不重跑。backend 非零退出但完整
result 已落盘时也采用 result，并记录退出码；无效 result 进入失败账本，不能伪造成成功。

本轮验证使用项目解释器完成：187 项 pytest、repository checker（54 个 Python 文件）、
Ruff、wheel/sdist build、editable install 和 `git diff --check` 全部通过。上述 CPU 结果只
批准进入 clean-commit/E0，不批准原生 N1-N5、正式 N2 或任何方法排名。下一最小可证伪步骤
仍是用同一 clean commit 重跑 E0 geometry scan，随后只推进 8-target 的 E1/E2；在原生链
闭环前不扩大实验矩阵。

本轮本地提交为 `2f77373`；两次 `git push origin main` 均因无法连接
`github.com:443` 失败，远端尚未同步。网络恢复后只允许推送现有 `main`，不 force push，
不改变冻结文件、版本字符串或队列哈希。

## 28.1 Recall, headroom, time, and distribution calibration

The benchmark must be neither invisible nor saturated. These are calibration
rules for selecting the centre condition from the pre-registered bank. They do
not change N0-N5, version `0.1.0`, blind-test seeds, or the frozen matrix.

1. **Visibility:** formal centre tasks require `N1/N0 >= 0.90` and at least
   three actual altitude bands. Lower values remain labelled diagnostics, not
   hidden algorithm misses.
2. **Reachability:** use evaluator-only N2, never route or target-distance
   proxies. The centre must satisfy `0.65 <= N2/N1 < 0.90`.
3. **Headroom:** run all four executable baselines on the same pilot episodes.
   The strongest baseline should be in `0.40 <= max_b(N5/N2) <= 0.65`; a paired
   upper bound above `0.75` is near-ceiling and cannot be the primary centre.
   If all rows are near-ceiling, report non-identifiability; if all are near
   zero, report overload or execution failure. Do not tune baselines to create
   a desired result, and do not inspect Q1R1 test outcomes when choosing rows.

Use only frozen time budgets `120/300/600 s`. Select the centre using bounded
oracle and baseline pilot evidence, normally with balanced `N2/N1` and
`T_oracle/T_budget` around `0.75--0.95`. Report time to 50/75/80% of N2,
makespan, timeout, return failure, and throughput. Never change coordinates,
clearance, or confirmation rules to manufacture a curve.

### Target-count decision (2026-07-25)

The experiment is not an eight-target experiment. The count has five distinct roles:

| Count | Role | Allowed claim |
| --- | --- | --- |
| 8 | native N3->N5 smoke and controller/perception debugging | proves only that the chain can produce evidence on a small task |
| 16 | calibration and cross-check | estimates small-task variance and catches scale-specific failures |
| 32 | primary comparison | all QD/RL arms and strong baselines must report this scale |
| 48 | stress/generalization | tests congestion, occlusion and coordination under a heavier load |
| 64 | optional capacity stress | included only if native overlay capacity, N1 convergence and N2 are admitted |

No result from 8 targets is used to support a 32- or 48-target claim. The primary task is
selected only after three independent checks on the same frozen manifest:

1. **Visibility:** `N1/N0 >= 0.90`, at least three measured altitude bands, and converged
   rendered-depth witness sets. A low value is a sensor/ViewPose problem, not evidence that
   the method missed targets.
2. **Reachability:** evaluator-private exact/bounded N2 gives a calibrated load. The balanced
   candidate is `0.65 <= N2/N1 < 0.90`; feasible and overloaded candidates are retained as
   separate controls.
3. **Headroom:** all executable baselines run with identical budgets. If the strongest baseline
   is near zero, reduce difficulty only by choosing a pre-registered easier budget/scale; if it
   is near N2 ceiling, choose a pre-registered harder budget/scale. Coordinates, target IDs,
   clearance, matching, and confirmation thresholds are never changed to create a gap.

Time is selected from the frozen set `120/300/600 s` using N2 makespan and baseline pilot
evidence. The main condition normally uses the budget whose oracle consumes about `75--95%`
of the budget and whose strongest baseline is neither floor nor ceiling. Report time to
`50/75/80%` of N2, makespan, `N5/N0`, `N5/N2`, timeout and return failure. A low N5 is first
localized through the funnel (`N1`, `N2`, `N3`, `N4`, `N5`) before any task redesign.

The spatial distribution is continuous 3-D, not a set of horizontal planes. `dispersed`,
`mixed`, and `clustered` are independent of height profile and occlusion. Cluster centres come
from public SAR structures; hard-core separation, local occupancy, clearance, altitude-band
coverage, nearest-neighbour statistics, height entropy and cluster purity are recorded. The
old F1--F6 entries are failure causes, not active algorithms: their useful constraints (route-
independent N0, geometry-derived visibility, bounded N2 naming, native evidence, and hashed
scene identity) remain enforced; their old coordinates, route-conditioned targets, fixed-height
planes and distance-as-found logic are retired.

Distribution is accepted only when diagnostics show: dispersed has larger 3-D
nearest-neighbour distance and lower pair correlation; clustered has elevated
Ripley/pair correlation near public structural centres; mixed contains both
components; all formal profiles have continuous z, real span/std, and at least
three altitude bands; every target has structural provenance, measured
occupancy, clearance, witness count, and geometry-derived occlusion evidence.
The current native scan must not claim roof/entrance/alley capacity before
those domains are present. Rows requiring copied targets or relaxed clearance
fail capacity admission.

Historical F-001--F-006 are not an active algorithm. Their reusable ideas are:
independent N0/funnel (F-001), 3-D point processes and diagnostics (F-002),
ray/depth occlusion (F-003), bounded oracle/gap (F-004), native receipt causal
evidence (F-005), and content-hash fail-closed scene identity (F-006). Old
coordinates, route-conditioned visibility, fixed-height lattices,
root-distance found scores, and `E:\\rivermark-runs` are not inherited.

Five-day priority is: Day 1 E0/N0/N1; Day 2 N2 and baseline headroom pilot;
Day 3 native 1/2-UAV N3-N5 plus communication handoff; Day 4 fresh QD/RL,
ablations and admitted fleet scaling; Day 5 batch execution, paired statistics,
one blind test, hashes and publication. Pending native jobs remain pending and
are never replaced by CPU contracts or external data.

## 28. 2026-07-25 strict evidence and validation-screening repair

This post-freeze repair keeps package version `0.1.0` and does not change the
ScenarioSpec, seeds, thresholds, N0-N5 definitions, or frozen queue design.

- Successful native results now require complete nested N0-N5 retained IDs,
  exact adjacent loss sets, count agreement, and an explicit boolean
  `formal_benchmark_admission`. A low-recall episode may remain execution
  evidence, but cannot silently become a scientific pass.
- Validation screening now includes Q1R1, all three ablations, and every
  executable preregistered baseline. The earlier omission of Q1R1 was a real
  screening defect.
- Regression fixtures now use complete retained/loss IDs instead of the
  historical `{present: true}` placeholder.

Using the project Isaac Python environment, pytest, repository checker, Ruff,
freeze checker, wheel/sdist build, and `git diff --check` all pass. Commit
`722d7f1` is pushed to `origin/main`. This authorizes the next native E0/E1
execution only; it does not establish native N1-N5, formal N2, executable
baselines, validation admission, or a QD+RL paper result.

The remaining scientific blockers are unchanged: the SAR overlay still needs
complete support-domain closure, native ViewPose N1 convergence is open, the
CPU capacity proxy is not formal N2, native N3-to-N5 receipts are open, the
four strong baselines are not executable, validation admission is not yet
bound to a statistics artifact, and the native two-episode online causal test
has not run. These are gates, not reasons to rewrite a valid low-recall result
or change the version string.

## 29. 2026-07-26 QD scene-richness audit

The question was whether City-Lite is too simple for QD. A blind adversarial
review is recorded in `reason/rounds.md` and `reason/verdict.md`. The result is
conditional, not a permission to redesign the scene:

- The declared benchmark factors are potentially sufficient: spatial pattern,
  vertical profile, geometric occlusion, fleet size, communication, time,
  safety and remaining budget can create different public contexts.
- The verified native scene is not yet sufficient evidence. The latest scan
  still reports a narrow confirmed support-domain inventory, while roof,
  entrance and alley capacity and the full SAR overlay remain open. A list of
  allowed structure labels is not proof that those structures exist in the
  frozen composition.
- The current candidate generator and descriptor are an independent risk. The
  CPU representation has three planned dimensions (spatial, vertical,
  communication), but QD is useful only if native receipts show multiple route
  families, non-collapsed descriptor cells and different realised safety,
  communication and confirmation outcomes. A non-empty archive or different
  candidate IDs is not sufficient.

The minimum falsifiable QD-suitability pilot, after N1/N2 admission, is a
frozen 32-target task with the same starts and budgets across 1/2/4/8 UAVs.
It must record: candidate route-family count; translation/rotation/mirror
rejection results; per-agent exclusive work; descriptor-cell occupancy;
realised descriptor spread after N4/N5 receipts; non-dominated archive count;
communication/safety trade-offs; and the strongest-baseline headroom. The pilot
passes the scene/method richness check only if several route families and
descriptor cells survive execution and produce non-identical realised outcomes.

If this pilot collapses, the repair is evidence-directed: add or repair public
SAR support domains only when native geometry is the bottleneck; repair
ViewPose/occlusion when N1 is the bottleneck; repair candidate mutation or
descriptor definitions when routes vary but descriptor cells collapse; repair
communication/safety execution when routes differ but receipts do not. Do not
add decorative obstacles, random context fields, or a full Cartesian matrix to
manufacture QD diversity. The frozen 32-target task remains the primary
comparison candidate, and 8-target results cannot support a QD claim.

## 30. 2026-07-26 QD richness pilot and baseline-strength repair

The first executable 32-target CPU pilot falsified two assumptions in section
29. With the old route generator, the single-UAV arm could produce only 25
unique admitted route geometries for a required pool of 32, and the 8-bin QD
grid occupied only 1--3 planned cells for larger fleets. This was not evidence
that City-Lite itself was too simple: route generation ignored public LoS until
late rejection, the CLI placed default starts in catalogue order, and the old
descriptor saturated as soon as a large fleet touched every region/altitude
label.

The repair keeps package version `0.1.0`, all scenario/episode fields, seeds,
N0-N5 definitions, the frozen queue, and the target manifest unchanged. It:

- selects a target-free farthest-point nested start prefix for 1/2/4/8 fleets;
- constructs each closed route from public LoS-valid transitions;
- samples reproducible geometry mutations from a bounded neighbourhood instead
  of cycling through only the three nearest poses;
- provides low-focus, balanced, high-focus, and vertical-sweep route families;
- uses planned spatial/vertical search focus and communication burden as the
  three candidate descriptor proxies; archive entries still require the same
  quantities recomputed from native applied poses and packet receipts;
- adds a target-free richness gate for unique routes, route families,
  descriptor cells/entropy, exclusive work, and transformed-copy rejection;
- defines a cumulative baseline ladder in code. Independent 3-D coverage is a
  diagnostic lower bound only. Cooperative region/frontier, FOV-aware region
  allocation, and communication/rendezvous/safety are the three primary
  comparators. The evaluator-private bounded oracle is never executable as a
  method.

The reproducible command is:

```powershell
$python = 'C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe'
& $python tools/run_qd_richness_pilot.py `
  --output debug/qd_richness_pilot_20260726.json
```

The ignored artifact SHA-256 is
`69BE9224256845F0FE7AF1FFE6BA7AA7437EDDC46CD4A456B200EA206BB6CF3E`.
All fleets generated 32 unique routes. Planned descriptor-cell counts for
1/2/4/8 UAVs were `10/6/4/6`; route-family counts were `5/5/6/20`; every route
passed the geometry-only copy/exclusive-work gate. The 32-target manifest had
32 distinct z values, four measured altitude bands, `15.378 m` z span,
altitude entropy `0.975`, region entropy `0.997`, and a `0.5` clustered
fraction. The three primary baseline pools passed the planned richness gate;
independent coverage deliberately did not, because it exposed only three route
families.

This result closes only the CPU planned-behaviour supply defect. It does not
prove native scene richness, actual communication, realised descriptor spread,
non-dominated archive size, baseline headroom, N4/N5 trade-offs, or a QD/RL
gain. The next immutable experiment is the same 32-target pilot after native
N1/N2 admission. It must recompute descriptors from applied camera/packet
receipts. If those cells collapse, repair the measured bottleneck; do not add
decorative random obstacles or retune targets to create a method advantage.

Noise policy is therefore fixed: no unstructured scene noise and no change to
N0. Training may replay measured camera/depth, actuation, latency, packet-loss,
and hidden-obstacle perturbations through the existing physics seed. Paired
validation/test methods receive exactly the same frozen perturbation. This
follows FlightBench's measured-latency calibration, SEAMLiS's paired hidden
obstacles, the RA-L 2026 fleet/clutter/communication factorial design, and
CARIC's explicit 3-D ViewPose/LoS conditions; noise is a controlled robustness
factor, not a device for manufacturing QD diversity.

## 31. 2026-07-26 native-scene richness closure and strong-baseline boundary

The CPU pilot in section 30 was insufficient as scene evidence. Its default
catalogue used a `[-30, 30] x [-30, 30] x [0, 20]` cylinder fixture, while the
current native scan uses approximately `[-46, 46] x [-48, 44] x [8.9, 15.0]`
and 13 mesh/voxel support domains. The CPU target z-span of `15.378 m` therefore
cannot be cited for native City-Lite. This CPU/native mismatch is a confirmed
root cause, not a presentation detail.

The repair adds a target-free native planning catalogue. It derives support
sites, four altitude levels, public region labels, and ring ViewPoses only from
the frozen scan AABBs and scene bounds. It reads no target, witness, route,
policy, N2, or receipt. Its cylinder LoS is deliberately conservative and
remains a planning proxy; native raycast, guard, and physics execution retain
authority.

Reproducible command:

```powershell
$python = 'C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe'
& $python tools/run_qd_richness_pilot.py `
  --native-geometry debug/native_runs/geometry/e0_clean_9f8bc7a.json `
  --output debug/qd_richness_native_planning_20260726.json
```

Artifact SHA-256:
`CA1CD74A061A695714C66226FE57C8C43A79A1DF9848C5BE22E5AF7C57B0F5FC`.
The target-free native planning pools produced 32 unique candidates for every
fleet. Descriptor cells for 1/2/4/8 UAVs were `12/11/9/7`; route-family counts
were `6/15/18/26`. No scene noise or target-conditioned route was used.

The native 32-target distribution probe produced these decisions:

- dispersed/balanced-3d/low: four altitude bands, 28 unique z coordinates,
  11 support domains, and both facade/rubble support; admitted for the next
  calibration step;
- mixed/balanced-3d/medium: four altitude bands, 26 unique z coordinates,
  10 support domains, and both facade/rubble support; admitted as the centre
  candidate for native N1;
- clustered/high-access/high: three altitude bands and 28 unique z coordinates,
  so it is not 2-D, but all 32 targets fell on facade support in only three
  domains; rejected as a main richness condition and retained only as a
  single-structure stress condition.

This closes planned native candidate supply, not QD usefulness. The immutable
next falsification is a committed-clean native rendered N1 pilot for the same
32-target mixed centre, followed by realised descriptor/N4/N5 spread. QD is
useful only if multiple realised cells survive and trade quality,
communication, safety, and confirmation; a large planned archive alone is
insufficient.

Baseline status is now fail-closed:

- independent 3-D coverage is executable only as a diagnostic lower bound;
- cooperative region/frontier, FOV-aware allocation, and
  communication/rendezvous/safety are primary comparator candidates, but the
  current code implements only their fixed-budget planning candidate pools;
- no baseline is currently `native_claim_eligible`;
- the bounded oracle remains evaluator-private and non-executable as a method.

The three primary baselines become strong only after the native runner proves
their named online behaviour with equal candidate, compute, sensor, time, and
physics budgets. The paper must beat the strongest admitted non-oracle
baseline, not merely independent coverage. Arbitrary obstacle, texture, or
target noise remains forbidden. Training robustness may use frozen measured
camera/depth, actuation, latency, packet-loss, and hidden-obstacle
perturbations, paired identically across methods.

## 32. 2026-07-26 native 32-target N1 falsification

Source commit `25cb66cfaf447b60ff6cde0e2b20b1c81e5d94ea` was clean and
published before collection. The frozen centre condition was regenerated from
the project-owned scan with 32 targets, seed 2001, mixed spatial pattern,
balanced-3d vertical profile, medium occlusion, four 4 m clusters, and a 0.5
cluster fraction. The manifest SHA-256 is
`2A2F70189FD093F8D839CF903A844F6E65441EC69B5E010A19A3189A93BA6324`.

The native Isaac sweep used position steps `8/4/2 m`, yaw step `45 deg`, camera
pitch `15 deg` down, range `10 m`, `90 x 60 deg` FOV, and an aspect-consistent
`104 x 60` renderer. Its artifact SHA-256 is
`7DE02D813A3155BFCF92388AC4006CB394D4A8F28AB021DFC8CE52411BC43D8B`;
the evaluator report SHA-256 is
`66A240D92E6164663C7C7F609FE1DE7E92780A55EE8F21B9D2CD764C1F1CC522`.

| Resolution | Raycast N1 | Rendered N1 | Raycast witnesses | Rendered witnesses | Unchecked | Complete |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| coarse | 32/32 | 24/32 | 262 | 124 | 0 | yes |
| medium | 32/32 | 32/32 | 1,854 | 843 | 0 | yes |
| fine | 32/32 | 32/32 | 13,058 | 5,505 | 6 | no |

Medium-to-fine target membership has zero symmetric difference, below the
pre-registered 0.02 tolerance. This falsifies the claim that the frozen centre
task lacks enough theoretically visible targets under the candidate camera.
It also means arbitrary scene noise is not needed to repair N1 scarcity.

This is still diagnostic, not formal N1. Five blockers remain: six fine
raycast candidates were not rendered; the full public ViewPose universe is not
established; yaw resolution was not swept; each fixed pitch has not been
validated; and rendered surface-area/occlusion statistics are absent. More
importantly, 32/32 theoretical visibility does not establish N2 budget
reachability, primary-baseline headroom, realised archive spread, or N4/N5.

The next minimal falsification is therefore not another target-generation
change. Freeze this N0 and run equal-budget N2/N3 headroom plus one native
realised-descriptor pilot for the diagnostic lower bound and the three primary
baseline candidates. A primary baseline remains non-claim-eligible until its
online belief/frontier update, FOV allocation, packet exchange, rendezvous,
guard, and collision receipts prove the behaviour named by that baseline.
Only measured camera/depth, actuation, latency, packet-loss, and hidden-obstacle
perturbations may be introduced later as paired robustness factors; they may
not alter N0 or manufacture QD archive occupancy.

## 33. 2026-07-26 realised-QD pressure and RL fail-closed gate

The first applied-pose CPU pressure replay was run before any native ranking.
It used 32 public candidates, fleets 1/2/4/8, three candidate seeds per fleet,
and completion fractions 1.0/0.75/0.5/0.25. Each descriptor was recomputed
from the retained applied poses and communication event outcomes. The artifact
`debug/qd_execution_pressure_20260726.json` has SHA-256
`b86ebcbf971ad414813173a32c9355be80a1b8f1090cc08dac9df3c87573b6a9`.

This is a falsification result, not an admission result. For 8 UAVs, planned
cells were 5--7. Most prefix replays kept at least four realised cells, but
seed `2026073404` at 50% completion fell from 5 planned cells to 3 realised
cells (ratio 0.6). Therefore the statement “8 UAVs stably occupy six cells” is
retired. The only defensible statement is that planned candidate supply is
adequate and execution collapse remains an open native N3/N4/N5 risk. Native
receipts must report applied pose samples, evidence hash, route completion and
packet outcomes; planned descriptors cannot update the archive.

RL now has an explicit validation admission state. `ContextualOnlineQDRL` keeps
the Q1R1/Q0R1 factor identity but can be set to `rl_admitted=false` with a
hashed checkpoint and reason. `ResultQualityGate.rl_admission_reasons()` uses
paired held-out N5/N2 values and the pre-registered 0.02 margin: RL is disabled
if Q1R1 loses to Q1R0 or Q0R1 loses to Q0R0. A failed RL gate is recorded as a
method result, not hidden by retuning; a later validation pass may create a new
method state without changing the package version.

The next minimal experiments are fixed: (1) regenerate a clean native scan and
32-target mixed manifest, (2) run the same N1 sweep at range 6/10/14 m and
pitch 0/15/30 degrees, recording the best-single-height fraction and altitude
band requirements, (3) calibrate bounded N2 under the same starts/budget, and
(4) run one native applied-pose pilot for all four QD/RL arms. No formal method
ranking or scene-noise redesign is allowed before those gates. The public
candidate generator is now regression-tested against two hypothetical private
target seeds and produces identical candidate digests, so the method has no
target-distribution shortcut.

## 34. 2026-07-26 QD prefix stress and effective-3D audit

The planned-cell claim was stress-tested with the same public candidate pool
under deterministic route-prefix completion fractions `1.0/0.75/0.5/0.25`.
The expanded artifact `debug/qd_execution_pressure_20260726_seed16.json` has
SHA-256 `00d066413584492dafa23a9a73e13bf410fbdc5209018e6f10da6c3fec4d30ef`.
It uses 16 candidate seeds for each fleet, 32 candidates per seed, and no
target coordinates. For 8 UAVs, the 50% prefix has one collapse below the
four-cell diagnostic floor (`3/5`, ratio `0.6`) in 16 seeds; the other 15
seeds retain at least four cells. This is an intermittent execution-pressure
failure, not evidence that six cells are stable. The route-prefix audit is
non-formal until native applied-pose and packet receipts are available.

The receipt contract now rejects a `native-applied-pose-v1` descriptor without
both a positive sample count and a SHA-256 evidence digest. A missing source
must carry no descriptor value, so the old all-zero default cannot silently
enter QD/RL state. A new prefix-spread audit and regression test compare
planned cells with descriptor cells recomputed from retained public poses.

The native richness audit now treats an effective single-height visibility
fraction of `0.80` or higher as a 2-D failure when that N1 diagnostic is
available, and it requires every target's z coordinate to lie within its
support-domain vertical extent. An older full N1 diagnostic (the four-cluster
manifest, not the current capacity-calibrated manifest) already exposes the
risk: one rendered flight height covered `28/32 = 0.875` targets. This is
recorded as a diagnostic warning only; the current manifest must be rescanned
from a clean commit before deciding whether to change the sensor FOV or the
target distribution.

The first attempt to rescan the current manifest while these source edits were
uncommitted was rejected by the native tool (`native capture requires a clean
committed source tree`). This is an expected integrity failure, not a native
result. The next falsifiable step is a clean current-manifest N1 sweep with
the existing frozen sensor, followed by a 45-degree vertical-FOV diagnostic
only if the effective-2-D gate fails. N0 is not changed by an FOV diagnostic;
the center task remains non-admitted until N1/N2 calibration and headroom are
complete.

## 35. 2026-07-26 native FOV root cause and visual-limited framing

The clean source `3eff91b` was held fixed while the current capacity-calibrated
32-target mixed/balanced-3d/medium manifest was rendered at range 10 m, pitch
15 degrees, position steps `12/8/4 m`, yaw step `45 degrees`, and three camera
geometries. The ignored native artifacts and hashes are:

| Sensor arm | Fine rendered N1 | Best single-height N1 | Result |
|---|---:|---:|---|
| 104 x 72.9 deg | 31/32 | 29/32 = 0.90625 | effective 2-D failure |
| 90 x 60 deg | 32/32 | 28/32 = 0.875 | effective 2-D failure |
| 60 x 45 deg | 32/32 | 24/32 = 0.75 | improved, but fails the current strict `<2/3` Gate |

Artifact hashes are `D26962AF7D98D54C4157EEAA7B630EAA8F5547B07B239392FD8C4283439FD3FA`,
`A6D4FEFF68BDF11E3F949BE2FC8E40D639811713C9A47764C1FE72CA03718DBD`, and
`9B02FF2BAEFE84D0FC5F87ADC5028A233C6ED791487EF5052EF37FC6B9B20558`, in the
same table order. Medium-to-fine membership changes remain an open convergence
gate; these sweeps are diagnostics, not benchmark admission.

This confirms the effective-2-D root cause as camera geometry: the old wide
vertical FOV allowed one height plane to cover most targets. It does not justify
regenerating targets, adding arbitrary obstacles, or claiming N5. The formal
EpisodeSpec/CLI/native sweep defaults and the frozen centre queue identity are
now explicit `60 x 45` degrees, so an episode cannot silently use a different
sensor arm. N0 remains unchanged because FOV is an EpisodeSpec factor.

The paper framing can be stated as **visual-limited 3-D multi-UAV search**:
FOV, range, geometric occlusion and multi-frame confirmation are public sensor
conditions, while N4/N5 remain measured physical-camera and semantic/depth
evidence. This is defensible without changing the benchmark into a fog demo.
Atmospheric profiles (clear/haze/smoke) are a separate, blocked factor until
native rendering can record a profile ID, attenuation/depth behavior, seed and
the resulting RGB/depth receipts. Post-hoc image noise is explicitly rejected
because it would make visibility changes unauditable.

External evidence was refreshed on this iteration. `herolab-uga/SPACE-MAP` was
read at commit `a96cd9e42eae23f6956e05edb3d2e4614edffeea`; its RTAB-Map/Kimera
RGB-D synchronization, spatial map merger, and 3-D/2-D frontier reporting
support our public-belief and communication trace design, but it is a ROS
ground-robot mapping package, not an aerial N5 benchmark. GitHub API searches
also identified `luigifreda/3dmr` and `LTU-RAI/FRAME` as relevant 3-D mapping
references; shallow clones were unavailable due to transient network resets,
so no code was copied or treated as read. OpenAlex returned the 2024 paper
“Cooperative 3D Exploration and Mapping using Distributed Multi-Robot Teams”
(DOI `10.1109/icarsc61747.2024.10535925`) and a high-noise broad result set;
Semantic Scholar returned HTTP 429 and arXiv returned no exact result for the
quoted query. These limitations are recorded rather than silently upgraded to
full-text evidence.

The next minimal falsifiable test is a CPU/native N1 condition sweep over the
frozen `60x45` arm at recognition ranges `6/10/14 m` and pitches `0/15/30`,
reporting fine N1, best-single-height fraction, altitude-band coverage, and
structure/occlusion strata before N2 or method ranking. QD pressure remains
open until native applied-pose receipts; no five-day method run is admitted by
this diagnostic alone.

## 36. 2026-07-26 structure-conditioned vertical target repair

### Trigger and root cause

The previous generator sampled `z` from the entire scene bounds before
validating the selected support. A target could therefore be generated above a
low rubble/alley structure or below the useful envelope of a tall roof. The
distribution was numerically 3-D but structurally implausible, and this could
make obstruction and vertical search difficulty meaningless.

### Change made

`taskgen/generator.py` now samples height after selecting a support site and
constrains it to the site's measured vertical envelope with the same 0.75 m
margin used at scene bounds. The actual altitude band is recomputed from scene
coordinates, not copied from the sampling prior. The CPU City-Lite fixture now
has four explicit support heights: facade 11 m, roof 18 m, alley 6 m and
rubble-edge 3 m, all grounded at z=0. This preserves a genuine high structure
while preventing high-band targets from appearing on low structures.

### Evidence

- `tests/test_taskgen.py` checks every target against its support envelope and
  rejects high-band targets on alley/rubble supports.
- The center candidate regenerated with the new catalogue had 32 unique z
  values, four occupied altitude bands, and CPU N1 `31/32` at 10 m/15 degrees.
  The 64-target mixed probe had CPU N1 `62/64` under the same sensor.
- A deliberately short-range horizontal 64-target diagnostic at 6 m/0 degrees
  produced `56/64`, retaining three visible altitude bands and failing the
  0.90 calibration threshold as intended.
- A full 6/10/14 m and 0/15/30 degree native sweep is still required; these CPU
  values are not formal native N1 admission.

### Reproducibility and boundary

The catalogue content hash changed to
`245c9a297236af5b7b194a6b80afbd85ede6f711643813974c917dc2cfa38c50`.
Package version remains `0.1.0`; old manifests bound to the former catalogue
hash are intentionally incompatible and must not be reused. No target count,
FOV or route was altered to make QD look richer. The modification is a
benchmark-geometry repair, not a method result.

### Literature decision

The 2026-07-26 targeted OpenAlex/GitHub search and its evidence boundary are
recorded in `docs/LITERATURE_REVIEW_2024_2026.md`. The inspected references
support synchronized RGB-D/map receipts, explicit 3-D allocation and
fleet/communication ablations; they do not support adding unmeasured fog or
smoke noise before native attenuation evidence exists.

## 37. 2026-07-26 QD occupancy recheck after catalogue rebinding

The target-free CPU richness pilot was rerun against the repaired catalogue.
Artifact `debug/qd_richness_current_20260726.json` has SHA-256
`acd40797680b9ff97aae6fbb27d624f5bf8a2e02454e384b8c7d96bf786f0391`.
All 1/2/4/8 fleets produced 32 unique public route candidates; the 8-agent
pool occupied eight planned descriptor cells, with 18 route families and no
translated/rigid-copy pairs. This is a supply and geometry diagnostic only;
the artifact is `formal=false` and does not establish realised QD occupancy.

The applied-prefix pressure replay was also rerun for 16 candidate seeds per
fleet. Artifact `debug/qd_execution_pressure_current_20260726.json` has
SHA-256 `9e414c4f5315ed0926514d3858eca1befc1ea77daa8edef84ed719f0fed0e44e`.
At full completion, 8-agent realised cells were 6--8; at 25% completion the
realised/planned ratio reached `0.625` in the worst seed. Therefore the former
"8 agents occupy six cells" statement remains unproven: planned occupancy is
adequate, but partial execution can still collapse or change cells. Native
applied-camera, packet, N4 and N5 receipts remain a hard admission gate.

## 38. 2026-07-26 regression and execution boundary

The full test suite initially exposed a stale hard-sensor assertion after the
structure-conditioned target repair. The old 64-target clustered arm was
actually `N1=64/64`; the regression now uses high-access/6 m/30 degree and
correctly fails the 0.90 calibration gate. The reproduction and fix are logged
in `debug/benchmark_revision_20260725/{hypotheses,eliminated,findings}.md`.

The current software gates are therefore: focused freeze/queue tests pass,
the QD diagnostics are recorded as non-formal, and the native method queue is
still paused. No five-day ranking, QD gain, RL gain, or final recall claim is
valid until a clean native N0--N5 slice and paired baseline headroom pass.

## 39. 2026-07-26 native target-capacity audit

The voxel-backed scan `debug/native_runs/geometry/geometry_scan_4da3c93.json`
was run through the new reproducible command:

```powershell
python tools/native_target_capacity_audit.py `
  --geometry debug/native_runs/geometry/geometry_scan_4da3c93.json `
  --output debug/native_target_capacity_20260726.json
```

The 63-row artifact has SHA-256
`e32859af4a256a22161f7f5715a82410422836543b2a49bbc11cfb1a666ce940` and
contains 27 passes plus 36 explicit capacity failures. The frozen 32-target
mixed radius-4 centre is among the failures on this scan. This is a blocker,
not a result to hide: no clearance, separation, occupancy floor, or target
count was relaxed, and no targets were copied. A clean Isaac geometry scan must
be regenerated after the selector fix; only then can the freeze be revised or
admitted. The queue is therefore still paused before native method training.

## 40. 2026-07-26 native cluster dead-end repair and centre recalibration

The clean geometry scan was regenerated after commit `ab3a946` with the project
IsaacLab interpreter:

```powershell
$python = 'C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe'
& $python tools/native_geometry_scan.py `
  --scene-contract examples/citylite_native_adapter_v1.json `
  --output debug/native_runs/geometry/geometry_scan_clean_ab3a946.json `
  --headless
```

It contains 13 native mesh/voxel support domains and has scan hash
`0b0288541b61f552845f99f2743a3206fdef0df88d0e2fff70b3f5f9582a1c01d`.
The clean 63-row capacity audit has hash
`b1d4a73893eafb147276cb2f709b58890ab694b04bcb7b392470529fab5e323b`.
The old `mixed(4,4 m,0.5)` centre failed for every representative train and
validation seed. Inspection showed a random greedy assignment dead end rather
than a missing legal point.

`native_evidence._select_clustered()` now performs 32 deterministic independent
assignment attempts with the same frozen RNG stream. It never changes
clearance, separation, radius, or count. A fixed-seed regression over
`2001--2005` and `4001--4003` passes for the repaired centre
`mixed(8 clusters, 6 m, 0.5)` at 32 targets, with all four altitude bands.
The freeze therefore adds the explicit `mixed:32` override. The native pilot
hash is `8175de020c379312115b65258c556c796bd32fd5bd09b4b91980386c52ae6027`.

The same audit still rejects some 64-target mixed and high-density clustered
conditions. Those rows remain capacity failures; 64-target fixed-workload
scaling must use the native-admitted dispersed arm unless a later frozen scan
proves another arm. This is a benchmark boundary, not a lowered success
threshold. The queue remains blocked on rendered N1 convergence, bounded N2,
and native N3--N5 receipts. No QD/RL ranking or five-day claim is admitted.

## 41. 2026-07-26 instance-visible N1 and validation admission audit

### Confirmed evidence defects

The completed native N1 artifact at commit `63c4542` cannot be promoted to
formal evidence. Its rendered-pixel predicate accepted every renderer instance
whose class was `search_target`; while evaluating target A, pixels belonging to
target B could therefore credit A. The repaired predicate requires both the
public class label and the unique evaluator-private `target_id`. Unit tests
cover the correct instance, a different target, substring class labels,
missing instances and invalid target IDs. N0 generation and the method ABI are
unchanged: the private ID is used only by the evaluator.

The same artifact reports 6,376 stale Fabric camera positions although its USD
pose closure is current. A bounded native `A1 -> B -> A2` differential probe is
now the next execution step. It holds camera position fixed, looks toward one
target, looks away, then looks back, and records USD/Fabric closure, unique
target pixels and RGB/depth/semantic hashes. The preregistered pass pattern is
`pixels > 0, 0, > 0` with all three USD closures valid. Until this probe passes,
no full N1 rerun is useful and no old rendered N1 is admitted.

### Validation-to-blind-test interlock

The former plan named benchmark and method validation gates but did not have a
single fail-closed program that consumed all paired native screening results.
`validation_admission.py` and `tools/build_validation_admission.py` now aggregate
the frozen 48-job validation screen:

```text
3 validation scenarios x 2 physics repeats x
(Q1R1, Q1R0, Q0R1, Q0R0 + 4 public baselines) = 48 episodes
```

Missing, malformed, failed and non-formal episodes are retained. Failed
episodes contribute zero N5; missing or malformed artifacts keep the screen
incomplete. The aggregate checks the frozen centre condition, paired N0--N2
identity, complete retained/loss sets, native-applied QD descriptors, strong
baseline headroom, QD/RL ablations and RL non-degradation. The method gate also
depends explicitly on benchmark usefulness. An empty-results probe over the
frozen queue hash
`d3de013df1783583f31ec9edcf233b303b13f6e6652e8c5e99389ca2657f9f5f`
correctly leaves both gates false.

This closes a software interlock, not an experimental result. At present
`strong_baseline_ids()` is empty, so validation admission must remain false
until at least one primary baseline is truly online, native-executed and
receipt-backed. Planned candidate generators are not silently promoted.

### Five-day run remains paused and the shortest valid path is frozen

1. Pass the native A-B-A camera differential probe on a clean committed tree.
2. Rerun instance-specific 32-target N1 and the `6/10/14 m x 0/15/30 deg`
   strict-3-D sensor diagnostic without changing N0.
3. Produce bounded N2 and one 32-target native N3--N5 slice.
4. Promote at least one implemented online/native primary baseline, then
   measure realised QD occupancy and paired RL non-degradation/headroom.
5. Run the frozen 48-job validation screen. Only both admitted gates may
   release the blind-test queue.

No package version, hidden seed, target count, success threshold or baseline
budget changes in this section. Package version remains exactly `0.1.0`.

### Post-audit freeze binding repair

A mutation test changed only a validation quality threshold after queue
creation. The previous aggregator had no top-level queue-to-freeze binding and
would evaluate the same jobs under the changed threshold. Generated queues now
store the canonical `freeze_sha256`; validation revalidates the freeze and
requires an exact digest match. A globally registered strong baseline also
counts only when it is present in the frozen paired comparator set. These are
fail-closed identity checks and do not alter the frozen job list or queue job
SHA-256.

The clean-run preflight then found a probe-only control-flow defect before
Isaac startup: the early return did not write its payload and `main()` indexed
the full-sweep `resolutions` field, overwriting a successful probe as a
`KeyError` failure. The probe now writes before returning and emits a dedicated
completion summary; a unit regression supplies a probe payload with no
resolution rows and requires exit code zero.

### Native A-B-A result

At clean pushed commit `8c0c7764175d5aa4f9b833a4749849a42d5df6d0`, the
project IsaacLab interpreter ran the bounded probe against geometry scan
`0b0288541b61f552845f99f2743a3206fdef0df88d0e2fff70b3f5f9582a1c01d` and
the frozen 32-target manifest `01d390faefcc09d1c98018bf805186c35ed16d0113d864a4cce4d311953e0cec`.
Artifact `debug/native_runs/n1/camera_pose_aba_8c0c776.json` has SHA-256
`71d19af84c3e8f687a66cecf3191603f11be55e42651db21d16a2cf4a71030ce`.

The single evaluator-private target produced target-instance pixels `31, 0,
31` for `A1 -> B -> A2`; USD closure passed, Fabric position residual was at
most `3.9e-7 m`, and semantic hashes changed at both pose transitions. This
falsifies the stale-render hypothesis for this N1 diagnostic configuration.
It does not validate the old class-wide 32-target N1 membership, N2, N3--N5,
or any method score. The next minimal test is therefore a clean,
instance-specific rerun of the same frozen 32-target N1 sweep.

### Instance-specific 32-target N1 rerun

At clean commit `15fe1ed4d51fdc412d73c3caf1efc2ecdaba5403`, the repaired
predicate was run on the same N0, scan, 60x45-degree camera, 10 m range,
15-degree pitch and `12/8/4 m` lattices. Observation artifact
`debug/native_runs/n1/n1_mixed32_instance_semantic_60x45_15fe1ed.json` has
SHA-256 `93930a06ddf64948dbcd311b3f989d1f5568668d61bb00600337d1fc652b9bcc`;
its diagnostic report has SHA-256
`00aae7b1b3b26788a2587c2d5918285bcfe4ca7dfae7275ffdf80a734c32988b`.

Rendered N1 is `21/32` at coarse, `26/32` at medium and `32/32` at fine.
All raycast candidates were rendered at every resolution. Thus target scarcity
is not the current centre-task failure, but the `8 m -> 4 m` membership delta
is six targets (`0.1875`), above the frozen `0.02` convergence tolerance. The
old class-wide result that reported medium `32/32` must not be cited: the
instance fix has a material effect. This remains explicitly non-formal, with
the independent blockers for full ViewPose coverage, yaw/pitch convergence and
surface/occlusion statistics intact.

The next test keeps N0, the sensor and the time budget fixed, but corrects the
sampling experiment itself: horizontal spacing is the nested `16/8/4 m`
lattice and vertical refinement is independently nested at `2/4/8` intervals.
The old proposed `6 m -> 4 m` comparison is retired because those horizontal
grids are not nested and 6 m spacing omitted decision-relevant interior heights.
No target, threshold, baseline or method parameter will be altered in response
to the corrected result.

## 42. 2026-07-26 nested N1 result and collision-boundary decision

The preregistered clean run completed at source revision
`956707592f4c40b0b3c547dc65f603855722ca45` using:

- geometry scan `0b028541b61f552845f99f2743a3206fdef0df88d0e2fff70b3f5f9582a1c01d`;
- scenario `01d390faefcc09d1c98018bf805186c35ed16d0113d864a4cce4d311953e0cec`;
- 32 frozen targets, `60x45` FOV, 10 m range, 15-degree down pitch and
  target-independent 45-degree yaw samples;
- nested horizontal spacing `16/8/4 m` and vertical intervals `2/4/8`.

All raycast candidates were rendered. The measured rows are:

| Resolution | Positions | Public ViewPoses | Rendered N1 | Visible witnesses |
|---|---:|---:|---:|---:|
| coarse | 142 | 1,136 | 23/32 | 39 |
| medium | 825 | 6,600 | 28/32 | 299 |
| fine | 5,026 | 40,208 | 32/32 | 1,977 |

Four targets enter N1 only at fine resolution, so the medium-to-fine symmetric
difference is `4/32 = 0.125`; the fixed `0.02` convergence Gate fails. Fine
N1 has no target-scarcity failure, but its best single observer height covers
`26/32 = 0.8125`, which fails the current strict `<2/3` effective-2-D Gate. Neither
failure is a missing-artifact issue. The observation file SHA-256 is
`1DE8489A11623DAE70BEE89AAD2EEEBC92B485235508580784B5D0C5A9A3A165` and
the evaluator report SHA-256 is
`94A2319D442B96E54299FF1DE91A648AF5EAB0262EBC4D7FA863DB5344D2A984`.
Formal validation correctly rejects the artifact for membership
non-convergence, incomplete public ViewPose coverage, absent yaw convergence,
unvalidated pitch arms, and missing rendered surface/occlusion statistics.

The run also makes the collision boundary unavoidable. Its coarse ray filter
uses 13 conservative AABB proxies, so it cannot establish native City-Lite
collision. The proxy-free commit `9567075` audit hit all four `rubble_edge`
domains but none of nine imported `facade` domains using only centre-axis rays.
Before changing N0 or starting N2, the audit is expanded once to 5x5 local
horizontal cross-sections in both directions plus a 4 m whole-flight-volume
scan. It records source collision ancestry and real hit prims.

The decision is fail-closed and limited to the pre-run freeze:

1. If facade cross-sections produce within-domain native hits, keep the exact
   N0 and run the next nested `8/4/2 m`, `4/8/16` position diagnostic.
2. If facade source/ancestor collision is absent and dense probes remain empty,
   repair the actual mesh collision or exclude those domains, regenerate and
   freeze the scenario once, then rerun N1. AABB proxies cannot be promoted.
3. Do not rerun the completed `16/8/4 m` experiment or change its recorded
   result. The former 0.80 diagnostic was superseded before formal admission by
   the shared strict `<2/3` Gate. Do not change that Gate during execution,
   train QD/RL, or expand the experiment matrix.

The manifest currently contains 12 facade and 20 rubble-edge targets across
four equal altitude bands. Roof, alley and entrance structure types are not
represented in this provisional native manifest; that limitation remains a
benchmark-richness blocker rather than something to hide with random noise.

## 43. 2026-07-26 confirmed facade-collision root cause and repair

The preregistered proxy-free audit completed on clean commit `0993f39`:

- 13 domains, 100 local cross-section rays per domain, no AABB proxies;
- 288 whole-flight-volume rays at 4 m spacing;
- nine facade domains: zero collision-enabled source/ancestor paths, zero
  local hits, zero whole-flight hits;
- four rubble controls: one collision-enabled source path each, 100/100 local
  hits each, and 8--14 whole-flight hits each;
- the scene-query-enabled composition still contains 4,811 other collision
  prims, so the result is not a disabled-PhysX failure.

This eliminates centre-ray aliasing and confirms the imported facade support
geometry itself lacked collision. Artifact file SHA-256 is
`B60E8ED60B27E2FE40CA64F98A895887BA918B3505F30130A59F29D1ED56C813`;
internal SHA-256 is
`f764460bc435e5b0035fdead32a8fe4155cf6bde6028003b4cd7c2ff51d06f2c`.

Deleting all facades would leave only four rubble domains and worsen the scene
richness/QD risk. Instead, the public SAR overlay now freezes the exact nine
existing visible Cube/Mesh paths. Composition applies static collision to
those real prims; Mesh collision uses the existing triangle geometry and never
spawns a surrogate AABB. Override paths must be unique and remain inside the
public static support roots.

This intentionally changes the adapter contract hash to
`fe4b7dd1f7f4359740e964b6100489309b80ee2b5cac7ae7cc573d530d6d1a35`
and scene-content hash to
`ad16a181402dc3fc57488d5e51d5802b625a97b4415dd54bf52178c4ff5e84ed`.
All pre-repair scans, manifests, N1 diagnostics and queues must fail their old
content binding. No package, schema, adapter-version, tool-version or
representation-version string changes.

The locked next sequence is:

1. Commit the collision override and run the same proxy-free audit on the clean
   commit. Require all nine facade paths to show enabled ancestry and actual
   within-domain PhysX hits; otherwise repair the specific failing prims.
2. Regenerate one clean native geometry scan and rerun the 32-target capacity
   gate. Freeze the replacement scenario once.
3. Run `8/4/2 m`, `4/8/16` N1 position convergence on that scenario, then the
   already planned yaw/pitch/range three-dimensionality checks.
4. Only admitted N1 proceeds to bounded N2, one 32-target N3--N5 native slice,
   realised QD/RL validation and the frozen experiment queue.

### Clean native verification result

Step 1 passed at clean commit `f27e402`, with one sampling correction recorded
rather than hidden. The initial 5x5 post-repair audit covered 9/13 domains: all
paths had enabled collision ancestry, but four sparse triangle meshes fell
between the coarse cross-sections. The preregistered denser 21x21 audit then
covered 13/13. Facade Mesh domains produced 138--302 within-AABB hits, facade
Cubes 1,758--1,764, and every rubble control 1,764. This proves actual PhysX
query support on the selected geometry; it does not prove dynamic CF2X contact
or formal scene admission.

The clean artifact file SHA-256 is
`A44862954B2A42F0B3961172CB2E5DB617C6AB9285EF77E33934D5D180496FE2`;
internal SHA-256 is
`fddfdafdd91219e9baac3db87d383fe8793311e58e6a434e500cf32c7e9ce859`.
The audit default is fixed at 21 divisions to avoid deterministic false
negatives on sparse facades. The next action is now Step 2: regenerate the
geometry scan under scene hash `ad16a181...`, rerun target capacity, and freeze
one replacement 32-target scenario. The old scenario is never rewritten.

## 44. 2026-07-26 N1 proxy-boundary and witness-sampling repair

The N1 diagnostic tool was audited after the clean native collision repair.
Two implementation defects would have invalidated the next convergence run:
the tool always inserted diagnostic AABB proxies even though native City-Lite
colliders were now available, and bounded rendering used only the first
candidate witnesses for each target. The latter is order-dependent and can
miss valid poses systematically.

The repair keeps schema, package version, and representation versions
unchanged. `--diagnostic-aabb-proxies` is now an explicit opt-in for legacy
diagnostics; the default raycast uses the native scene colliders and records
`native_collider_raycast=true`. Bounded witness rendering now uses a
deterministic endpoint-inclusive span over the complete candidate list, so a
bounded run cannot silently privilege one lattice corner. The artifact claim
boundary is derived from the actual flag rather than hard-coded.

Focused N1 tests (25), full pytest, Ruff, repository checker (69 Python files),
build, and `git diff --check` all pass. No N1 artifact from the earlier AABB
proxy run is promoted or rewritten. The next falsifiable experiment is a
clean-revision native N1 run with `--max-render-checks 2048` and without
`--diagnostic-aabb-proxies`; acceptance still requires native collider evidence,
complete fine rendering, nested retained/loss sets, convergence, and no
effective-2-D collapse. Until those gates pass, N1 remains diagnostic and no
N2, training, ranking, or paper claim is admitted.

## 45. 2026-07-26 native N1 render-budget failure and batch execution

The first clean-revision native run used the unchanged frozen scene, manifest,
`8/4/2 m` nested position grid, `4/8/16` vertical intervals, and
`--max-render-checks 2048`. Isaac completed coarse and medium but terminated in
the fine render loop with exit code 1 and no Python exception or failure
artifact. The Kit log contains no geometry or binding error; the failure is
therefore recorded as an unstable single-process native rendering budget, not
as a benchmark or target-recall result. The incomplete path is never promoted.

The controlled native run at the same commit and geometry with
`--max-render-checks 256` completed all three resolutions. Artifact SHA-256 is
`4DE6AF9233A68EFD299FDEF5267FD2BF6276EB9F384F9B4F0464855E5D4F569D`; the
diagnostic report SHA-256 is
`DFA2FB67677C2D3715A8E8B65521A158CCD65F46316E79FB4FF3FA6F8B5127B2`.
It proves `native_collider_raycast=true`, `diagnostic_aabb_proxy_raycast=false`,
32/32 fine target IDs with at least one rendered depth/semantic witness, and
medium-to-fine target membership difference `0/32`. It remains non-formal:
fine has 21,723 raycast candidates but 13,578 unrendered candidates, and the
report correctly lists five admission blockers.

To preserve complete evidence without changing the experiment, the tool now
supports private manifest target batches. Each batch carries the same scenario,
scan, source, camera, lattice and seed identity. `tools/merge_native_n1_batches.py`
strictly requires disjoint contiguous batches covering every target and every
resolution, then emits one merged diagnostic. It rejects missing or overlapping
batches rather than silently treating a partial run as complete. The next
execution is four 8-target native batches at render budget 2048, followed by
the strict merge and the existing evaluator. The merged artifact is still
non-formal until yaw/pitch/full-ViewPose/occlusion gates are independently met.

## 46. 2026-07-26 N1 render payload reduction

The first target-batched 2048 run also terminated in the fine loop before an
artifact was written. The N1 evaluator consumes only rendered depth and
instance semantic data; RGB was being rendered for every witness even though
it is used only by the separate pose-differential probe. The normal N1 camera
contract now requests only `distance_to_image_plane` and
`semantic_segmentation`; RGB remains enabled for the explicit probe path. This
does not change FOV, raycasts, camera pose, target geometry, or confirmation
rules, and keeps the package/schema versions unchanged. The next run repeats
the exact frozen N1 configuration after this resource-only correction.

## 47. 2026-07-26 strict-3-D Gate and adverse-visibility integration

The provisional `0.80` effective-2-D threshold was too permissive: it allowed
one camera height to explain up to four fifths of rendered N1. Before any
formal scenario admission, the sole shared code constant was frozen as strict
`best_single_height_N1 / all_height_N1 < 2/3`. Equality fails. This guarantees
that at least one third of theoretically visible targets require another
camera height, but it is still only a geometry diagnostic. Formal evidence must
also include a fixed-height versus free-3-D N5 counterfactual; smoke cannot be
used to make a geometrically 2-D scenario appear difficult.

Adverse visibility is now a separate Episode factor, not a Scenario or target
factor. `clear`, `haze`, and `smoke` preserve the same `scenario_hash`, N0 IDs,
target positions and route, while changing the `episode_hash` and RGB evidence.
The deterministic forward model uses the rendered depth of every pixel and
`I = J t + A(1-t)`, `t = exp(-beta * depth)`. Haze and smoke declare 60 m and
30 m distances respectively at two-percent transmission. These are explicit
simulation profiles, not claims about a universal real atmosphere and not
random target deletion.

N4 remains measured frustum entry. In haze/smoke, N5 now fails closed without
attenuated RGB, and semantic/depth truth cannot confirm a target whose local
RGB contrast is below the Episode threshold. Instance semantic mappings must
cover exactly the evaluated targets, use disjoint IDs, and remain subsets of
the global search-target label set. This prevents target A from receiving
credit for target B's pixels. RGB hashes commit to image dimensions as well as
pixel bytes.

The normal full N1 sweep remains depth/instance-semantic only to avoid restoring
the render-memory failure. Its explicit A-B-A camera probe now additionally
records same-pose `clear/haze/smoke` source and attenuated RGB, depth-dependent
transmission, local target contrast, threshold decision and hashes. The native
pilot must pass before one non-clear profile and contrast threshold are frozen
into the paired validation matrix. Until that artifact exists, the atmospheric
implementation is CPU-verified but not native evidence.

Focused verification passed 125 tests covering atmosphere, perception,
receipts, the funnel, native N1, strict-3-D richness, contract hashes and CLI.
All 269 tests, whole-tree Ruff, the 73-file repository checker, isolated build,
editable dev install and `git diff --check` then passed. The package and all
existing schema strings remain `0.1.0`/unchanged. The next
minimal experiment is the clean-revision A-B-A native pilot on the existing
32-target manifest; only after inspecting its monotonic contrast and image
hashes may the visibility arm be frozen.

The first clean native probe at `b1704b0` failed after camera initialization
and wrote a fail-closed artifact. The error was local to the new probe: it
attempted NumPy conversion on the CUDA RGB tensor without first copying it to
host memory. Depth and semantic already used the correct boundary. The repair
adds one tested RGB image adapter that performs `detach().cpu().numpy()`,
unwraps the singleton camera dimension, removes alpha, and rejects non-integer
or out-of-range channels. This failure contains no visibility result and does
not justify changing the scenario, target, sensor, or atmospheric parameters.

After the CUDA transfer repair, the two-target batch wrote an artifact but its
A1/B/A2 instance-pixel counts were `0/0/0`; the machine evaluation was false.
The target-specific semantic ID set was empty even though USD/Fabric pose
closure passed, so its RGB hashes and transmission values cannot calibrate N5.
The probe had selected a candidate using raycast alone and did not reject the
absent rendered target. It now keeps one deterministic ray-clear candidate per
target, tries them in score/ID order, and writes a completed probe only after
rendered A-B-A closure passes. Otherwise it fails instead of promoting an empty
target image. The next clean run uses all targets in the same 32-target
manifest; it does not change N0 or rerun the N1 sweep.

The first full-manifest probe at clean `e0bbccd` passed rendered A-B-A closure
on its first screened target with instance pixels `33/0/33`. Artifact SHA-256
is `A01AADD0E04E93CF4CCBF63FEC18833981F9A7A322FA3D17116994BE0910A1DC`.
At the same approximately 5 m pose, local target RGB contrast fell from
`0.3944/0.3444` in clear to `0.2242/0.1900` in haze and `0.0558/0.0317` in
smoke for A1/A2. The order was monotonic and all profile hashes differed, so
the native visual degradation is real. However, smoke crossed the provisional
0.05 threshold between two renders of the same pose. Therefore neither 0.05
nor the main visual condition is frozen from this two-frame result. The probe
now adds eight consecutive same-pose frames and reports per-profile contrast
ranges plus frame and three-frame-window pass rates at 0.02/0.05/0.10.

The clean eight-frame rerun at `cd09906` used the unchanged scenario hash
`26fef09b88d9e6071fcc9a26994ae7b7dc78e5115110375c594e4322114ae6fb`
and all 32 frozen targets. Its A-B-A pixels were again `33/0/33`; all 8/8
stability frames retained 33 instance pixels and all 8/8 preserved strict
`clear > haze > smoke`. At approximately 5 m, clear contrast was
`0.3506..0.4039`, haze was `0.1949..0.2303`, and smoke was
`0.0354..0.0602`. Clear and haze passed all six rolling three-frame windows at
0.10, while smoke passed 6/6 at 0.02, 2/6 at 0.05, and 0/6 at 0.10. Artifact
SHA-256 is
`1B04AEECA0112C5463DE3A6C9253B5BF1C170BBED8EFC8093BBE1CCBA2E7FEEB`.

This closes the native implementation question: the adverse-visibility model
changes real camera evidence without changing N0, target IDs, pose, or route.
It does not yet freeze the paper condition. One target at one near distance
cannot establish task headroom. The next and final calibration before the
paired matrix is a validation-only sample across multiple target structures
and near/mid/far distances. The preregistered decision is: clear must remain a
stable positive control; the main non-clear arm must produce nonzero but
material N5 loss; smoke may remain a severe stress arm if its three-frame
confirmation is near zero at mid/far range. No threshold is selected to favor
Q1R1 or weaken a baseline.

### 2026-07-26 visual-limited formal-matrix correction

The previous freeze exposed `clear/haze/smoke` in EpisodeSpec but left the
formal queue centred on clear and retained time to 80% N2 as a primary metric.
That did not execute the requested visual-limited research question. The centre
is now haze, clear is a paired positive control, and smoke is a severe stress
arm. All profiles reuse identical N0, target IDs, route, camera geometry and
physics seed. A non-clear job remains pending until
`gate:native-visual-limited-calibration` is true.

The calibration is preregistered before the multi-target run: at least four
targets in each of 3--6, 6--10 and 10--14 m; three-frame confirmation; clear
N5/N4 >= 0.70, haze in 0.20--0.65, and smoke <= 0.35. Validation's strongest
baseline must also remain in 0.40--0.60 N5/N2, so neither four-of-thirty-two nor
two-thirds saturation is admitted. These gates select an informative benchmark,
not a favourable method result; Q1R1 still has to beat all comparators without
changing the task after validation.

The primary timing endpoints are N5/N2 time-curve area and time to 50% N2.
Time to 80% N2 is clear-only and adverse-profile non-attainment is right-censored.
The regenerated queue has 534 jobs (train 60, validation 294, test 180), freeze
SHA-256 `3a22f5bc41b0a6bd9092435ee080e20db28b69b3767c7cda9146294012d3f9f5`,
and queue SHA-256
`67808f9ec49789a645f28bbac026944e4078f92ec8cb97976980caf47fe3b14e`.
The package version remains exactly `0.1.0`. The next falsifiable experiment is
the native multi-target, multi-distance paired visual pilot; no haze/smoke
method job is admitted before it passes.

### 2026-07-27 terminal validity re-audit

The formal queue was not started. A tracked, command-backed audit is now in
[`TERMINAL_VALIDITY_AUDIT_2026-07-27.md`](TERMINAL_VALIDITY_AUDIT_2026-07-27.md).
It confirms that the main terminal blockers still exist: no project-owned
native batch backend; result ingestion accepts mismatched identities and
marker-only evidence; non-zero backend exits can be recorded as success; queue
and admissions are not bound to the freeze; the blind seal is resettable; N2,
native baselines, realised QD, and native double-episode RL evidence are absent.
The audit also confirms a missing-backend path that leaves a job in `running`,
and incomplete failure records are accepted. Native N1 remains `formal=false`
with a one-height fraction of `26/32`, the visual pilot is still one near
target, and the native manifest is inconsistent with the CPU freeze (occupancy
floor, structure coverage, and catalogue/scene hashes).

Reproduction commands used the frozen IsaacLab Python and are recorded in the
tracked audit and ignored detailed debug ledger. CPU tests/build passing does
not unlock the queue. No package/schema/version string, freeze, queue, or
native artifact was changed in this audit.
