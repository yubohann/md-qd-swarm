# 强科研方案执行计划

- 制定日期：2026-07-27
- 计划基线：`main@385695499e6a6bd0e3e761c95a9c33844e8f98d7`
- 终局有效性证据来源：`main@be9d936` 生成的审计，不把该旧 hash 冒充当前 HEAD
- 包、schema、adapter、representation 和工具版本字符串：保持原值，包括包版本 `0.1.0`
- 当前状态：正式实验尚未启动；本文件只重新排序和收紧正式运行前的科研 Gate，不修改
  `examples/five_day_experiment_freeze.json`、既有 queue 或任何实验 artifact

本计划建立在以下文档之上，不替代其历史证据：

- [活实施计划](LIVING_IMPLEMENTATION_PLAN.md)：当前代码、Gate 和失败账本的唯一实时状态页；
- [五天冻结执行计划](FIVE_DAY_FROZEN_EXECUTION_PLAN.md)：批处理、错误处理和原矩阵设计；
- [实验执行政策](EXPERIMENT_EXECUTION_POLICY.md)：不机械重跑、只隔离受影响结果和版本冻结；
- [终局有效性审计](TERMINAL_VALIDITY_AUDIT_2026-07-27.md)：当前不得启动正式队列的直接证据；
- [强科研价值总结](STRONG_RESEARCH_VALUE_SYNTHESIS_2026-07-27.md)：论文科学问题、假设和声明边界。

## 1. 一句话论文主张

> 在带误差的遥感粗先验、视觉与通信受限的三维灾后搜寻中，多无人机的规划多样性会在真实执行中系统性坍缩；使用执行后的 realised descriptor 重建协作 QD 档案，并由受约束在线 RL 根据当前上下文选择联合路线，可在同等预算下提高目标确认效率和扰动适应性。

这是一条需要被实验推翻或支持的主张，不是当前已经成立的结果。它包含一个现象、一个机制
和一个结果：

1. 现象：planned diversity 经过 controller、guard、动力学、通信和视觉确认后发生坍缩；
2. 机制：archive 以真实执行行为而不是规划意图为准，并用 receipt 在线更新；
3. 结果：在 matched-compute 条件下，确认效率和上下文变化后的适应性能提高。

卫星/GIS、烟雾、通信和故障是检验适应性的上下文因素，不是四条互不相干的新创新点。
N0-N5 是用于定位损失和防止错误归因的测量链，不冒充算法创新。

## 2. 为什么不是推倒重来

最近两天主要完成的是实验基础层和致命反例审计，而不是已经跑完的方法排名。新主张仍依赖
同一 City-Lite、同一目标生成合同、同一相机/碰撞/烟雾实现、同一 ActionToken/receipt 和
同一 N0-N5 漏斗。需要重构的是 QD archive 的证据来源、RL 的真实序列作用和实验排序，
不是重写整个 benchmark。

复用遵循三条原则：

1. 已成功且其输出仍能回答新问题的证据直接采用，不因缺少可选日志重跑；
2. `formal=false`、CPU-only 或 planned-only 结果保留为诊断和回归输入，不升级为论文数据；
3. 只有输入身份、主要终点或原生证据被证明损坏时，才重跑受影响的最小层或 episode。

## 3. 最近两天测试如何复用

### 3.1 可直接复用的代码、合同和测试

| 最近两天完成项 | 新方案中的用途 | 是否重跑 |
| --- | --- | --- |
| ScenarioSpec/EpisodeSpec/MethodSpec 分离，N0 与 fleet/sensor/method 解耦 | 保证 prior、烟雾、通信、fleet 和方法变化时使用同一隐藏题目 | CPU 回归直接复用；原生跨条件只补一次 |
| public/private projection、target-ID-free RouteCandidate | 证明方法没有读取目标坐标、数量、N2 或 witness map | 直接复用；在多进程 backend 中补 canary |
| City-Lite adapter、asset hash、选择性 composition 和材质/碰撞闭包审计 | 统一 native scene identity，生成 oracle-map 和 coarse-prior | 已通过子项不重跑；只补完整 closure |
| 原生 facade PhysX collider 修复与碰撞探针 | N2、N3 admission、safety shield 和 realised descriptor 的物理基础 | 修复后的 clean evidence 复用 |
| 连续三维目标生成、结构支撑、硬核分散/聚簇、容量失败 | 生成独立于方法的训练/验证/测试 manifest | 代码与回归复用；正式 N0 从统一 native catalogue 重生一次 |
| N1 嵌套位置采样、yaw/pitch/FOV、raycast 与 rendered depth/semantic 工具 | 严格三维性、FOV 和遮挡的 E0 Gate | 工具复用；旧非嵌套和 partial artifact 不复用为结果 |
| clear/haze/smoke 深度相关衰减和 A-B-A 原生探针 | 构造可控视觉上下文并证明观测改变而 N0 不变 | 实现复用；补多目标、多距离校准 |
| semantic+depth+连续帧确认、去重和 perception receipt 核心 | N5、误报、确认延迟和 RL 奖励来源 | CPU 核心复用；接入 native frame |
| ActionProposal/ActionToken/ActionReceipt 生命周期和 retained/loss set 合同 | planned/applied 绑定、失败仍有证据、RL transition 不可伪造 | 直接复用；backend 补全链 hash |
| QD context cell、representation version、receipt replay 防护 | realised archive 的数据结构和重评估机制 | 直接扩展，不重写基础对象 |
| planned/realised descriptor 接口和 QD richness Gate | E1 planned-to-realised 坍缩实验 | 直接复用接口，改由 native applied pose 填值 |
| 路线非平移/旋转/镜像检查、协作准入和通信接触语义 | H4 协作真实性与 fleet scaling | 直接复用；补 native packet/trajectory |
| 1/2/4/8 bounded N2 incumbent 与 resolved/unresolved 回归 | N2 嵌套性和任务负载校准 | CPU 回归复用；native N2 仍要实现 |
| freeze、queue、failure ledger、原子落盘和断点续跑框架 | 五天内高吞吐、只重跑受影响任务 | 框架复用；修复身份链后重新生成最终 freeze |

### 3.2 只作诊断，不能写成论文结果

以下结果有价值，因为它们已经排除了错误方向；但不能被换个标题后当成新方案证据：

- 所有 `formal=false` 的 N1、N2、QD 和 native artifact；
- CPU QD 的 4--10 个 cell、8 机 6 个 cell 和 planned archive occupancy；
- 单个近距离目标的烟雾对比度 A-B-A 结果；
- 旧 `26/32` 单高度 N1：它证明当前任务存在有效二维风险，不是严格三维通过证据；
- 旧 30 个独立训练 pair：它们没有累计 checkpoint lineage；
- planned-candidate-generator-only 的四个基线；
- 当前 534-job queue：它证明矩阵生成和去重逻辑，不证明 job 可由项目自有 backend 执行；
- 旧外部 runner、`E:\rivermark-runs` 和其他项目的 marker-only evidence；
- `research.md` 中 F1--F6、旧 actor、旧 route-conditioned target pipeline 和历史 patch 数字。

这些诊断的复用方式是作为反例、回归 fixture、资源计时上界或失败账本输入，不进入主表。

### 3.3 必须新增或补齐的部分

| 新增项 | 为什么不能由旧测试替代 | 完成标志 |
| --- | --- | --- |
| 项目自有 persistent native batch backend | 当前 checkout 无法产生正式 N3-N5 | 单次加载、连续 reset，非零退出 fail closed |
| 结果全链身份和不可重置 blind seal | 当前 validator 可采用伪造/错配结果 | request/scenario/episode/method/token/frame/receipt/freeze 全绑定 |
| 统一 native N0 和完整 SAR 结构域 | CPU/native catalogue、高度和结构不一致 | 同一 hash 下合法目标、容量、结构和 collider 收敛 |
| formal 严格三维 N1 与 bounded native N2 | 当前分母和三维性都不成立 | 多分辨率、yaw/pitch、render、gap/certificate 通过 |
| 在线局部 belief 和短时域联合候选池 | 静态完整路线库不能支持粗先验和地图误差 | 方法只读公开 belief，可滚动生成 target-free 候选 |
| native planned-to-realised 配对数据 | CPU/planned cell 不能证明执行多样性 | 每个候选同时保存 `d_plan`、`d_real` 和 drift |
| realised cooperative archive | 当前 archive 尚无正式 native realised entry | entry 绑定 applied trajectory、packet、guard、N4/N5 receipt |
| 候选级 masked constrained actor-critic | 线性 TD selector 只适合作为 R-light 基线 | policy distribution、critic、mask、transition 和 checkpoint lineage 完整 |
| native 强基线 | planned 基线不能公平比较 | 统一 RouteCandidate ABI、预算和原生执行链 |
| 粗遥感先验及误差消融 | 当前默认是完整几何公开 | no-prior/coarse-prior/oracle-map 三档，同 N0 配对 |

## 4. 新方案保留和退休的边界

### 4.1 保留

- City-Lite SAR、CF2X 低层控制、相机、深度、语义、碰撞和通信执行层；
- 1/2/4/8 机，8/16/24/32/48/64 目标候选范围；
- N0-N5、四臂 `Q1R1/Q1R0/Q0R1/Q0R0` 和 evaluator-private bounded oracle；
- clear/haze/smoke，full/delayed/limited communication，故障注入；
- `ScenarioSpec -> EpisodeSpec -> MethodSpec -> token -> receipt` 的不可变身份链；
- 训练使用 persistent worker、正式测试使用干净进程或可验证 snapshot。

### 4.2 退休或降级

- 线性 contextual value/TD selector 降为 `R-light` 基线，不作为主 RL；
- 预先建立的全局绝对坐标路线库降为 oracle-map 轨道工具；主方法使用在线短时域候选池；
- intended descriptor 只用于测量 drift，不能填入正式 archive；
- 完整地图默认输入改为 `oracle-map` 上界；主条件是带误差 `coarse-prior`；
- 旧 534-job 矩阵不直接运行。它保留为矩阵去重模板，E0-E3 通过后生成一次新的内容哈希
  和落盘时间，不改包或 schema 版本，不覆盖旧 freeze；
- F1--F6 的可借鉴思想仅限分层难度、失败分解和公平预算；任何路线决定目标、真值奖励、
  绝对坐标记忆和旧结果继承全部禁止恢复。

## 5. 科学假设和停止决策

### H1：规划多样性在原生执行后坍缩

同一公开 context、候选数和规划预算下，planned archive 的 effective cells、entropy 和路线
差异经过控制、安全、动力学、通信与视觉确认后显著下降。

- 支持：跨 seed 的 `d_plan -> d_real` drift、cell retention、Jaccard、entropy 和 N4/N5
  行为差异稳定存在；
- 拒绝：planned/realised 基本一致，或差异只由一次失败 seed 造成；
- 决策：H1 被拒绝就停止“realised-QD 修复坍缩”主张，不用增加噪声制造现象。

### H2：realised archive 比 intended archive 更有效

匹配候选数、规划时间、物理 rollout 和感知预算后，realised-QD 在上下文变化后比 random、
top-k 和 intended-QD 获得更高 `N5/N2` 时间曲线面积或更低 adaptation regret。

- 拒绝：与 matched-compute random/intended-QD 没有稳定差异；
- 决策：H2 被拒绝则论文降为 benchmark/现象研究，QD 不作为主算法贡献。

### H3：在线 RL 真正改变下一动作

短时域 step 1 的 receipt 改变 step 2 的 policy distribution、候选索引、ActionToken、applied
route 和 realised descriptor，并在 held-out context 中带来收益。

- 拒绝：只改变 value/权重，不改变实际动作，或静态 selector/R-light 达到同样结果；
- 决策：H3 被拒绝就删除 online RL 主张，保留 realised-QD + 静态受约束选择。

### H4：多机收益来自协作

在 fixed-task 和 fixed-workload 两种尺度下，联合候选降低重复覆盖，形成高度、结构、region、
relay 和时序互补，并能在故障后重新分配。

- 拒绝：轨迹刚体对齐后高度相似，或收益完全由更多总飞行时间解释；
- 决策：报告边际收益和饱和点，不强迫 1/2/4/8 机绝对指标单调上升。

### H5：策略没有记忆 City-Lite 坐标

策略使用局部 belief、候选集合和相对特征，在 held-out sector/overlay、起点、目标分布、先验
误差、可见度和通信组合上仍能选择合理联合候选。

- 拒绝：只换 target seed 有效，换结构拓扑或 prior corruption 后崩溃；
- 决策：如果五天内不能形成第二个真实 geometry/overlay hash，最终声明严格限制为
  City-Lite 内程序生成任务泛化，不声称任意陌生灾区。

## 6. 主方法的最终结构

### 6.1 公开输入

每个滚动时域只允许读取：

- RGB-D、IMU、自身和匿名邻机状态；
- 局部 occupancy/ESDF、frontier、已覆盖区域和匿名 detector track belief；
- 遥感/GIS 粗先验及其置信度、时间戳和陈旧度；
- 通信图、带宽、延迟、丢包和共享地图 staleness；
- 存活 fleet mask、剩余时间、能量、安全和返航预算。

方法禁止读取目标数量、目标坐标、target ID、private manifest、N2、witness map、oracle route
和 evaluator retained/loss set。

### 6.2 在线短时域候选池

每个决策步执行：

1. 用公开传感器和消息增量更新局部 belief；
2. 在 frontier、立面、屋顶、入口、瓦砾边缘、未确认 track 和 relay 区域周围生成 ViewPose；
3. 组合固定上限 `K=32` 的完整联合多机 waypoint-heading-role-communication candidates；
4. 用局部碰撞、时间、能量、通信、guard 和返航条件生成 action mask；
5. 保存候选生成时间、候选 provenance、几何 digest 和 `d_plan`；
6. 执行一个短 horizon，保存 receipt，再更新 belief、archive 和 selector。

候选是完整联合动作，不允许每架无人机独立选择后再取并集。候选不得是单模板平移、旋转、
镜像或倒序复制。

### 6.3 Realised cooperative QD

正式 descriptor 由原生执行后数据计算，至少包含：

- applied camera pose 的三维空间、垂直和朝向覆盖；
- 结构/frontier/region 工作分配与角色互补；
- 重复覆盖；
- 实际通信连通、relay、rendezvous 和 packet 负载；
- guard、碰撞风险、能量、超时和返航；
- N4 机会和脱敏的增量 N5 确认。

每个 entry 保存 `d_plan`、`d_real`、quality、constraint vector、context cell、representation
version、父代、候选 digest、token、receipt 和重评估状态。representation 改变后旧 entry 必须
重评估，不允许继承旧 fitness。

### 6.4 候选级受约束 RL

主 RL 采用小型、离散候选级 masked actor-critic；不直接输出电机命令：

- set/attention encoder 编码可变数候选和 fleet token；
- actor 输出合法联合候选上的概率分布；
- central critic 只读公共 belief 和候选特征；
- constraint critics 或 Lagrangian 处理碰撞、能量、通信、超时和返航；
- action mask 是硬安全边界，RL 不得学习绕开；
- 每个短时域产生非终止 transition，形成真正序列决策；
- 1/2/4/8 机共享 backbone，使用 agent/fleet mask；只有验证出现明确负迁移才加小 head。

奖励来自绑定的原生 receipt：

`增量确认 - 时间 - 能量 - 碰撞 - guard - 重复覆盖 - 通信 - 误报 - 超时 - 返航失败`

N2 只供 evaluator 归一化，不能进入方法 observation 或在线奖励。奖励权重只在 train/validation
选择，blind test 不调参。旧线性 selector 保留为 R-light，提供“神经 RL 是否真的必要”的基线。

## 7. 遥感粗先验的应用定位

厘米级遥感或航空影像在理想采集条件下可以存在，但分辨率不等于灾后实时三维碰撞真值。
视角遮挡、烟尘、夜间、灾后结构变化、正射/高程误差、坐标配准、处理和下传延迟仍会导致
地图不完整或陈旧。因此本项目使用遥感作为有置信度的粗先验，而不是给算法完整答案。

三个配对轨道为：

| 轨道 | 方法可见内容 | 论文作用 |
| --- | --- | --- |
| `no-prior` | 搜索边界、起点和基本飞行规则 | 陌生环境压力条件 |
| `coarse-prior` | 建筑轮廓、粗高度、道路/开阔区、风险热图及置信度 | 主应用条件 |
| `oracle-map` | 完整 City-Lite 三维静态几何 | 特权上界，不作为主方法默认输入 |

每份 coarse-prior 必须记录 GSD、CE90/配准误差、采集时间、数据年龄、覆盖率、modality、
高度误差、漏检率、虚假结构率和来源 hash。用同一 native scene 自动退化出粗先验时，固定
以下独立扰动：平移/旋转配准误差、轮廓简化、高度噪声、漏建筑、虚假障碍、遗漏瓦砾和
陈旧区域。改变 prior 只能改变 Episode 公开输入，不能改变 N0、target ID 或 evaluator 真值。

## 8. 数据集和防过拟合设计

### 8.1 场景单元

一个 `ScenarioSpec` 由 geometry/overlay hash、目标 manifest、结构分布和 split 组成。一个
`EpisodeSpec` 再加入起点、physics seed、fleet、prior、视觉、通信、故障和预算。方法 arm
只改变 `MethodSpec`。

目标分布覆盖：

- dispersed/mixed/clustered；
- low-heavy/balanced-3d/high-access；
- 瓦砾边缘、入口、狭窄街道、屋顶、立面/高层平台和临时救援点；
- 8/16/24/32/48/64 目标候选规模；
- 不同起点、结构 distractor、先验误差、视觉、通信和故障。

使用最近邻距离、区域熵、高度熵、结构熵、Ripley K/配对相关和局部 occupancy 拒绝近重复
manifest。目标数量属于私有真值，不进入策略输入。

### 8.2 划分

旧 5 train/3 validation/5 test 可保留为链路与队列 smoke，但不足以支持强泛化主张。新方案
在正式训练前一次性生成并冻结：

- train：至少 64 个程序生成 ScenarioSpec，每个随机采样起点、prior、视觉、通信和 fleet；
- validation：16 个隔离 ScenarioSpec，用于 checkpoint、奖励权重、候选预算和 Gate；
- blind test：16 个隔离 ScenarioSpec，每个 2 个配对 physics repeat；
- geometry split：至少按 City-Lite sector/结构 overlay 隔离；若能在 E0 中冻结第二个独立
  geometry hash，则完整保留为 test-only，不参与任何调参。

64/16/16 是最小 bank，不等于每个因素都做完整笛卡尔积。训练使用分层抽样和 curriculum，
validation/test 使用预注册 block。split 按 geometry/overlay/structure/start/target/prior
联合分组，不能只按 target seed 随机切分。

### 8.3 模型数量

主方法训练一个共享 backbone，覆盖 1/2/4/8 机和可变候选数；使用 3 个独立 policy training
seed 评估训练稳定性。目标数不作为输入，也不为每个目标数训练独立模型。只有 validation
证明 fleet 负迁移时，允许在共享 backbone 上增加 fleet-specific 小 head，且作为预注册消融。

## 9. 强基线和消融

所有 comparator 使用同一 RouteCandidate ABI、候选上限、墙钟规划预算、ActionToken、CF2X
controller、guard、Isaac physics、相机、N4/N5、时间、通信和失败规则。

### 9.1 外部/经典基线

1. independent 3-D coverage；
2. cooperative region/frontier；
3. FOV-aware allocation；
4. communication/rendezvous + safety；
5. RA-L 2026 DP-GMM probabilistic frontier 的三维受控适配；
6. evaluator-private bounded oracle，只作上界。

不故意弱化基线。每个基线都必须执行 native trajectory，而不是只生成 planned candidates。

### 9.2 机制基线

- matched-compute random portfolio；
- static top-k/ensemble；
- intended-QD；
- realised-QD；
- realised-QD + representation re-evaluation；
- R-light 线性 selector；
- RL-only；
- 完整 realised-QD + constrained RL。

### 9.3 因果四臂

| Arm | QD | RL | 回答的问题 |
| --- | --- | --- | --- |
| Q1R1 | realised-QD | online constrained RL | 完整方法 |
| Q1R0 | realised-QD | frozen/static selector | QD 的独立贡献 |
| Q0R1 | matched non-QD pool | 同结构 RL | RL 的独立贡献 |
| Q0R0 | matched non-QD pool | frozen/static selector | 共同对照 |

四臂共享 scenario、episode、候选数、规划时间、物理 rollout 和感知预算。test 每个 pair 从
同一冻结 checkpoint 开始；step/episode 1 只更新本 pair 的 step/episode 2，pair 间不传播。

## 10. 指标和统计

### 10.1 主要终点

- `N5/N2` 时间曲线面积；
- time-to-50%-N2，未达到按右删失处理；
- context change 后的 adaptation regret；
- 安全约束下每单位机时/能量的确认效率。

### 10.2 机制指标

- planned/realised effective cells、entropy、Jaccard 和 descriptor drift；
- `N3/N2`、`N4/N3`、`N5/N4`；
- 路线刚体变换相似度、垂直覆盖、结构/角色互补和重复覆盖；
- policy entropy、action distribution、critic explained variance、TD error 和 action change；
- packet load、连通率、map staleness、碰撞、guard、能量、超时和返航失败；
- makespan、边际 fleet 收益和饱和点。

### 10.3 样本和检验

一个统计样本是一整个冻结多机 episode，不把目标或无人机当独立样本。先用 4 个配对 pilot
seed 估计方差、配对相关、失败率和 effect size；主机制/四臂/强基线 block 使用 16 个 blind
ScenarioSpec x 2 physics repeats 的配对样本。3 个 policy training seed 分开报告，并对 episode
层结果做层级/随机效应分析。

报告配对差、bootstrap 95% CI、效应量、scenario/physics/policy-seed 随机效应、Holm 修正、
失败率和所有失败 episode。不能只汇总成功结果，也不能因结果不好重新选 seed。

## 11. 执行阶段和 Gate

### E0：终局有效性链

目标：让一个冻结任务从项目 checkout 产生不可伪造的原生 N0-N5。

实施顺序：

1. 实现项目自有 `--batch-json/--job-json/--result-json` persistent backend；
2. 修复非零退出仍成功、backend 缺失卡 running、空 failure record 和断点恢复；
3. 绑定 queue/freeze/request/scenario/episode/method/token/frame/receipt 全链 hash；
4. 建立不可替换 blind seal 和 checkpoint parent lineage；
5. 方法/evaluator 分进程，运行 private manifest、目标坐标和 N2 canary attack；
6. 统一 native catalogue/N0，完成结构容量、collider 和 manifest 合法性；
7. 完成严格三维 N1、bounded native N2、多距离视觉校准；
8. 跑一个 1 机和一个 8 机的 8/16 目标 native vertical slice；8 目标只验证链路。

Gate：所有 H-1--H-16 blocker 被关闭或对相关 claim 明确 fail closed；一个完整成功和一个故障
episode 都能从 hash 重算。E0 未通过时不训练、不排名、不启动正式队列。

### E1：planned-to-realised 坍缩实验

目标：先证明论文提出的问题真实存在。

设计：在相同 context 下生成多种路线族，对每个候选保存 `d_plan`，通过同一原生链执行后
保存 `d_real`；至少覆盖 2/4/8 机、32 目标、coarse-prior、haze 和 limited communication，
另用 clear/full 作配对对照。

Gate：跨 seed 的 drift、cell retention 和 realised entropy 显示稳定坍缩，且不能仅由候选
重复、controller bug 或一次碰撞解释。未通过则停止 H1/H2 主线。

### E2：realised-QD 机制实验

目标：证明更新 realised archive 比增加随机候选或静态排序更有效。

设计：random、top-k、intended-QD、realised-QD 和 re-evaluated realised-QD 完全匹配候选数、
规划时间、physical rollouts 和感知预算；先 train/validation，Gate 通过才盲测。

Gate：realised-QD 在 primary metric 或 adaptation regret 上稳定优于 matched random/top-k 和
intended-QD，同时安全失败不增加。未通过则删除 QD 方法主张。

### E3：在线 RL 因果实验

目标：证明这是真正的 RL，而不是分数变化。

实施：

1. 在可证明最优的小环境验证 action mask、策略学习和 critic；
2. 使用 persistent Isaac worker 训练 3 个 policy seed，checkpoint 跨 train scenarios 累计；
3. 在 validation 检查 entropy、TD error、explained variance、reward ablation 和 seed 稳定；
4. 运行四臂双 step/episode，保存 policy distribution、ranking、token、applied route 和
   realised descriptor 的 step-1 到 step-2 变化；
5. 与 R-light、静态 selector 和 RL-only 比较。

Gate：receipt 必须改变下一实际动作，且这种改变在 held-out context 产生稳定收益。未通过就
删除 online RL 主张，不用继续调 reward 掩盖问题。

### E4：应用上下文实验

在相同 N0/start/physics seed 下做预注册的稀疏因子 block，而不是全笛卡尔积：

- prior：no-prior/coarse-prior/oracle-map；
- visibility：clear/haze/smoke；
- communication：full/delayed/limited；
- prior corruption：配准、漏检、虚假结构、高度误差和陈旧度；
- fault：无故障、1 机故障、2 机故障、仅通信故障、可飞但不能回传。

haze 是主条件，clear 是正对照，smoke 是严重压力条件。所有 profile 复用同一 N0；不得通过
删目标、放宽 FOV 或改阈值让方法获胜。

### E5：fleet、任务负载和泛化

- fixed-task：固定 32 目标比较 1/2/4/8 机；
- fixed-workload：1/8、2/16、4/32、8/64；64 必须先通过 native 容量和 N2；
- target-count stress：16/32/48，8 只作链路 smoke；
- held-out：结构 sector/overlay、起点、target pattern、prior corruption、视觉/通信组合；
- 关键交互：fleet x communication、fleet x fault、prior x visibility。

结果应当显示合理的规模收益和边际递减，不预注册“机群越大一定单调更好”。如果 8 机因
通信、避碰和重复覆盖饱和，这本身是需要解释的科学结果。

### E6：正式盲测、统计和发布

只有 E0-E3 全通过后，才生成一次最终 freeze、queue 和 private seed commitment。正式 blind
test 只运行一次；完成主表、漏斗、scaling、坍缩图、适应曲线、失败账本、claim ladder 和
干净 clone 复现。任何未通过 Gate 的结论从摘要和标题中删除。

## 12. 剩余时间的墙钟计划

本计划按 2026-07-30 19:59 前剩余的约 88 小时组织；阶段完成即进入下一阶段，不等待
日历日结束。任何阶段超过预算时，先停止不影响主张的扩展，不能挤占 E0-E3 和最终统计。

| 时间窗 | 主任务 | 并行/批处理策略 | 退出条件 |
| --- | --- | --- | --- |
| T0--T+10h | E0 backend、身份链、失败账本、reset 污染测试 | CPU 合同与 native smoke 分开跑；一次加载场景 | native success/failure vertical slice 可审计 |
| T+10--T+24h | 统一 N0、结构容量、严格 N1、bounded N2、视觉校准 | N1 按 target batch；N2 CPU/native 并行；不重跑成功 batch | 三维、负载和感知 Gate 通过 |
| T+24--T+36h | E1 planned/realised 数据和坍缩判定 | 候选生成在 CPU，并行交给 persistent Isaac worker | H1 go/no-go 明确 |
| T+36--T+50h | E2 matched-compute、强 frontier 基线、realised archive | 共用候选和 episode identity，方法分支独立 | H2 go/no-go 明确 |
| T+50--T+66h | E3 masked actor-critic 训练、四臂双 episode | 共享 backbone、3 seed、小网络、persistent workers | H3 go/no-go 明确 |
| T+66--T+80h | E4/E5 稀疏正式 block、fleet/fault/prior | 按 block 调度，失败不阻断无关队列 | 主矩阵完成且失败入分母 |
| T+80--T+88h | 统计、图表、claim audit、clean-clone 复现和发布 | 只重算汇总，不重跑成功物理 episode | 论文表和复现包闭合 |

关键路径是 `backend -> N0/N1/N2 -> N3-N5 -> E1 -> E2 -> E3`。文献检索、文档润色、非核心
新功能和超大笛卡尔积不能占用关键路径。

## 13. 低耦合和不返工设计

实验分成不可变、只追加的层：

```text
scene/overlay hash
  -> ScenarioSpec + private N0 manifest
  -> EpisodeSpec + N1/N2 calibration
  -> candidate bundle + d_plan
  -> ActionToken + native execution receipt
  -> d_real + N0-N5 retained/loss
  -> archive/RL transition
  -> statistics and claims
```

每层只消费上一层带 hash 的输出。更改上游只使受影响的下游失效，不删除或覆盖旧文件。

运行期间处理规则：

1. 缺可选日志但主要结果和身份链完整：直接采用，不重跑；
2. 可从已落盘确定性数据重算的指标：只重算分析层，不重跑 physics；
3. 单 episode 失败：写 failure receipt，保留分母，其余 queue 继续；
4. backend/资源故障：从 checkpoint 重试受影响 job，不改变 scenario/method；
5. 只有真值泄漏、N0 漂移、token/frame/receipt 错配、主要终点损坏或 guard 失效，才暂停
   对应 block；
6. 新 bug 只追溯到首个受影响 hash，禁止“感觉不放心”就清空所有结果；
7. 版本字符串一个字符不改；新修复和新结果用落盘时间、commit、内容 hash 和 parent 关系区分。

## 14. 运行效率要求

- Isaac 使用 persistent batch worker：场景加载一次，episode 只 reset 动力学、传感器、目标层、
  通信和 RNG；每固定批次重启进程并做 reset-state hash 健康检查；
- N1 使用 target batches 和严格 merge，已完成且 hash 正确的 batch 不重复；
- 候选生成、N2、统计和图表用 CPU 并行，GPU/Isaac 只做不可替代的物理与渲染；
- 一个物理 episode 的 receipt 可服务多个预注册指标，但不能服务不同方法的虚假反事实；
- early termination 只用于已达成 N2、硬安全失败或预算耗尽，并保留完整 reason；
- 每个 job 原子落盘，state 只追加，支持机器重启后按 hash 续跑；
- 优先跑最能拒绝主张的条件：32 目标、2/4/8 机、coarse-prior、haze、limited communication；
  8 目标不承担主结果。

## 15. 正式运行前最后一次审计清单

只有以下项目全部回答“是”，才允许生成最终 queue：

- 当前 HEAD、环境、scene、overlay、catalogue、manifest、backend 和 freeze hash 全部记录；
- 包及所有历史版本字符串仍为原值；
- method/evaluator 进程隔离和 canary attack 通过；
- N0 不随 fleet/prior/visibility/communication/method 改变；
- N1 严格三维收敛，N2 有 bounded certificate/gap；
- 相机没有放大目标，墙体 depth/semantic 遮挡和 PhysX 碰撞真实；
- clear/haze/smoke 通过原生多目标、多距离校准；
- backend 非零退出、缺失、超时和失败记录全部 fail closed；
- 一个成功和一个失败 N3-N5 episode 可从 hash 重放；
- random/top-k/intended-QD/realised-QD 和强 baseline 都可执行 native comparator；
- RL 小环境、policy distribution、action change 和 checkpoint lineage 通过；
- train/validation/test 及 private seed commitment 已冻结；
- 主要终点、停止条件、失败分类和统计脚本已预注册；
- E1-E3 的 go/no-go 已作出，论文标题和 claim 与通过的 Gate 一致。

## 16. 最终交付和声明阶梯

### E0 后可以声明

- City-Lite SAR benchmark 有可重放、不可伪造的原生 N0-N5；
- 相机、遮挡、烟雾、通信、碰撞和失败证据闭环。

### E1 后可以声明

- planned diversity 是否存在跨 seed 的真实执行坍缩。

### E2 后可以声明

- realised-QD 是否在同预算下优于 intended-QD、random 和 top-k。

### E3 后可以声明

- receipt 驱动的候选级 RL 是否真正改变下一动作并产生独立收益。

### E4-E6 后可以声明

- 方法在遥感粗先验误差、视觉/通信受限、fleet 变化和故障下的适应性边界；
- QD、RL、协作和额外计算的贡献可以分别归因。

如果 H1、H2 或 H3 被拒绝，必须收缩标题和主张；禁止靠新增功能、弱化基线、改烟雾阈值、
延长时间或挑 seed 维持预设结论。强科研价值来自可证伪问题和可信证据，不来自功能数量。

## 17. 当前下一步

当前不启动旧 534-job queue。下一步严格从 E0 开始：项目自有 persistent native backend、
全链结果身份、统一 native N0、严格三维 N1、bounded N2 和一个真实 N3-N5 vertical slice。
完成后立即执行 E1，不再进行无关的大范围代码清洁或文献扩展。
