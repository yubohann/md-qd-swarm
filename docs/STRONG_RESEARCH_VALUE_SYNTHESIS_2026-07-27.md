# 强科研价值总结与论文主线（2026-07-27）

## 文档性质

- 当前代码基线：`main@be9d936`。
- 本文是研究定位、可证伪假设和证据边界总结，不是完成声明，也不解锁正式实验。
- 当前包版本保持 `0.1.0`；本文不改变场景、freeze、queue、schema 或任何实验结果。
- 已实现、CPU 合同通过、原生 Isaac 已验证、论文可以主张，是四种不同状态，全文严格区分。

## 0. 总结论

当前项目如果被表述为“City-Lite 场景 + 烟雾 + 通信 + 卫星先验 + QD + RL”，仍然更像
功能很多的产业系统，而不是一篇主线清楚的顶会论文。工程复杂度、合同数量和实验矩阵大小
本身不构成学术创新。

项目最有潜力的学术问题是：

> 在地图先验不可靠、视觉和通信条件变化的部分可观测三维多无人机搜寻中，规划阶段看似
> 多样的协作行为经过控制器、guard、物理动力学和相机确认后会发生多大程度的坍缩；能否
> 使用真实执行 receipt 在线维护真正不同且有效的协作行为，并用受约束强化学习根据当前
> context 选择下一段联合行动？

这不是把 QD 和 RL 机械连接。它研究一个可以被实验证伪的现象：

> **planned diversity 不等于 realised diversity。**

如果真实执行后行为没有坍缩，或者同计算预算的随机候选池、静态排序与本方法同样有效，
那么所提方法的核心必要性就不成立。接受这种拒绝条件，才使它成为科研问题，而不是为了
得到好看结果而搭建的系统。

推荐论文主线是：

> **Realized-Behavior Quality Diversity for Prior-Uncertain and
> Perception-Limited Multi-UAV 3-D Search**

建议中文表述为：

> **面向不可靠地图先验和视觉受限三维搜寻的真实行为质量多样性多无人机在线协作方法**

卫星/GIS 只是一种带误差的公开粗先验，不是核心创新；N0-N5 是支持可信归因的实验工具，
不是算法创新的替代品。

## 1. 为什么这个问题具有科研价值

### 1.1 现有工作留下的缺口

近两年的代表性工作分别解决了问题的一部分：

- FALCON 和 Realm 研究未知环境中的在线探索、局部建图或通信连通；
- CARIC 研究粗结构先验、三维 ViewPose、多机任务分配和 LoS 通信；
- FlightBench 研究三维飞行难度、动力学、感知和延迟评测；
- Probabilistic Frontier Prioritization 研究不同 fleet、clutter 和通信条件下的前沿优先级；
- QDAC 区分行为 descriptor、任务 quality 和受约束学习；
- RefQD 研究 representation 变化后 archive 失配与重评估。

截至当前已核验的全文和作者代码，没有一项证据表明上述工作已经同时解决：隐藏 SAR
目标、严格三维相机确认、完整联合多机行为、有限通信、真实执行后的 QD descriptor、
receipt 驱动的在线选择以及 N0-N5 因果归因。

因此，合理的新颖性不是“首次把 QD 用于无人机”或“首次把卫星与无人机结合”，而是：

1. 把 QD 的存档对象定义为完整的联合多机短时域协作行为；
2. 明确区分路线声称的 intended descriptor 与原生执行得到的 realised descriptor；
3. 使用 realised receipt 更新 archive，而不是沿用已经失真的 planned fitness；
4. 在公共 belief 和约束条件下，用真正的序列决策策略选择下一段联合行为；
5. 用 N0-N5 分离题目可见性、资源可达性、方法机会、物理兑现和感知确认。

### 1.2 可以推广的知识，而不是 City-Lite 专用技巧

论文需要输出的不只是 City-Lite 上的一个分数，而是以下可推广结论：

- 什么条件会使规划多样性在物理执行后坍缩；
- 哪些 descriptor 能预测实际搜索、通信和安全行为；
- 带误差的地图先验何时有帮助，何时反而误导路线选择；
- QD 行为组合何时优于单一最优路线或普通随机候选池；
- 在线 RL 何时能利用 receipt 改变下一动作，何时只是无效重排序；
- fleet 增加到什么程度后，通信、避碰和重复覆盖抵消新增无人机收益。

这些规律与场景的绝对坐标无关，才是学术价值所在。

## 2. 关键概念和边界

### 2.1 场景几何不等于算法知道的地图

场景几何是 evaluator 持有的灾区真实静态结构，包括建筑、墙体、道路、瓦砾、屋顶、
碰撞体、可飞域、结构语义和真实遮挡。模拟器必须知道完整几何，才能计算碰撞、N1、N2
和隐藏真值，但这不意味着方法进程可以读取完整几何。

建议把地图先验设为三个配对条件：

| 条件 | 方法可见信息 | 科学用途 |
| --- | --- | --- |
| `no-prior` | 搜索边界、起点和实时 RGB-D/IMU/通信 | 陌生环境压力测试 |
| `coarse-prior` | 卫星/GIS 建筑轮廓、粗高度、道路、风险区、可信度和时间戳 | 推荐主条件 |
| `oracle-map` | 完整 City-Lite 静态三维几何 | 特权上界，不是主方法默认输入 |

卫星/GIS 不能提供建筑内部、灾后新增瓦砾、线缆、狭窄通道或无人机级精确碰撞几何。
如果粗先验由 City-Lite 真值派生，必须固定加入配准误差、漏检、虚假结构、高度误差和
陈旧度，并称为 `simulated satellite/GIS-derived coarse prior`，不能写成真实卫星实时地图。

当前实现仍主要属于“已知静态几何、未知目标”的轨道。`no-prior/coarse-prior` 主轨尚未
形成完整原生在线建图证据，因此陌生灾区泛化目前只能是研究目标，不能写成完成结果。

### 2.2 路线库应是在线短时域候选池

完整静态路线库依赖特定场景坐标，换场景后不能直接复用。面向陌生或粗先验环境，路线库
应改为根据当前公共 belief 滚动生成的短时域候选池：

1. RGB-D/IMU 和共享消息更新局部 occupancy、frontier、已覆盖区域和通信图；
2. 在已观测的 frontier、立面、屋顶、入口、瓦砾边缘和 relay 位置附近生成 ViewPose；
3. 用局部碰撞、时间、能量、通信和返航条件筛除非法候选；
4. 组合成完整的联合多机 waypoint-heading-role-communication chain；
5. 执行一个短时域，保存 receipt，再重新生成和选择。

路线不得是同一模板的平移、旋转或镜像复制。多架无人机必须体现区域、垂直高度、结构
类型、探索/中继角色和时间上的互补，而不是各自执行相似路线后取并集。

可以跨场景复用的是路线评价和选择规律，不能复用的是绝对坐标、ViewPose ID、旧路线和
旧场景 archive entry。

### 2.3 目标和 evaluator 私有信息

方法不得读取目标坐标、目标 ID、目标数量、目标 seed、private manifest、witness map、
N2 oracle route 或 evaluator loss sets。目标数量也不应作为策略输入。

方法只能读取公共 belief、匿名 detector track、局部地图不确定性、可见度、通信图、剩余
fleet、时间/能量预算和安全状态。evaluator 可以向学习器提供经过绑定和脱敏的确认增量或
代价，但不能暴露目标身份和位置。

## 3. 形式化研究问题

在时间 `t`，方法收到公共 context：

`c_t = (B_t, U_t, V_t, G_t, F_t, R_t)`，其中：

- `B_t`：公共局部地图、frontier、覆盖和匿名 track belief；
- `U_t`：地图先验可信度、陈旧度和局部不确定性；
- `V_t`：FOV、range、pitch、烟雾/雾霾和确认规则；
- `G_t`：通信拓扑、带宽、延迟、丢包和 map staleness；
- `F_t`：当前存活无人机、状态和故障 mask；
- `R_t`：剩余时间、能量、返航和安全预算。

QD 在同一公开 context 下产生联合候选集合 `P_t = {tau_1, ..., tau_K}`。每个 `tau_i`
包含完整 fleet 的短时域路线、heading、角色和通信事件，不包含任何目标真值。

对候选 `tau_i`，规划器给出 `d_plan`。原生执行后，evaluator 根据 applied camera pose、
packet trace、guard、安全事件和 N4/N5 receipt 计算 `d_real`、任务质量 `q` 和约束代价
`g`。核心对象是 descriptor drift：

`Delta_d = distance(d_plan, d_real)`。

archive 只允许把 `d_real` 作为正式行为 descriptor。RL policy 在合法 action mask 下选择
候选索引，并在下一个滚动时域使用 receipt 更新。论文评估可以使用 evaluator-private
`N5/N2`，但方法策略不能读取 N2 或其目标集合。

优化目标不是最大化一个未经约束的 reward，而是在碰撞、能量、通信、超时和返航约束下，
提高确认收益、搜索效率和上下文变化后的适应速度。

## 4. 可证伪假设

### H1：规划多样性存在原生执行坍缩

在相同 context 下，规划 archive 的有效 cell、entropy 和路线差异经过 controller、guard、
物理和相机确认后显著下降。

拒绝条件：planned 与 realised descriptor 基本一致，或坍缩不具有跨 seed 稳定性。若拒绝，
“realised archive 修复坍缩”就没有必要性。

### H2：realised archive 比 intended archive 更能适应上下文变化

使用 realised descriptor 和执行 receipt 更新的 archive，在地图先验误差、可见度、通信或
fleet 变化后，比 intended-descriptor archive、静态 top-k 和同预算随机候选池获得更高的
确认效率或更低的适应 regret。

拒绝条件：匹配候选数和计算预算后没有稳定差异。

### H3：受约束在线 RL 产生真实序列决策收益

episode/rolling-horizon step 1 的 receipt 会改变下一步 policy distribution、选中候选、
ActionToken 和 realised descriptor；这种变化在 QD-only、冻结 selector 和静态排序中不存在。

拒绝条件：只改变 value 数值而不改变实际动作，或者 RL-only/静态 bandit 达到相同性能。

### H4：多机收益来自协作，而不是简单增加传感器和飞行时间

联合候选会降低重复覆盖、形成高度/结构/角色互补，并在故障后重新分配 frontier 和 relay。

拒绝条件：多机路径经过刚体对齐后高度相似，或者增加 fleet 的收益完全可以由相同总飞行
时间的独立 coverage 解释。

### H5：策略学习的是场景无关规律，而不是 City-Lite 坐标

共享策略在 held-out layout/overlay、起点、目标分布、先验误差、视觉和通信组合上仍能根据
局部 belief 选择合理候选。

拒绝条件：只换目标 seed 有效，换结构拓扑或先验误差后性能崩溃。如果没有第二种布局或
真正 held-out geometry，只能限制结论为 City-Lite 内泛化。

## 5. 方法贡献应如何落地

### 5.1 Realised cooperative QD

QD 的个体不是单机轨迹，也不是多条单机路线的并集，而是一条完整联合多机行为。descriptor
至少覆盖：

- 实际三维空间和垂直覆盖；
- 结构类型和 frontier 工作分配；
- 重复覆盖和职责互补；
- 实际通信连通、relay 和 rendezvous；
- guard、风险、能量和返航行为；
- N4 视锥机会和脱敏的 N5 确认结果。

archive 应记录 `d_plan`、`d_real`、representation version、context cell、父代、实际
receipt 和重评估状态。representation 改变后旧 entry 必须重评，不能静默继承旧 fitness。

仅报告“网格从 1--3 个 cell 增加到 4--10 个”不能证明 QD 有效。至少需要报告 realised
effective cells、descriptor entropy、cell-retention/Jaccard、planned-to-realised drift、
路线刚体变换相似度和角色互补指标。

### 5.2 真正的候选级 constrained RL

当前 `qdr.py` 的线性 contextual value/TD selector 是合同和因果接口脚手架，不是足以作为
论文核心的成熟神经 RL。

主方法应采用候选级、带 mask 的序列决策策略：

- set/attention encoder 处理可变数量的候选和无人机；
- actor 输出合法联合候选上的概率分布；
- critic 估计公共 belief 下的后续回报；
- action mask 排除碰撞高风险、超预算、失联或不能返航的候选；
- constraint critics 或 Lagrangian 分别处理碰撞、能量、通信、超时和返航；
- 每个短时域重新选择，形成真正的多步 transition；
- 使用一个共享 backbone、agent/fleet mask，只有验证存在明显负迁移时才增加 fleet-specific head。

RL 不直接输出电机命令。底层控制和 safety shield 保持独立，使算法差异不会与飞控稳定性
混在一起。当前线性 selector 应保留为 `R-light` 基线。

奖励必须来自合法、绑定、脱敏的执行 receipt，推荐结构是：

`确认增量 - 时间 - 能量 - 碰撞 - guard - 重复覆盖 - 通信 - 误报 - 超时 - 返航失败`。

奖励权重只能在训练/验证集选择，blind test 不得调整。N2 只用于 evaluator 归一化，不能
作为方法输入或在线奖励真值。

### 5.3 动态 fleet 和故障恢复

fleet 必须是动态成员集合。heartbeat/lease 检测故障后，移除故障 agent token，重新生成
公共 frontier/relay 联合候选，并重新计算剩余时间、能量和返航约束。故障实验至少区分：

- 无故障；
- 中途一架飞行器故障；
- 中途两架飞行器故障；
- 通信故障但飞行器可继续搜索；
- 飞行器可飞但无法回传数据。

## 6. N0-N5 在论文中的作用

N0-N5 不是额外算法，而是防止错误归因的因果测量链：

| 层 | 含义 | 回答的问题 |
| --- | --- | --- |
| N0 | 冻结场景中的合法隐藏目标 | 题目里实际有多少目标？ |
| N1 | 给定 Episode 传感器和收敛 ViewPose 下理论可见 | 是否因几何/FOV 天生看不到？ |
| N2 | 同预算、动力学、安全和返航约束下 bounded oracle 可达 | 时间和资源最多允许找到多少？ |
| N3 | 方法单条联合路线在 N2 上提供的机会 | 候选和选择是否覆盖了可达机会？ |
| N4 | 原生 applied camera pose 真正进入视锥 | 控制器和物理是否兑现计划？ |
| N5 | semantic/depth/连续帧/去重后的 evaluator 确认 | 感知是否真正确认目标？ |

这条漏斗能把“只找到 4/32”拆成题目过难、路线差、执行失败或感知失败，但它不能把低结果
自动解释为方法成功。主方法必须同时报告 N5/N0、N5/N2、各层转化率、时间曲线、能量、
重复覆盖、通信、安全和全部失败。

## 7. 决定论文是否成立的实验

### E0：终局有效性 Gate

在任何训练、排名和盲测前，必须先通过项目自有原生 backend、全链身份绑定、统一 native
N0、严格三维 N1、bounded N2、一个原生 N3-N5 episode 和一个可执行强基线。CPU contract
和 build 通过不能替代这一步。

### E1：多样性坍缩现象实验

在相同 context 和候选预算下，对每个候选配对保存 `d_plan` 和 `d_real`，报告：

- planned/realised effective cells 和 entropy；
- descriptor drift 和 cell retention；
- applied camera pose 的空间/高度/朝向差异；
- route rigid-transform similarity；
- 实际角色、通信和重复覆盖差异；
- N4/N5 行为差异。

这一步先回答“问题是否真实存在”，不能先假定本方法有效。

### E2：QD 机制实验

匹配候选数、规划时间、物理执行次数和感知预算，比较：

- random portfolio；
- static top-k/ensemble；
- intended-descriptor QD；
- realised-descriptor QD；
- realised QD + representation re-evaluation。

若 realised QD 不优于 matched-compute random 或 intended QD，停止 QD 主张并分析原因。

### E3：在线 RL 因果实验

配对运行：

- `Q1R1`：realised QD + online constrained RL；
- `Q1R0`：realised QD + 静态选择；
- `Q0R1`：非 QD 候选池 + 同结构 RL；
- `Q0R0`：非 QD 候选池 + 静态选择。

必须保存 step/episode 1 到 2 的 policy distribution、候选排名、token、applied route 和
realised descriptor 变化。只改变模型权重或 value 数字不算 online adaptation。

### E4：地图、视觉和通信上下文实验

用相同 N0、起点和 physics seed 配对比较：

- `no-prior/coarse-prior/oracle-map`；
- `clear/haze/smoke`，其中 haze 为主条件，smoke 是严重压力条件；
- full/delayed/limited communication；
- 地图配准误差、漏检、虚假结构和陈旧度。

烟雾只改变 Episode 观测，不得删除目标或修改 N0。其参数必须由原生多目标、多距离校准
冻结，不能为了压低基线而调节。

### E5：协作、扩展和故障实验

- 固定 32 目标比较 1/2/4/8 机，测量加机是否降低 makespan 和重复覆盖；
- 1机/8目标、2机/16目标、4机/32目标、8机/64目标测试近似固定单机负载；
- fleet x communication 和 fleet x fault 作为关键交互；
- 报告边际收益和饱和点，不强迫“无人机越多性能必然单调上升”。

64 目标只有在 native overlay、N1 和 N2 证明具有合法容量后才能进入正式矩阵。

### E6：泛化与统计

train/validation/test 不能只按目标 seed 随机切分。至少按 layout/overlay、结构拓扑、起点、
target seed、先验误差、可见度和通信组合隔离。训练可以使用持久化 Isaac worker，但每个
episode 必须重置动力学、传感器、目标层、通信和 RNG，并周期性重建进程。

一个统计样本是一整个冻结多机 episode。先做配对 pilot 估计 N5/N2 方差、相关性和失败率，
再冻结正式 seed 数；报告配对差、95% CI、效应量、随机效应、多重比较和全部失败。test
只执行一次 blind evaluation。

## 8. 强基线和公平性

建议的比较梯度是：

1. independent 3-D coverage；
2. cooperative region/frontier；
3. FOV-aware allocation；
4. communication/rendezvous + safety；
5. RA-L 2026 DP-GMM probabilistic frontier 的三维受控适配；
6. matched-compute random/top-k portfolio；
7. intended-QD、realised-QD、RL-only 和完整方法；
8. evaluator-private bounded oracle，只作上界。

所有方法必须输出同一个 RouteCandidate ABI，经过同一 ActionToken、controller、guard、
Isaac 物理、相机、N4 和 N5，使用相同时间、通信、候选数量和计算预算。不能把二维论文的
原始数字搬来比较，也不能把只有 planned candidate 的原型称为 native 强基线。

## 9. 当前真实状态和投稿阻塞

截至 `main@be9d936`，以下事实已经由终局有效性审计确认：

| 状态 | 当前事实 | 对论文的影响 |
| --- | --- | --- |
| 原生运行 | 没有项目自带的 native batch backend | 534 个 job 不能从当前 checkout 完整产生 N3-N5 |
| 结果身份 | validator 接受错误 hash、marker-only evidence 和 backend 非零退出 | 原生结果目前可被误采纳 |
| freeze/blind | queue 未完整绑定 freeze，blind state 可替换 | 不能证明冻结和一次盲测 |
| 三维性 | native N1 为 `formal=false`，单一高度覆盖 `26/32` | 严格三维 Gate 未通过 |
| 场景丰富度 | native 32 目标仅有 facade/rubble_edge，occupancy 最低 `0.0556` | 结构丰富度和合法性未 admitted |
| benchmark identity | CPU/native catalogue、场景 hash 和高度域不一致 | N0 不是统一正式题目 |
| N2 | 现有 exact/proxy artifact 都是 `formal=false` | N5/N2 没有正式分母 |
| QD | 只有 planned diversity，native realised artifact 为 `formal=false` | 不能声称 QD 多样性成立 |
| RL | 没有原生双 episode 行为变化 | 不能声称 online RL 成立 |
| baseline | 强基线均不是 native comparator | 不能声称胜过强基线 |
| training | 30 个独立 pair，没有跨场景累计 checkpoint lineage | 不能声称训练了可泛化策略 |
| 隔离 | method/evaluator 进程级隔离未证明 | 不能排除私有信息泄漏 |

这些 blocker 不是论文里的“小限制”，而是结论有效性的前置 Gate。它们没有解决前，本文
中的强科研定位只能称为研究假设和目标方法。

## 10. 论文声明阶梯

### 当前最多能说

- 已实现一批方法独立目标生成、合同、CPU 诊断和感知核心；
- 已识别循环依赖、二维坍缩、planned/realised 混淆和结果协议风险；
- 已提出 realised-behavior QD + constrained selection 的可证伪设计。

### 原生单链闭环后才能说

- 一个冻结 City-Lite SAR task 可以产生真实 N0-N5 receipt；
- 相机、深度遮挡、语义确认和碰撞证据在原生 Isaac 中闭环。

### E1/E2 通过后才能说

- 规划多样性存在可重复的执行坍缩；
- realised archive 在相同预算下能减轻这种坍缩。

### E3 通过后才能说

- receipt 驱动的在线 RL 真实改变下一动作并产生收益；
- QD 与 RL 各自贡献可以由四臂实验归因。

### E4-E6 通过后才能说

- 方法对地图先验误差、视觉、通信、fleet 和 held-out 条件具有稳定适应性；
- 可以形成顶会论文级方法和实验结论。

如果只有一个 City-Lite layout，最终必须把泛化声明限制在该几何和程序生成任务族，不能
声称适用于任意灾区。

## 11. 明确砍掉的范围

为避免重新变成产业功能堆叠，当前论文主线不包含：

- 真实卫星链路、遥感下载和完整遥感处理系统；
- 卫星直接提供精确灾后三维碰撞地图的假设；
- VLA/VLM 代替几何、执行或感知链；
- RL 直接控制电机；
- 在 N0-N5 闭环前扩展超大实验矩阵；
- 为了让方法获胜而修改目标、烟雾阈值、时间预算或基线预算；
- 把更多 schema、合同或文档数量写成算法贡献。

卫星/GIS、烟雾、通信和故障都是检验上下文适应能力的实验因素，不是四条新的论文主线。

## 12. 最小且决定性的下一组科研证据

在不重写整个 benchmark 的前提下，最先完成以下五个判定：

1. 修复原生 backend 和结果身份链，完成一个真实 8/16 目标 N3-N5 vertical slice；
2. 统一 native N0，完成严格三维 N1 和 bounded N2，确认任务不是二维或不可达；
3. 对同一批候选保存 planned 与 applied-pose realised descriptor，测量真实坍缩；
4. 用同一 receipt 分别更新 intended archive、realised archive 和 selector，验证下一 token；
5. 与同预算 random/top-k 和一个 native frontier 强基线配对比较。

这五步能直接决定：问题是否真实、QD 是否必要、RL 是否真实、强基线是否有空间。若其中
任一核心假设被拒绝，应收缩论文主张，而不是继续增加功能掩盖失败。

## 13. 文献和代码依据

- QDAC, ICML 2024, arXiv `2403.09930`：quality/descriptor 分离、value/successor-feature
  critics 和 constraint handling；不提供多机三维 SAR 证据。
- RefQD, arXiv `2406.03731`：representation/version、archive re-evaluation 和资源约束；
  当前为预印本，不能冒充顶会正式结果。
- FlightBench, IEEE RA-L 2025, DOI `10.1109/LRA.2025.3573167`：三维飞行难度、延迟、
  动力学和全 trial 指标；目标到达不等于 N5。
- CARIC, IEEE Robotics & Automation Magazine, DOI `10.1109/MRA.2025.3584341`：粗包围盒、
  在线三维建图、ViewPose、LoS 通信和协作分配；表面 inspection 不等于隐藏目标确认。
- Realm, ICRA 2025, arXiv `2502.15162`：未知障碍下的时间变化 LoS 连通；主要证据不是
  三维相机目标确认。
- Probabilistic Frontier Prioritization, IEEE RA-L 2026, DOI
  `10.1109/LRA.2026.3703222`：fleet、clutter、通信和重复覆盖实验设计；frontier coverage
  不等于隐藏目标 N5。
- FALCON, IEEE T-RO 2024：有限 FOV、在线 voxel map、global coverage guidance 和 local
  frontier replanning；其有限高度任务不能证明严格三维 SAR。

全文证据、作者代码 commit 和许可边界以
[`LITERATURE_REVIEW_2024_2026.md`](LITERATURE_REVIEW_2024_2026.md) 为准；当前致命 blocker
以 [`TERMINAL_VALIDITY_AUDIT_2026-07-27.md`](TERMINAL_VALIDITY_AUDIT_2026-07-27.md) 为准。

## 14. 最终科研价值表述

如果所有 Gate 和因果实验通过，论文的强价值不在于“无人机找到了更多点”，而在于揭示并
解决了一个此前容易被忽略的问题：

> 多无人机规划器产生的行为多样性，会被真实动力学、安全修正、通信和视觉确认系统性压缩；
> 只有根据真实执行结果重建行为档案，并在当前不确定 context 下在线选择联合行动，规划
> 多样性才可能转化为有效搜救适应能力。

这个结论必须由原生 realised behavior、动作变化、matched-compute 消融、强基线和 held-out
条件共同支持。在这些证据出现前，它是清晰且有潜力的研究假设，不是已经成立的论文结论。
