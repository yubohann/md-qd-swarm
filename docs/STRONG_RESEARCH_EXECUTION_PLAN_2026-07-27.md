# 强科研方案执行计划

- 制定日期：2026-07-27
- 本次对抗审查基线：`main@112601cfc461cc97b462ce881664c193659c22b7`
- 修订：R5；核验 QDAC、SafeDreamer、FISOR、RefQD 和 2026 SF/QD 工作并完成第二轮两回合盲评，
  区分 reward/dynamics context，删除主线 residual/GPI，加入三道 RL admission、分层泛化 Gate
  和保守的截止前 admission 时间盒
- 终局有效性证据来源：`main@be9d936` 生成的审计，不把该旧 hash 冒充当前 HEAD
- 包、schema、adapter、representation 和工具版本字符串：保持原值，包括包版本 `0.1.0`
- 当前状态：正式实验尚未启动；本文件只重新排序和收紧正式运行前的科研 Gate，不修改
  `examples/five_day_experiment_freeze.json`、既有 queue 或任何实验 artifact

本计划是当前唯一科研执行计划。现行权威与历史证据边界由
[当前文档权威索引](CURRENT_DOCUMENT_AUTHORITY.md)规定：

- [实验执行政策](EXPERIMENT_EXECUTION_POLICY.md)：不机械重跑、只隔离受影响结果和版本冻结；
- [当前有效性状态](CURRENT_VALIDITY_STATUS.md)：当前不得启动正式队列的直接证据；
- [2025--2026 RL 核心文献审查](LITERATURE_REVIEW_2025_2026_RL_CORE.md)：算法选择、同行评审边界和开源实现依据。

## 1. 一句话论文主张

> 在带误差的遥感粗先验、视觉与通信受限的三维灾后搜寻中，规划意图与真实执行行为之间的
> 可测失配会削弱多机协作路线的有效多样性；本论文用 target-free 的 realised descriptor 维护
> 执行证据驱动的协作 QD 档案，并用 `RB-SF-SAC` 在联合短路线 option 上学习真实行为、任务
> 质量与安全代价，区分可重组的任务偏好和会改变动力学的执行上下文，在同等信息、墙钟和物理
> 交互预算下降低适应代价并提高目标确认效率。

这是一条需要被实验推翻或支持的主张，不是当前已经成立的结果。它包含一个现象、一个机制
和一个结果：

1. 现象：planned diversity 经过 controller、guard、动力学和通信后产生条件依赖的执行失配；
2. 机制：archive 以真实执行行为而不是规划意图为准，并用 receipt 在线更新；
3. 结果：在 matched-compute 条件下，确认效率和上下文变化后的适应性能提高。

其中“失配存在”“realised archive 更有效”“RL 有独立收益”是三个分别可被拒绝的命题。计划
不得把三者合并成一个只要总分提高就算成功的系统主张。

卫星/GIS、烟雾、通信和故障是检验适应性的上下文因素，不是四条互不相干的新创新点。
N0-N5 是用于定位损失和防止错误归因的测量链，不冒充算法创新。

暂定论文题目：

> **Execution-Grounded Quality-Diversity Reinforcement Learning for Prior-Uncertain,
> Perception-Limited Multi-UAV 3-D Search**

题目中的 QD-RL 只有 H1--H3 和算法消融 Gate 全部通过后才能保留。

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
| clear/haze/smoke 距离相关 RGB 衰减和 A-B-A 原生探针 | 构造可控视觉上下文并证明观测改变而 N0 不变 | 实现复用；补多目标、多距离、分 modality 校准 |
| semantic+depth+连续帧确认、去重和 perception receipt 核心 | N5、误报、确认延迟和 RL 奖励来源 | CPU 核心复用；接入 native frame |
| ActionProposal/ActionToken/ActionReceipt 生命周期和 retained/loss set 合同 | planned/applied 绑定、失败仍有证据、RL transition 不可伪造 | 直接复用；backend 补全链 hash |
| QD context cell、representation version、receipt replay 防护 | realised archive 的数据结构和重评估机制 | 直接扩展，不重写基础对象 |
| planned/realised descriptor 接口和 QD richness Gate | E1 planned-to-realised 失配实验 | 直接复用接口，改由 native applied pose 填值 |
| 路线非平移/旋转/镜像检查、协作准入和通信接触语义 | H4 协作真实性与 fleet scaling | 直接复用；补 native packet/trajectory |
| 1/2/4/8 bounded N2 incumbent 与 resolved/unresolved 回归 | N2 嵌套性和任务负载校准 | CPU 回归复用；native N2 仍要实现 |
| freeze、queue、failure ledger、原子落盘和断点续跑框架 | 剩余窗口内测吞吐、只重跑受影响任务 | 框架复用；修复身份链后重新生成最终 freeze |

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
- 历史冷宫 `research.md` 中的 F1--F6、旧 actor、旧 route-conditioned target pipeline 和 patch 数字。

这些诊断的复用方式是作为反例、回归 fixture、资源计时上界或失败账本输入，不进入主表。

### 3.3 必须新增或补齐的部分

| 新增项 | 为什么不能由旧测试替代 | 完成标志 |
| --- | --- | --- |
| 项目自有 persistent native batch backend | 协议、失败闭合和可信静态 reset 已实现，但还不能执行 CF2X 路线或产生相机/接触证据 | 单次加载、连续 reset，applied route、RGB-D/semantic、contact 与 N4/N5 全链闭合 |
| 结果全链身份和不可重置 blind seal | 内容哈希链已完成；SHA-256 不能阻止攻击者重写整套自洽 JSON | request/scenario/episode/method/token/frame/receipt/freeze 全绑定，并由外部 append-only seal 锚定 |
| 统一 native N0 和完整 SAR 结构域 | CPU/native catalogue、高度和结构不一致 | 同一 hash 下合法目标、容量、结构和 collider 收敛 |
| formal 严格三维 N1 与 bounded native N2 | 当前分母和三维性都不成立 | 多分辨率、yaw/pitch、render、gap/certificate 通过 |
| 在线局部 belief 和短时域联合候选池 | 静态完整路线库不能支持粗先验和地图误差 | 方法只读公开 belief，可滚动生成 target-free 候选 |
| native planned-to-realised 配对数据 | CPU/planned cell 不能证明执行多样性 | 每个候选同时保存 `d_plan`、`d_real` 和 drift |
| realised cooperative archive | 当前 archive 尚无正式 native realised entry | entry 绑定 applied trajectory、packet、guard、N4/N5 receipt |
| `RB-SF-SAC` 候选级 SMDP 策略 | 代码与 toy 因果链已实现，但默认配置、多 seed、held-out context 和 native receipt 收益未证明 | categorical actor、twin SF/task/cost critics、mask、option duration、replay、checkpoint lineage 和全部 admission 完整 |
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

### H1：规划意图与原生执行行为存在稳定失配

同一公开 context、候选数和规划预算下，planned archive 的 effective cells、entropy、路线
差异或 cell assignment 经过控制、安全、动力学和通信后发生稳定、可重复且与上下文相关的
变化。坍缩是可能形式，不预设所有条件下都只能下降。

- 支持：跨 seed 的 `d_plan -> d_real` drift、cell retention、Jaccard、entropy 和 applied-route
  差异稳定存在，并能解释后续质量变化；
- 拒绝：planned/realised 基本一致，或差异只由一次失败 seed 造成；
- 决策：H1 被拒绝则本论文的执行失配主线不成立，停止正式矩阵并重新审查 descriptor、任务难度
  和科学问题；不能增加噪声制造现象，也不能把 benchmark 单独包装成本论文的替代主张。

### H2：realised archive 比 intended archive 更有效

匹配候选数、规划时间、实际物理 rollout、感知和在线更新预算后，realised-QD 在上下文变化后比 random、
top-k 和 intended-QD 获得更高确认时间曲线面积或更低 adaptation regret；只有 N2 exact/resolved
时才把 `N5/N2` 作为点指标，否则报告 bounded 区间。

- 拒绝：与 matched-compute random/intended-QD 没有稳定差异；
- 决策：H2 被拒绝则本论文主方法不成立，返回 archive 机制和执行数据诊断；不能降级为只有
  benchmark/现象描述的同一篇投稿。

### H3：在线 RL 真正改变下一动作

短时域 step 1 的 receipt 改变 step 2 的 policy distribution、候选索引、ActionToken、applied
route 和 realised descriptor，并在 held-out context 中带来收益。

- 拒绝：只改变 value/权重，不改变实际动作，或静态 selector/R-light 达到同样结果；
- 决策：H3 被拒绝则本论文主方法不成立，必须定位 actor、SF critic、reward、replay、数据覆盖或
  训练不足的根因并修复/重训；禁止删除 RL 后以同一论文主张继续推进。

### H4：多机收益来自协作

在 fixed-task 和 fixed-workload 两种尺度下，联合候选降低重复覆盖，形成高度、结构、region、
relay 和时序互补，并能在故障后重新分配。

- 拒绝：轨迹刚体对齐后高度相似，或收益完全由更多总飞行时间解释；
- 决策：报告边际收益和饱和点，不强迫 1/2/4/8 机绝对指标单调上升。

### H5：策略没有记忆 City-Lite 坐标

策略使用局部 belief、候选集合和相对特征，在 held-out sector/overlay、起点、目标分布、先验
误差、可见度和通信组合上仍能选择合理联合候选。

- 拒绝：只换 target seed 有效，换结构拓扑或 prior corruption 后崩溃；
- 决策：如果本轮窗口内不能形成第二个真实 geometry/overlay hash，最终声明严格限制为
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
3. 组合完整联合多机 waypoint-heading-role-communication candidates；`K=32` 只是当前资源假设，
   必须在 validation 上完成 `K=8/16/32/64` 的收益-墙钟敏感性后冻结，不能只给主方法更多候选；
4. 用局部碰撞、时间、能量、通信、guard 和返航条件生成 action mask；
5. 保存候选生成时间、候选 provenance、几何 digest 和 `d_plan`；
6. 执行一个短 horizon，保存 receipt，再更新 belief、archive 和 selector。

候选是完整联合动作，不允许每架无人机独立选择后再取并集。候选不得是单模板平移、旋转、
镜像或倒序复制。

候选生成器本身可能承担大部分收益，因此它必须作为独立模块审计：机制四臂共享同一个基础
候选 bundle；另做 candidate-generator ablation，比较 frontier primitives、QD emitter 和随机
emitter。在新场景冷启动时，系统先使用 target-free public primitives 和安全启发式，不能假装
已经拥有该场景的 realised archive。

### 6.3 Realised cooperative QD

正式 descriptor 由原生执行后、target-free 的公共行为数据计算。descriptor 轴固定为少量、
可解释且跨场景可归一化的行为量，候选为：

- applied camera pose 的三维空间、垂直和朝向覆盖；
- 结构/frontier/region 工作分配与跨机重复覆盖；
- 实际通信连通、relay/rendezvous 占比；
- 风险、guard 和单位预算能量行为。

N4、N5、确认数量、误报和最终任务 reward 不得作为 QD cell descriptor；它们属于 quality 或
evaluator outcome。否则“多样性”和“任务成功”会被同一变量循环定义。最终采用哪些轴、归一化
范围和 archive 分辨率，只能由 train/validation 的稳定性和稀疏度审计决定，并在 blind 前冻结。

每个 entry 保存 `d_plan`、`d_real`、quality、constraint vector、context cell、representation
version、父代、候选 digest、token、receipt 和重评估状态。representation 改变后旧 entry 必须
重评估，不允许继承旧 fitness。

只有真正执行过的路线可以产生 `d_real`。未执行候选只能保留 `d_plan` 和预测不确定度，禁止把
模型预测伪装成 realised evidence。训练阶段预注册一部分物理 rollout 用于主动重评估不同路线族；
部署阶段报告 archive 冷启动、覆盖增长、被选路线造成的 selection bias、过期 entry 比例和额外
物理交互成本。archive 按公开 context 分层并设置 staleness/不确定度，不能把旧地图 entry 的
绝对坐标直接搬到新地图。

### 6.4 主算法：RB-SF-SAC

主 RL 定名为 **Realised-Behavior Successor-Feature Constrained Discrete SAC**，简称
`RB-SF-SAC`。每个联合多机短路线是一个可变时长 option。SMDP transition 为
`(x_t,c_d,o_t,tau_t,r_t,phi_t,g_t,x_{t+1})`，全部绑定 ActionToken 和原生 receipt：

- `x_t`：局部 belief、粗先验置信度、可变候选集、fleet、通信、安全和剩余预算；
- `c_d`：会改变 observation/transition 的执行上下文，例如 visibility、communication、prior
  error、fault 和 controller/latency；
- `c_r`：只改变公开任务偏好或约束预算的 reward context，例如覆盖/能量/通信取舍；
- `phi_t`：target-free realised behavior 增量，包括新覆盖、垂直/结构工作、角色互补、重复和
  relay/rendezvous 行为；不含 reward、N5 或硬安全代价；
- `g_t`：碰撞、guard、失联、通信/能量超预算和返航等安全代价；
- `r_t`：evaluator-admitted、脱敏的增量确认和公共势函数 shaping，不含目标坐标、数量或 N2。

网络只保留可归因核心：共享图/集合编码器、categorical masked actor、双 realised-behavior SF
critics、双 task critics 和每种约束的 cost critics。取消 learned residual critic 和多 policy-head
GPI 主线；前者会吞掉 SF 解释力，后者在尚无稳定 policy library 时增加不可归因复杂度。

```text
Psi_beh(c_d,x_t,o_t)
  = E[phi_t + gamma^tau_t Psi_beh(c_d,x_{t+1},o_{t+1})]
Q_task(c_d,x_t,o_t)
  = E[r_t + gamma^tau_t Q_task(c_d,x_{t+1},o_{t+1})]
Q_cost^k(c_d,x_t,o_t)
  = E[g_t^k + gamma^tau_t Q_cost^k(c_d,x_{t+1},o_{t+1})]
```

actor 更新把真实行为 descriptor 明确写入目标，而不是只在 archive 里计数：

```text
J_pi = E_x[sum_o pi(o|x,c_d) * (
       alpha log pi(o|x,c_d)
       - min_i Q_task_i(c_d,x,o)
       - beta(c_r)^T min_i Psi_beh_i(c_d,x,o)
       + sum_k lambda_k (max_i Q_cost_i^k(c_d,x,o) - b_k)
       + kappa U_beh(c_d,x,o))]
```

`beta(c_r)` 是 validation 前冻结的有符号偏好向量，只重组公开任务偏好；不能把烟雾、通信或
故障伪装成 reward weights。`c_d` 会改变
转移，必须进入 critics 并通过 held-out block 和任务内更新验证；本论文不声称固定 SF 在未见
dynamics context 上具有理论零样本 GPI 保证。`U_beh` 来自 twin/ensemble disagreement，只做
保守惩罚、OOD 拒绝和 fallback 触发，不生成 realised descriptor。

dual variable `lambda_k>=0` 根据 validation 冻结的安全预算更新。硬 action mask、CF2X guard、
collision checker 和返航规则仍是权威安全边界，critic 不得解除 mask；cost critic 的作用是提前
避开高风险候选，不把经验零碰撞写成形式安全证明。SMDP target 一律使用 `gamma^tau`。

该结构分别借鉴而不照搬 QDAC 的 value/SF 双 critic 与 adaptive Lagrangian、SafeDreamer 的
reward/cost 分离，以及 RefQD 的表示版本/重评估纪律。真正需要证明的新部分只有：native
receipt-grounded joint-option SF 是否能纠正 planned-to-realised gap 并改善上下文适应。

### 6.5 离线到在线训练和模型数量

训练不是 30 个互不关联的 pair，而是一条累计 checkpoint lineage：

1. **公共 belief 预训练**：用强 frontier/coverage/FOV/communication 启发式生成大规模廉价
   过程数据，做 TaskExp 风格的决策模仿、局部地图预测、相对位置估计和候选 mask 预测。吞吐 pilot
   后冻结样本预算，每个 policy seed 至少消费 `100,000` 个程序生成 transition；这些数据只训练
   表征和冷启动，不冒充 native realised evidence。
2. **离线 receipt 学习**：从随机、强基线和预注册探索 policy 收集 native receipt，分开拟合
   `Psi_beh`、`Q_task` 和 `Q_cost`；保存 behavior propensity，按 context、route family 和罕见失败分层
   replay，优先采样必须配 importance correction。
3. **在线微调**：在 persistent Isaac worker 的连续多 horizon 任务中使用 off-policy categorical
   SAC 更新；三条 policy seed 各自累计跨场景 checkpoint，不在测试 scenario 之间传播状态。
4. **三道 admission**：先通过可枚举 toy SMDP 的最优 action/duration，再在小型 native receipt
   子集上故意 overfit 以证明数据链和梯度有效，最后做 leave-one-`c_d`-block-out；三关未过不得
   启动三 seed 大训练。
5. **冻结与回放**：每个 checkpoint 保存父 hash、数据 manifest、replay 摘要、normalizer、优化器、
   actor/critic/target 参数和训练步数；validation 只选一次 checkpoint，blind 只前向和预注册的
   任务内在线更新。

主模型是一个共享 backbone 加必要时的小型 fleet head，不为
`1/2/4/8 x 8/16/24/32/48/64` 训练几十个独立模型。旧线性 selector 保留为 `R-light`；普通
MARVEL-style graph discrete SAC、masked PPO/IPPO 和 `No-SF` 离散 SAC 是必须击败的学习基线。

主 online 因果证据来自一次连续任务内 `horizon t -> receipt -> horizon t+1` 的变化。禁止将同一
隐藏目标 manifest 从初始状态重放两次，再把第二次改善称为在线适应；跨 episode 适应如需报告，
必须采用不同 private manifest 的 support/query 协议，把 support 物理交互和时间完整计入预算，
且测试 scenario 之间绝不传播状态。

### 6.6 动态 fleet 与故障恢复

每架无人机使用 heartbeat/lease 和存活 mask。失效后撤销其候选段，将未完成 frontier、region、
relay 和返航责任放回公共任务池，按剩余机群的能量、通信和时间重新生成联合候选。通信失联但
仍可飞的无人机保留本地 belief，按预注册 rendezvous/timeout 执行，恢复后只合并带版本和时间戳
的地图摘要。正式故障条件包括无故障、1 机故障、2 机故障、仅通信故障和可飞但不能回传；任何
单机失效都不得使共享网络维度、checkpoint 或整个 episode runner 崩溃。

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

从同一 simulator truth 合成 prior 只能证明“对已知 corruption family 的鲁棒性”，不能证明对
真实卫星产品泛化。正式设计必须将至少一种 corruption 类型完整留作 test-only，并报告对未见
误差类型的失效；若没有真实遥感样例或第二数据源，只能使用“simulated satellite/GIS-derived
coarse prior”表述，禁止写“实时卫星厘米级地图”。

### 7.1 视觉、遮挡和通信参数治理

参数同时提供可读 preset 和连续专家接口，但正式实验只能使用预注册范围与 profile hash：

- 视觉：当前 RGB 模型为 `T(d)=exp(-beta*d)`，`beta=-ln(0.02)/V`；`haze V=60 m`、
  `smoke V=30 m` 是待原生校准的工程初值，不是已经验证的灾害标准。专家接口暴露
  visibility distance、airlight、RGB noise 和可选 depth dropout/noise；
- 识别：`minimum_rgb_contrast` 是 detector threshold，不是烟雾浓度，禁止用改阈值冒充改烟雾；
- 遮挡：`low/medium/high` 属于 ScenarioSpec，按 native visible-area、unblocked azimuth、witness
  count 和几何分位生成并形成新 scenario hash；禁止用随机删 detection 模拟墙体遮挡；
- 通信：保留 full=`2048 kb/s, 0 ms, 0%, 60 m`，delayed=`512 kb/s, 250 ms, 5%, 40 m`，
  limited=`64 kb/s, 1000 ms, 25%, 20 m`，并允许训练范围内连续采样；原生执行还要保存 packet
  trace、实际吞吐、延迟、burst loss、LoS connectivity 和 map staleness。

训练可做 domain randomization；validation 使用固定公开 profile；blind 使用 sealed profile。
任何 profile 的校准只根据传感器物理和任务可辨识性完成，不根据主方法是否击败基线反向调节。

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

六类结构必须由 native semantic support、collider、合法观察位和容量审计共同确认。当前原生
32 目标只有 facade/rubble_edge 的诊断不能进入新数据集；入口、狭窄街道、屋顶和高层平台在
native provenance 通过前仍是待实现项。每类还要放置 target-free distractor，防止结构标签等于答案。

### 8.2 划分

旧 5 train/3 validation/5 test 可保留为链路与队列 smoke，但不足以支持强泛化主张。新方案
先冻结 generator version、参数支持域和分组规则，再按以下方式生成：

- cheap belief pretraining：程序生成数百到数千个局部 voxel/layout，不接触 private target truth；
  MARVEL 的 5,663 train/100 unseen map 说明只在一个地图上堆 target seed 远远不够；
- native train：至少 64 个 ScenarioSpec，必须来自多个 geometry/overlay/start/context block，而非
  同一布局的平移或换 seed；训练可继续生成数百 manifest 和数千 episode；
- validation：至少 16 个隔离 ScenarioSpec，并对 visibility、communication、prior corruption、
  fault 和 candidate-generator 分别做 leave-one-block-out；
- blind test：16 个隔离 ScenarioSpec 只是功效分析前的下限，最终数量由 paired pilot 冻结；
- geometry split：至少一个完整 test-only geometry hash 才能声称跨布局泛化；只有 sector/overlay
  时只能称 City-Lite family 内插值。要声称“陌生灾区”，最低目标提高为多个 train geometry 和
  至少两个 test-only geometry，且 test geometry 不参与 normalizer、预训练或阈值选择。

训练 manifest 可以在线生成，但必须保留私有清单和 hash；validation/test 必须预生成并密封。
训练使用分层抽样和 curriculum，validation/test 使用预注册 block。split 按
geometry/overlay/structure/start/target/prior/corruption family 联合分组，不能只按 target seed
随机切分。旋转、平移和材质扰动只有改变真实可见性/可达性并产生新 geometry hash 时才算布局
变化，不能拿数据增强冒充新场景。

### 8.3 泛化声明阶梯

- `G0`：同 geometry、held-out target/start，只证明任务实例泛化；
- `G1`：held-out `c_d` block，只证明已定义上下文域内插值/任务内适应；
- `G2`：held-out candidate generator 和 structure composition，检验策略是否依赖路线模板；
- `G3`：test-only geometry，才允许写跨布局泛化；
- `G4`：真实或独立来源灾区数据，需要外部传感器/地图分布，本轮没有就不声明。

输入只使用局部相对坐标、归一化几何、匿名 agent/candidate token 和公开结构语义；禁止 absolute
ViewPose ID、sector ID、scene hash 或 target count。每级同时报告 cold-start、online adaptation
regret、OOD 拒绝率/误拒率和 fallback 性能。OOD 拒绝后执行强 frontier+safety 基线，不允许 actor
在超出训练支持域时继续高置信选择。

### 8.4 模型数量

主方法训练一个共享 backbone，覆盖 1/2/4/8 机和可变候选数；使用 3 个独立 policy training
seed 评估训练稳定性。目标数不作为输入，也不为每个目标数训练独立模型。只有 validation
证明 fleet 负迁移时，允许在共享 backbone 上增加 fleet-specific 小 head，且作为预注册消融。

## 9. 强基线和消融

所有 comparator 使用同一 RouteCandidate ABI、候选上限、墙钟规划预算、ActionToken、CF2X
controller、guard、Isaac physics、相机、N4/N5、时间、通信和失败规则。

公平性分两层：机制消融必须消费完全相同的候选 bundle，以隔离 archive/selector 贡献；外部
算法允许使用其论文规定的候选生成器，但公开输入、墙钟、CPU/GPU、物理交互、重规划频率和
传感器预算必须匹配。两类结果不能混在同一个“QD/RL 独立贡献”结论中。

### 9.1 外部/经典基线

1. independent 3-D coverage；
2. cooperative region/frontier；
3. FOV-aware allocation；
4. communication/rendezvous + safety；
5. FALCON-style online 3-D frontier/coverage guidance；
6. Devassy et al. RA-L 2026 DP-GMM probabilistic frontier 的三维受控适配，
   DOI `10.1109/LRA.2026.3703222`；
7. MARVEL-style graph discrete SAC；
8. masked PPO/IPPO；
9. evaluator-private bounded oracle，只作上界。

不故意弱化基线。每个基线都必须执行 native trajectory，而不是只生成 planned candidates。
DP-GMM 论文的 DOI 和同行评审记录已核验，但没有发现作者确认的官方 GitHub；因此只能称为
按论文独立实现的三维适配。FALCON 和 CARIC 的官方开源实现用于接口、三维 frontier/FOV/LoS
和复现一致性参照，不能用我们的简化版本冒充其原始结果。

### 9.2 机制基线

- matched-compute random portfolio；
- static top-k/ensemble；
- intended-QD；
- realised-QD；
- realised-QD + representation re-evaluation；
- R-light 线性 selector；
- ordinary discrete-SAC RL-only；
- `No-SF/planned-SF/no-online-update/no-context-conditioning/no-cost-critic`；
- 完整 realised-QD + `RB-SF-SAC`。

### 9.3 因果四臂

| Arm | QD | RL | 回答的问题 |
| --- | --- | --- | --- |
| Q1R1 | realised-QD | online `RB-SF-SAC` | 完整方法 |
| Q1R0 | realised-QD | frozen/static selector | QD 的独立贡献 |
| Q0R1 | matched non-QD pool | 同结构 `RB-SF-SAC` | RL 的独立贡献 |
| Q0R0 | matched non-QD pool | frozen/static selector | 共同对照 |

四臂共享 scenario、episode、候选数、规划时间、物理 rollout 和感知预算。每个 arm 从同一
冻结 checkpoint 和等价初态开始，在一次连续任务的多个 horizon 内更新；scenario/arm 之间不
传播 test state。禁止把同一 private manifest reset 后重放，用第二次轨迹证明 online 收益。

## 10. 指标和统计

### 10.1 主要终点

- `N5(t)/N0` 的配对时间曲线面积和固定时间内确认数量；
- 对 exact/resolved N2，报告 `N5/N2` 和 time-to-50%-N2；
- 对 bounded N2 `[L,U]`，只报告 `[N5/U, N5/L]` 区间和 oracle gap，禁止用一个估计值伪装
  精确分母；
- context change 后的 adaptation regret；
- 安全约束下每单位机时/能量的确认效率。

### 10.2 机制指标

- planned/realised effective cells、entropy、Jaccard 和 descriptor drift；
- `N3/N2`、`N4/N3`、`N5/N4`；
- 路线刚体变换相似度、垂直覆盖、结构/角色互补和重复覆盖；
- policy entropy、action distribution、task/cost explained variance、SF Bellman error、`phi`
  calibration、twin disagreement、OOD rejection 和 action change；full/semi-gradient 比较只作为
  admission 稳定性诊断，不预先堆成第二项算法创新；
- packet load、连通率、map staleness、碰撞、guard、能量、超时和返航失败；
- makespan、边际 fleet 收益和饱和点。

### 10.3 样本和检验

一个统计样本是一整个冻结多机 episode，不把目标或无人机当独立样本。先用 train/validation
配对 pilot 估计方差、配对相关、失败率和 effect size，再在揭盲前冻结所需 blind sample size
和最大样本数；16 个 ScenarioSpec x 2 repeats 只是下限。若使用顺序设计，alpha-spending 和
停止规则必须在首次 blind 前预注册，不能看到优势后提前停止。3 个 policy training seed 分开
报告，并对 episode 层结果做层级/随机效应分析。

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
7. 完成严格三维 N1、bounded native N2、多距离视觉校准；视觉校准分别验证 RGB contrast、
   depth dropout/noise、semantic 和墙后遮挡。若当前模型只衰减 RGB，论文条件名称必须限制为
   `RGB-contrast-limited`，不得称为完整物理烟雾；
8. 跑一个 1 机和一个 8 机的 8/16 目标 native vertical slice；8 目标只验证链路。

Gate：所有 H-1--H-16 blocker 被关闭或对相关 claim 明确 fail closed；一个完整成功和一个故障
episode 都能从 hash 重算。E0 未通过时不训练、不排名、不启动正式队列。

### E1：planned-to-realised 失配与坍缩实验

目标：先证明论文提出的问题真实存在。

设计：在相同 context 下生成多种路线族，对每个候选保存 `d_plan`，用预注册探索策略抽取并
通过同一原生链执行后保存 `d_real`；至少覆盖 2/4/8 机、32 目标、coarse-prior、haze 和 limited
communication，另用 clear/full 作配对对照。抽样概率、未执行候选比例和路线族覆盖必须报告，
避免只执行当前 selector 喜欢的路线后得出有偏结论。

Gate：跨 seed 的 drift、cell retention、cell reassignment 和 realised entropy 显示稳定失配；
若声称坍缩，还必须显示有效多样性下降。差异不能仅由候选重复、controller bug 或一次碰撞
解释。未通过则停止 H1/H2 主线。

### E2：realised-QD 机制实验

目标：证明更新 realised archive 比增加随机候选或静态排序更有效。

设计：random、top-k、intended-QD、realised-QD 和 re-evaluated realised-QD 完全匹配候选数、
规划时间、physical rollouts、archive warm-up、在线重评估和感知预算；先 train/validation，Gate
通过才盲测。分别报告 cold-start 和 warm-start，不允许只展示已经预填充 archive 的结果。

Gate：realised-QD 在 primary metric 或 adaptation regret 上稳定优于 matched random/top-k 和
intended-QD，同时安全失败不增加。未通过则删除 QD 方法主张。

### E3：在线 RL 因果实验

目标：证明 `RB-SF-SAC` 的收益来自 receipt-grounded successor features、task/behavior/cost
分解和真实在线更新，而不是网络更大、候选更多或分数变化。

实施：

1. 在可枚举最优 option 的 toy SMDP 验证 `gamma^tau`、mask、task/behavior/cost 更新和最优 action；
2. 在小型 native receipt 子集上故意 overfit；若 `Psi_beh/Q_task/Q_cost` 仍不能拟合，不得把失败
   归因于泛化或扩大数据；
3. 做 leave-one-`c_d`-block-out，验证 dynamics-context conditioning、OOD 拒绝和 safe fallback；
4. 完成公共 belief 预训练，再使用 persistent Isaac worker 训练 3 个 policy seed；checkpoint 必须
   跨 train scenarios 累计，不能每个 pair 从头开始；
5. 在 validation 检查 actor entropy、双 critic 偏差、SF Bellman error、`phi` 预测校准、task
   explained variance、cost calibration、held-out context 的 action regret/OOD 校准和 seed 稳定性；
6. 运行四臂连续多 horizon episode，保存 policy distribution、ranking、token、applied route 和
   realised descriptor 的 `t -> t+1` 变化；相同 private manifest 不得从初始状态重放给第二次
   决策。可选 support/query 测试必须使用不同 private manifest 并计入 support 成本；
7. 做 `No-SF`、`planned-SF`、`no-online-update`、`no-context-conditioning`、`no-cost-critic`、
   ordinary discrete SAC、
   masked PPO/IPPO、R-light 和 RL-only 消融；全部共享候选 bundle、公开信息、replay、墙钟和
   native rollout 预算；
8. 分别报告 `Q_task`、`beta^T Psi_beh`、dual cost 和 uncertainty penalty 对 actor logit/动作变化的
   贡献，避免任一分支名义存在但梯度为零。

Gate：receipt 必须改变下一实际动作；`Psi_beh` 必须预测 realised behavior；`Q_task/Q_cost` 分别
校准；held-out `c_d` 上能拒绝或经在线 receipt 降低 regret；完整方法在相同预算下稳定优于关键
消融，且硬安全层零绕过。
任一核心 Gate 未通过即阻断本论文主方法，进入根因定位和重训，不得删除 RL 后继续投稿，也不得
无限调 reward、挑 seed 或扩大网络掩盖问题。

### E4：应用上下文实验

在相同 N0/start/physics seed 下做预注册的稀疏因子 block，而不是全笛卡尔积：

- prior：no-prior/coarse-prior/oracle-map；
- visibility：clear/haze/smoke；
- communication：full/delayed/limited；
- prior corruption：配准、漏检、虚假结构、高度误差和陈旧度；
- fault：无故障、1 机故障、2 机故障、仅通信故障、可飞但不能回传。

haze 是主条件，clear 是正对照，smoke 是严重压力条件。所有 profile 复用同一 N0；不得通过
删目标、放宽 FOV 或改阈值让方法获胜。

视觉 profile 必须声明影响的传感器 modality。RGB、depth 和 semantic 的退化分别校准；若原生
renderer 无法提供可信 depth smoke，主实验使用“RGB 对比度受限”，完整 smoke 只在实现并通过
多距离 A-B-A 后进入。几何遮挡属于 ScenarioSpec，改变遮挡分层和 N0，不与 Episode 烟雾作同一
任务的直接因果比较。

### E5：fleet、任务负载和泛化

- fixed-task：固定 32 目标比较 1/2/4/8 机；
- fixed-workload：1/8、2/16、4/32、8/64；64 必须先通过 native 容量和 N2；
- target-count stress：16/32/48，8 只作链路 smoke；
- held-out：按 `G0--G3` 分层报告，不把 target seed 泛化与 geometry 泛化合并；
- external-validity：至少一个 test-only geometry hash 才进入 `G3`；只有未见 corruption 时明确
  限制为 City-Lite 环境族内 `G1` 结果；
- 关键交互：fleet x communication、fleet x fault、prior x visibility。

结果应当显示合理的规模收益和边际递减，不预注册“机群越大一定单调更好”。如果 8 机因
通信、避碰和重复覆盖饱和，这本身是需要解释的科学结果。

### E6：正式盲测、统计和发布

只有 E0-E3 全通过后，才生成一次最终 freeze、queue 和 private seed commitment。正式 blind
test 只运行一次；完成主表、漏斗、scaling、坍缩图、适应曲线、失败账本、claim ladder 和
干净 clone 复现。任何未通过 Gate 的结论从摘要和标题中删除。

## 12. 剩余时间的墙钟计划

本计划按 2026-07-30 19:59 前剩余窗口组织。当前同时缺 native backend、formal N2、realised
archive、可执行强基线和 RL receipt 数据，承诺在这一窗口自动完成 E0--E6、三 seed 与盲测不可信。
更严格的安排把截止前工作当作 **admission sprint**：目标是尽早拒绝错误方案并测出真实吞吐，
不是制造论文结果。下表比例从本计划生效时的实际剩余墙钟计算；前一阶段 Gate 没有 verdict 时，
后一阶段不得占用 GPU/Isaac 主关键路径。

| 剩余墙钟预算 | 必须回答的问题 | 最小有效产物 | fail-closed 退出条件 |
| --- | --- | --- | --- |
| 前 45% | 项目 backend、身份链、失败账本和 persistent reset 是否可信 | 一个成功、一个故障 N3--N5 vertical slice；吞吐/污染报告 | 任一结果可伪造、卡 running 或 reset 污染，停止训练 |
| 接着 25% | 统一 N0、严格三维 N1、bounded N2 和 modality 校准能否形成可信分母 | 32 目标、2--4 机的 Gate verdict；8/64 只作容量 smoke | 单高度仍近二维、N2 无界或传感器标签不实，停止排名 |
| 接着 20% | H1 是否存在，RL 数据链是否真的可学 | 预注册小路线族 receipt；toy optimum；native receipt overfit | 无稳定失配、三 critic/actor 无法 overfit，阻断主算法 |
| 最后 10% | 当前证据是否足够进入下一阶段 | claim audit、阻断清单、clean-clone 检查和下一批资源估计 | 只有前三段全部通过才允许准备 admission 3 或新 freeze |

RL admission 3、E2、三 policy seed 和 E4--E6 正式盲测不再被预先塞入截止前承诺。若前三段
显著提前完成，可使用剩余时间做 leave-one-`c_d`-block-out 和 OOD/fallback；否则必须在后续
按同一 Gate 完成，且论文在 H1--H3 和正式统计通过前不得投稿。这里没有把 RL 降为未来工作，
而是拒绝用一个未验证的 RL 占位符冒充已经完成的方法。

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
- clear/haze/smoke 通过原生多目标、多距离和分 modality 校准；未建模 depth smoke 时已收窄条件名称；
- backend 非零退出、缺失、超时和失败记录全部 fail closed；
- 一个成功和一个失败 N3-N5 episode 可从 hash 重放；
- random/top-k/intended-QD/realised-QD 和强 baseline 都可执行 native comparator；
- QD descriptor 不含 N5/任务 reward；cold-start、selection bias、archive warm-up 和重评估成本已计入；
- 机制四臂共享候选 bundle，外部基线匹配公开信息、墙钟和物理交互预算；
- `RB-SF-SAC` toy optimum、native receipt overfit、SMDP duration、SF calibration、leave-one-context、
  OOD/fallback、cost calibration、policy action change 和 checkpoint lineage 通过；
- `No-SF/planned-SF/no-online-update/no-context-conditioning/no-cost-critic`、普通 discrete SAC、
  masked PPO/IPPO 和 R-light
  已按相同候选、信息、replay、墙钟和物理交互预算执行；
- online action change 来自连续任务下一 horizon，不来自同一隐藏任务的重放；
- train/validation/test 及 private seed commitment 已冻结；
- bounded N2 只报告区间；blind 样本量或顺序停止规则已在揭盲前冻结；
- 泛化结论按 G0--G4 标注；coarse-prior 留出 test-only corruption；没有 test-only geometry 时
  不声明跨布局或陌生灾区泛化；
- 主要终点、停止条件、失败分类和统计脚本已预注册；
- E1-E3 的 go/no-go 已作出，论文标题和 claim 与通过的 Gate 一致。

## 16. 最终交付和声明阶梯

### E0 后可以声明

- City-Lite SAR benchmark 有可重放、不可伪造的原生 N0-N5；
- 相机、遮挡、烟雾、通信、碰撞和失败证据闭环。

### E1 后可以声明

- planned diversity 是否存在跨 seed 的真实执行失配，以及其中是否包含有效多样性坍缩。

### E2 后可以声明

- realised-QD 是否在同预算下优于 intended-QD、random 和 top-k。

### E3 后可以声明

- receipt 驱动的候选级 RL 是否真正改变下一动作并产生独立收益。

### E4-E6 后可以声明

- 方法在遥感粗先验误差、视觉/通信受限、fleet 变化和故障下的适应性边界；
- QD、RL、协作和额外计算的贡献可以分别归因。

如果 H1、H2 或 H3 被拒绝，本论文主方法即被阻断，必须修复问题或重新训练后再进入正式矩阵；
不能通过删除 RL/QD、降级成 benchmark、弱化基线、改烟雾阈值、延长时间或挑 seed 维持预设
结论。强科研价值来自可证伪问题和可信证据，不来自功能数量。

## 17. 当前下一步

当前不启动旧 534-job queue。下一步严格从 E0 开始：项目自有 persistent native backend、
全链结果身份、统一 native N0、严格三维 N1、bounded N2 和一个真实 N3-N5 vertical slice。
完成后立即执行 E1，不再进行无关的大范围代码清洁或文献扩展。

## 18. 对抗式审稿质疑及计划回答

本节记录在两轮匿名对抗评审中仍可能导致拒稿的核心问题。完整推理和评分位于
Git history 中的对抗式推理记录只能解释历史决策，不能成为当前实验授权。

| 审稿人质疑 | 计划回答 | 拒绝/通过标准 |
| --- | --- | --- |
| 这只是把 QD、RL、卫星和烟雾拼在一起 | 核心是 realised descriptor 通过 joint-option successor critic 直接改变 actor；task/cost critics 分别承担确认与安全 | 无法分别归因 H1/H2/H3 和三 critic 时，本论文阻断 |
| 为什么不用成熟 MAPPO/PPO 或普通 SAC | 与 MARVEL-style SAC、masked PPO/IPPO 同预算比较；新内容限定为 receipt-grounded joint-option SF 和 planned-to-realised 校准 | 完整方法不优于普通学习器或 `No-SF` 时，算法创新不成立 |
| visibility/communication/fault 改变 dynamics，为什么还能线性重组 | 只允许 `c_r` 重组公开任务偏好；`c_d` condition critics，并靠 leave-one-block-out、OOD 拒绝和在线更新验证 | 不声称固定 SF 对未见 dynamics 有 GPI 理论保证 |
| successor features 会不会只是换名 critic | `phi` target-free；`Q_task` 独立；报告 SF calibration 及各分支对 actor logit 的梯度/动作贡献 | `planned-SF` 等效、SF 梯度近零或去掉 SF 无损时主张失败 |
| 为什么 planned descriptor 不够，是否人为制造坍缩 | E1 在 clear/full 到 haze/limited 的配对条件下测 drift，不修改目标制造现象 | planned/applied 基本一致则拒绝 H1 |
| realised archive 只包含被选路线，存在选择偏差 | 用预注册探索概率覆盖路线族，报告未执行比例和 inverse-propensity/分层敏感性；只有真实 rollout 才产生 `d_real` | 路线族覆盖不足或结论随 selector 改变则不进入 E2 |
| 新灾区没有 realised archive，方法如何冷启动 | target-free frontier/安全启发式启动，archive 随执行增长；cold/warm start 分开报告 | cold-start 不优于强基线且适应成本无法回收，则限制应用主张 |
| descriptor 含成功数量，QD 只是换名优化 | descriptor 明确排除 N5、reward 和目标真值；quality 与行为分离 | 任一 cell 依赖 private truth 则整项无效 |
| RL 利用同一测试任务第二次重放记住答案 | 主证据改为同一连续任务的下一 horizon；跨 episode 只允许不同 manifest 的 support/query | 相同 private manifest reset 重放的收益不计入论文 |
| 收益来自更强候选生成器，不是 QD/RL | 机制四臂共享 candidate bundle，并单独做 generator ablation；外部方法匹配墙钟和信息 | 候选池不匹配时只能报告端到端结果，不能归因 QD/RL |
| realised archive 的物理 rollout 成本被忽略 | warm-up、主动重评估、在线更新时间和总 physics interactions 都进入预算 | 不匹配 rollout 预算的比较从主表移除 |
| N2 只是 bound，`N5/N2` 数字不可信 | exact/resolved 才报点值；bounded 只报 `[N5/U,N5/L]` 和 gap | 使用估计 N2 作精确分母即统计 Gate 失败 |
| 烟雾只改 RGB，depth 仍完美，场景并不真实 | 分 modality 校准；没有可信 depth 退化时只称 RGB-contrast-limited | 完整 smoke 声明必须有 RGB/depth/semantic 原生证据 |
| 合成卫星误差来自同一 simulator，策略可能学会逆变换 | 留出未见 corruption family，加入 no-prior，并如实写 simulated coarse prior | 无外部/未见误差测试时不声称真实卫星泛化 |
| 一个 City-Lite 无法证明陌生灾区泛化 | 第二 geometry hash 作为 test-only；做不到则限制为 City-Lite environment family | 只换 target seed 不算跨场景 |
| 目标结构类型只是字段，不是原生场景 | 六类 native support/collider/provenance/capacity 和 distractor 全闭环 | facade/rubble-only manifest 不进入正式主实验 |
| 16 个 blind scenario 统计功效不足 | pilot 后冻结功效驱动样本数，16 只是下限；顺序设计需预注册 alpha-spending | 不得看到结果后增删样本 |
| 剩余窗口内完成所有新模块不可信 | 已取消“截止前完成正式矩阵和三 seed pilot”的安排，只承诺 backend/身份链、N0-N2 verdict、最小 receipt 与 RL admission 1--2 | 未通过 admission 不生成正式 queue，不以减少 seed、弱基线或删除失败换进度 |

对抗评审最终选择的论文结构是：benchmark/N0-N5 为测量基础，planned-to-realised gap 为现象，
target-free realised-QD 提供 repertoire，`RB-SF-SAC` 用 `Psi_beh/Q_task/Q_cost` 让真实执行后果
直接改变联合 option 策略；`c_r` 与 `c_d` 严格分离。完整盲评记录同时见
Git history 中保留的计划质疑记录。该结构不保证预设正结果，RL Gate 失败意味着
本论文主方法尚未完成。

## 19. 2026-07-27 执行审查增补：身份链、在线更新与剩余阻断

本轮代码闭环新增了两项机制证据，但不改变“正式实验尚未获准”的结论：

1. native request 不再根据 `target_count/method_id` 等标量自行推导科研身份，而是强制绑定
   scene adapter、geometry scan、private target manifest、public catalogue、EpisodeSpec、
   MethodSpec、Policy ABI、candidate config、N1/N2 admission 和 checkpoint 的逐文件 SHA-256；
   文件替换、schema 错配、私有工件错误公开或旧 scalar-only queue 均在 Isaac reset 前失败；
2. method 进程新增 `select -> receipt-grounded update -> child checkpoint -> select` 闭环。
   update 进程必须从同一父状态重放并复核 proposal，child checkpoint 同时绑定 parent、receipt、
   realised descriptor evidence 和 data manifest。CPU 机制回归中，episode 1 outcome 已能改变
   episode 2 的联合路线。

上述第二项为了让单元测试快速观察动作变化，使用了放大的学习率和单个确定性 seed。它只能证明
actor/critic/checkpoint/IPC 因果链没有断，不能证明默认 `RB-SF-SAC` 稳定、有用或优于基线。
论文级 RL admission 仍要求默认冻结配置、多 seed、held-out context、native receipt、学习曲线、
entropy/critic calibration、普通 discrete SAC、masked PPO、R-light 和全部消融的同预算比较。

本轮曾确认的首要工程阻断是 logical queue 与 executable request 的分层。冻结 queue 时不可能知道
episode 1 执行后才生成的 child checkpoint digest；因此不得把未来 digest 伪造进 freeze，也不得
运行后修改 logical queue。coordinator 必须完成以下解析链：

```text
immutable logical job
  -> verified static artifact assignment
  -> episode-1 native receipt and public update
  -> content-addressed child checkpoint reference
  -> materialized episode-2 executable request
```

episode 2 request 现在同时绑定 predecessor request/result、update request/result、parent checkpoint、
data manifest 和实际 staged bytes；替换任一工件、跨 request 重绑、错误 parent 或路径逃逸都会在
method/Isaac 启动前失败。这关闭了内容寻址层的 resolver 缺口，但不等于 blind seal：拥有全部文件
写权限的主体仍可能重写一整套自洽 JSON，正式盲测必须由仓库外 append-only ledger 锚定。

`ProjectIsaacSession` 现在能从同一组已校验 evaluator-private/public 工件重建干净 City-Lite stage
和 SearchTargets，并在 reset 前后复核 SHA-256。该实现只证明静态 reset 的真实性；`execute()`
在 CF2X applied-route、RGB-D/semantic、dynamic contact 和 N4/N5 receipt 未完成时明确失败，绝不把
加载成功冒充任务成功。旧 534-job queue 和任何新 formal queue 仍不得启动。

当前代码级 readiness 为 `14/14`，仅表示已注册的合同/机制反例通过；仍未通过 formal native N1、
bounded native N2、真实 N3--N5 vertical slice、六类目标结构、烟雾多距离校准、native realised-QD、
native 强基线和多 seed RL admission。下一实现顺序收敛为：生产工件统一生成 -> CF2X + camera +
contact 最小 vertical slice -> N1/N2 verdict -> E1 planned-to-realised -> RL/QD admission。

## 20. 2026-07-27 执行审查增补：静态 reset 不是 native 闭环

本增补关闭两个历史根因，但同时收紧正式实验解释：

1. backend 不再只验证工件后丢弃路径；`NativeSession.reset/execute` 收到只读的已验证路径映射，
   工件在 materialisation、reset 或 execute 之间被替换都会失败；
2. `pair-previous` 不再接受简化 predecessor。episode 2 必须证明完整 select/result/update/result/
   checkpoint 链，checkpoint 同时绑定 parent 与 receipt data manifest。

这两项只把“会执行什么”变得可审计，没有证明“执行内容来自真实物理与像素”。readiness 的旧
阻断名 `native_isaac_session` 因而已失真，改为更精确的
`native_applied_route_camera_contact_executor`。正式 N3--N5 的最小正例必须同时包含：

- 被 ActionToken 约束的 CF2X applied waypoint/heading 序列和真实时间戳；
- 相机内外参与 RGB/depth/semantic frame hash，墙后目标不可穿透；
- drone--drone 与 drone--obstacle 的 dynamic contact/guard 证据；
- evaluator 从这些原生 evidence 计算 N4/N5，方法进程不能自报确认；
- reset 污染 A-B-A、失败 receipt、超时和非零退出都保留在分母。

在这条最小正例通过前，`14/14` 只能称 code-contract readiness，不能出现在摘要、主结果或
“实验已就绪”的表述中。
