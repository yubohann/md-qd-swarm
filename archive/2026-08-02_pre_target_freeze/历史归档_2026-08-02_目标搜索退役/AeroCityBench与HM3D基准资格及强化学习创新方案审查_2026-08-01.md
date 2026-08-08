# AeroCityBench 与 HM3D 基准资格及强化学习创新方案审查

<!-- direction-aligned-2026-08-01 -->
> **2026-08-01 状态对齐：** 本文保留原始证据。当前论文主线、文献审计和执行优先级以[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)和[自有方法权威科研执行计划](自有方法权威科研执行计划.md)为准；AeroCityBench 保持只读，HM3D runtime 未验证不得写成正式结果。

日期：2026-08-01  
审查范围：只读审查 `experiments/aerocity-bench`，结合 HM3D/UAV 文献和 2024--2026 强化学习近邻。  
重要边界：本文没有修改 AeroCityBench，也不把未完成的运行证据写成正式结果。

> **2026-08-01 文献对齐：** 更新后的算法主线、综述证据和 GoalSwarm 的准确位置见[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)。本审查仍仅为只读资格判断，绝不授权进入、适配或运行 AeroCityBench。

## 1. 先给结论

### 1.1 AeroCityBench 现在是什么

AeroCityBench **不能直接称为已经完成的公开 benchmark**，但也不是空壳项目。它已经有相当完整的 benchmark 工程骨架：四旋翼动力学和 CF2X 接口、guidance/controller、目标机会与私有真值、G2-I inspection atlas、evaluator、metrics、runtime、compiler、baselines、receipt 和多类风险审计。

当前最准确的名称是：

> `high-fidelity benchmark prototype / calibration-only release candidate`

仓库和历史审计的共同状态是 `PILOT ONLY / FORMAL NO-GO`。原因不是“还缺很多地图”，而是还没有证明它测量的是独立于作者方法的科学现象，也没有完成公开四机 CF2X 的正式评分闭环。

### 1.2 最小闭环是什么

要把它升级为可用于方法论文的 benchmark，最少要完成以下六件事：

1. **冻结任务和权限**：冻结 G2-I 任务 ABI、atlas 的 coarse/full 两种公开投影、目标/干扰项过程、预算、通信和故障语义；方法不能读私有目标、私有 ESDF 或 evaluator truth。
2. **完成一个真实四机 L1 vertical slice**：同一个公开布局、同一控制器和同一 PhysX 碰撞权威，走完起飞、搜索、OBSERVE、合法确认、receipt、返航、超时和失败记录。现在的单机私有 slice、shared-hold 和 capability receipts 只能算预飞行证据。
3. **证明 L0 到 L1 不会换排名**：在至少三个独立 layout ancestor 上，把 oracle、3D sweep、frontier/inspection、一个 ROS 三维规划器和一个 Python MARL 方法放进同一预算，检查确认率、失败类型和排名在 L0/L1 之间是否一致或能解释地偏移。
4. **完成公开可搜索性和难度审计**：公开 atlas 不能既细到把路径和视点预解，又密到 300 秒内不可能搜完。必须报告 cell 密度、路线下界、确认机会、coarse/full prior 消融和目标/干扰项反事实。
5. **完成独立统计和外部桥接**：按 layout ancestor 而不是 episode 做 split 和 bootstrap；至少一个锁定的外部方法可以在干净环境通过 public adapter 运行。5 个 calibration ancestor 只能是启动门，不是论文样本量。
6. **冻结并可恢复发布**：场景、目标过程、controller、evaluator、环境和资产 hash、许可证、失败分母、版本迁移规则、重跑命令和 clean-install smoke 必须形成 release candidate。

这六项完成前，不应生成“正式主表”、宣称 benchmark 已发布，或用 AeroCityBench 的 L0 数值支撑方法优越性。

### 1.3 我们的主方法应如何定位

`realised-QD + RFG-enhanced RB-SF-SAC` 作为系统主链可以保留，但“QD、Graph、SF、SAC 叠在一起”本身不是理论创新。最有希望的论文核心应收窄为：

> 在多无人机候选共享入口、通道、观察位或子路径时，一次昂贵的真实执行只能给已执行且有完整 provenance 的片段提供 Bellman/fragment credit；未执行后缀、不同通信图和不匹配动力学不能被乐观复制。

因此建议把论文算法名称和数学主张集中在 **receipt-gated conservative fragment credit**，而把 QD、图编码和 SAC 作为实现载体及对照因素。

## 2. AeroCityBench 的现有能力与剩余工作

### 2.1 已有能力（只读检查所得）

仓库中已具备或正在实现：

- `quadrotor_dynamics.py`、`quadrotor_guidance.py`、`cf2x_native.py` 和 contract/preflight 文件；
- `targets_v3.py`、`evaluator.py`、`metrics.py`、`runtime.py`、`compiler.py`、`blind.py`、`baselines.py`；
- `inspection_atlas.py`、`atlas_audit.py`、`atlas_leakage.py`、`fidelity_audit.py`、`native_gate_contract.py`；
- G2-I mission sector、public projection、target validity、private-field rejection、receipt 和 failure ledger 的大量测试；
- generator red-team、场景语义审计、Isaac capability preflight 和 clean-install wheel 相关工具。

这些代码说明工程工作量很大，但**代码存在不等于 benchmark 科学资格成立**。当前 Git 工作树还有大量未提交/未跟踪改动，也进一步说明不应把当前工作树当成冻结 release。

### 2.2 必须完成的最小任务，不要再扩展范围

建议按下面的顺序完成，其他功能先暂停：

| 顺序 | 最小工作 | 通过标准 | 不通过时的处理 |
|---|---|---|---|
| 1 | 公开 G2-I 任务和 atlas coarse/full projection | 方法读取不到目标坐标、目标数量、私有机会真值；两种 prior 的信息权限可审计 | 保持 pilot，不训练长程方法 |
| 2 | 三个独立 ancestor 的真实四机 L1 | 四机有控制、碰撞、OBSERVE dwell、confirmed receipt、RETURN、deadline/failure 分母 | 只发布软件原型，不报正式分数 |
| 3 | L0/L1 paired bracket | oracle、3D sweep、frontier、ROS planner、Python MARL 至少各一条闭环路径；排名和失败机制可解释 | 重新修 evaluator/adapter，不归因算法 |
| 4 | public-searchability bracket | 公开 atlas 不饱和、不归零；路线下界、cell density、target/distractor 和 coarse/full 差异均可复现 | 只调整任务协议并重新冻结，不调方法参数 |
| 5 | ancestor-level 统计 | 预注册 paired comparison、bootstrap 单位、失败分母和功效；不能把 episode 当独立城市 | 缩小主张，不用增加 seed 掩盖不足 |
| 6 | 外部方法桥接和发布 | 一个锁定外部实现可在干净环境运行；资产/代码/容器 hash 和许可证闭合 | 退回“自有软件/方法验证载体”定位 |

### 2.3 什么不能算已经完成

以下证据有价值，但不能升级为正式 benchmark 结果：

- Python 单元测试通过；
- 视觉截图或静态 atlas 准备通过；
- Isaac capability 11/11 或类似 preflight；
- 单机 private slice 成功确认并返航；
- 四机 shared-hold 中无碰撞但没有 confirmation/RETURN；
- L0 oracle 或 CPU geometry trace；
- 生成了更多布局但没有独立 ancestor split 和真实闭环。

## 3. 近邻工作告诉我们的边界

本轮通过 OpenAlex、Crossref 和 arXiv 元数据交叉核查。下面只列与本问题直接相关、且区分正式发表和预印本的证据。

| 工作 | 状态与做法 | 对我们的含义 |
|---|---|---|
| **IndoorUAV**, AAAI 2026, DOI `10.1609/aaai.v40i28.39562` | 真实室内场景混合 Matterport3D、Gibson、HM3D、Replica；单 UAV，去掉 Habitat navmesh，允许三维自由运动；没有多机通信/故障 | 说明 HM3D 可承载 UAV 三维导航，但不能借它声称多机协作已解决 |
| **GoalSwarm**, arXiv `2603.12908` | HM3D/GOAT-Bench，2 UAV，VisFly quadrotor，RGB-D；共享 2D top-down semantic map；完美通信和 odometry | 最近的多机 HM3D 近邻明确暴露了 2D 投影、完美通信等缺口；我们的贡献不能只是“也做多机” |
| **Remember to be Curious**, arXiv `2605.22814` | HM3D 800 train/100 validation，单 spherical agent，自由三维动作，110M steps | 证明 HM3D 的场景数量足以做大规模 RL，但不等于真实四旋翼动力学证据 |
| **Multi-Agent Deep RL for Persistent Monitoring With Sensing, Communication, and Localization Constraints**, IEEE T-ASE 2024, DOI `10.1109/TASE.2024.3385412` | 将感知、通信和定位约束放进多智能体监测策略 | 通信受限 MARL 是已有研究方向；我们的差异必须来自 receipt/provenance 与 QD 候选复用，而不是“加入通信图” |
| **Adaptive Safety-Certified RL for Constrained Optimal Control of Autonomous Robots With Uncertainties**, IEEE IoT Journal 2025, DOI `10.1109/JIOT.2025.3554521` | 自适应安全证书/约束控制 | 自适应安全 margin 不是可直接宣称的首次创新，必须与 receipt、候选切换和多机交互绑定 |
| **Preserving and combining knowledge in robotic lifelong reinforcement learning**, Nature Machine Intelligence 2025, DOI `10.1038/s42256-025-00983-2` | 研究机器人 lifelong RL 中知识的保留与组合 | RFG 的“知识复用”必须给出 provenance、负迁移和不确定性证据，不能只展示 replay 复用率 |
| **A survey of multi-agent deep RL with communication**, *Autonomous Agents and Multi-Agent Systems* 综述，DOI `10.1007/s10458-023-09633-6` | 总结消息传递、通信拓扑、带宽和信用分配 | graph attention、消息聚合、通信学习都已经是成熟组件，不宜作为单独理论卖点 |

**检索限制**：2026 年仍有大量条目是 arXiv 或提前在线版本；OpenAlex 的全文搜索也会返回仅引用 HM3D 的论文。因此本文不把“关键词命中”当作实际 UAV/HM3D 实验的证明，正式论文仍应逐篇读正文和代码。

## 4. 强化学习底层改法：哪些可行，哪些不够新

### 4.1 只改神经网络层，通常不够

把 MLP 换成 Transformer、GRU、GNN、Mixture-of-Experts，或把 SAC 换成 MAPPO、TQC、REDQ，通常只能算架构/工程改动。除非同时给出：

1. 明确的任务痛点；
2. 可写清楚的算子或目标函数；
3. 与强基线、参数量、观测帧数和计算量匹配的对照；
4. 能被反例推翻的消融和理论/误差解释。

### 4.2 最可能有效的候选（不是直接宣称原创）

| 候选 | 底层改动 | AeroCityBench | HM3D | 不能重复声称 |
|---|---|---:|---:|---|
| **通信图条件化 critic** | 将邻接矩阵、消息年龄、丢包率、连通分量编码为 permutation-invariant graph context，候选价值由图条件 critic 评估 | 很适合，因有通信/故障合同 | 适合做可控通信压力 | graph MARL/attention communication 已有 |
| **风险/约束双 critic** | reward critic、collision/energy/communication cost critic 分离；用 chance constraint 或 CVaR 选择候选 | 很适合，能利用 CF2X 碰撞和失败记录 | 可模拟，不能声称真实风场安全 | constrained RL、CVaR、safety critic 已有 |
| **receipt-gated SF critic** | successor feature 只从合法 execution receipt 更新；未执行后缀不参与 bootstrap | 最适合，AeroCityBench 有原生 receipt | 适合 HM3D 的大规模跨 scene 复用 | SF、uncertainty replay、safe RL 各自已有 |
| **自适应安全 margin** | margin 由 ESDF clearance、速度、姿态、传感器置信度、通信延迟和控制不确定性共同决定 | 很适合真实动力学 | 可作为几何/传感器压力实验 | 自适应安全控制已有 |
| **部分可观测记忆层** | GRU/轻量 Transformer 保留消息年龄、最近确认、失败和局部地图历史 | 适合五层楼/遮挡/通信断连 | 适合视觉或稀疏 range | recurrent policy 本身不新 |
| **候选级 counterfactual credit** | 对相同状态下的不同候选做 value difference，分离候选质量和执行机会 | 适合 QD selector | 适合大规模训练 | counterfactual MARL/credit assignment 已有 |

### 4.3 最推荐的论文核心：Evidence-Weighted Receipt-Gated SF-SAC

建议不要声称“发明了新的 SAC”，而是把 SAC 作为优化器，提出一套有明确边界的 **证据加权片段 Bellman 更新**：

对于候选中的 fragment `f`，只有存在合法回执、上下文兼容且不确定性可接受时才更新：

```text
T_evidence Q(f) = m(f) [ r_f + gamma Q(f') ] + epsilon_interaction
```

其中 `m(f)` 由以下因素共同决定：

- `receipt_valid`：确实执行过且有状态前后 hash；
- `context_compatibility`：场景/拓扑、机体动力学、传感器和 agent role 相容；
- `communication_compatibility`：消息年龄、丢包率和连通图相容；
- `uncertainty_gate`：critic ensemble 或 quantile spread 的保守门；
- `interaction_residual`：多机共享通道、互相避让和同时切换产生的非可加误差。

可检验的误差分解可写成：

```text
|Q(c*) - Q(c_hat)| <= 2*epsilon_est
                    + 2*L_context*d_context
                    + epsilon_interaction
                    + switching_cost
```

这不是现成定理，必须在论文中明确假设、证明范围和失败条件。可证伪预测是：与 whole-candidate replay、无 provenance RFG、no-QD 和普通 SF-SAC 相比，该门控在跨 scene、通信变化和机群失效时降低负迁移率，同时不牺牲同场景确认 AUC。

### 4.4 可以自创、但必须先做小规模验证的三个变体

#### A. Context-Compatibility Gate（CCG）

把 fragment 的适用条件建成显式 context key：`layout/topology × dynamics × sensor × agent-role × comm-graph`。相似度只负责产生候选，不能直接复制 reward；只有门控通过才允许 SF backup。它的价值是把“看起来相似”与“可安全复用”分开。

#### B. Connectivity-Aware Conservative Reuse（CACR）

把通信连通性当作 fragment 的一等上下文。一个在全连接图执行成功的 fragment，如果当前图中存在断连、过期消息或跨楼层 relay 缺失，则只能作为低权重先验，不能作为已完成路径标签；critic 的下置信界决定选择复用或 fallback 到规划器。

#### C. Archive-Selector with Counterfactual Evidence（ASCE）

QD archive 保留行为多样性，但 selector 同时估计“候选真实质量”和“候选在当前观测权限下的可验证性”。对同一状态的候选做 counterfactual ranking，报告 selection regret、receipt utilization 和 wall-clock-to-quality。这样 QD 的作用不再是好看的 archive coverage，而是可度量的选择收益。

这三者都不能在实验前直接称为“新理论”。至少需要 no-QD、no-RFG、whole-candidate replay、普通 SF-SAC、MAPPO/IPPO、通信图消融和风险 critic 消融。

## 5. 分别适合哪个平台

### 5.1 AeroCityBench

AeroCityBench 的优势是 CF2X/PhysX、碰撞、OBSERVE dwell、通信/故障和 receipt 语义，适合验证：

- receipt-gated fragment credit 是否真的降低错误复用；
- 通信图改变时候选排序和失败类型是否改变；
- 风险 critic 是否减少碰撞、deadline miss、返航失败；
- QD selector 是否在相同 planner calls 和墙钟预算下获得 selection gain。

它的限制是当前 L1 闭环未完成、场景规模和正式 split 未冻结、真实无线信道和真实风场不能由模拟直接代替。因此 AeroCityBench 应是**高保真机制验证和压力测试**，不是当前阶段的大规模训练源。

### 5.2 HM3D

HM3D 的优势是大量真实室内扫描、跨建筑 scene-level split 和成熟 Habitat 生态，适合：

- 大规模训练和未见建筑泛化；
- 3D occupancy/ESDF 约束下的自由飞行；
- 稀疏 range/LiDAR 或事件驱动 depth 的感知预算实验；
- N=2/4/6 的 permutation、通信延迟/丢包和目标过程泛化；
- RFG 跨 scene 的负迁移与不确定性统计。

它不能直接证明真实无线通信、真实风场或硬件迁移；那些只能作为模拟压力因子或在 AeroCityBench/真实平台另行验证。HM3D 任务应明确写成 `HM3D-derived multi-UAV 3D active-search protocol`，而不是“HM3D 原生无人机 benchmark”。

## 6. 使用自己的场景会不会被质疑

可以使用，但必须诚实定位。机器人论文普遍有三种合法做法：

1. **算法论文**：用公认外部场景作为主实验，任务协议由作者公开定义；这是 HM3D 主线应采用的形式。
2. **高保真验证载体**：用自有场景和统一动力学验证真实控制、碰撞、通信或故障；这是 AeroCityBench 当前更合适的定位。
3. **benchmark 论文**：把自有场景、任务、基线、统计和长期维护都作为贡献；这需要完整发布和外部复现，不能只凭截图和生成器成立。

审稿人通常质疑的不是“场景是不是自己做的”，而是：

- 是否用自有场景调参后再宣称外部泛化；
- 目标和障碍是否泄漏了方法偏好；
- 自有 evaluator 是否给自有方法额外权限；
- 生成器是否制造了可预测的 shortcut；
- 外部方法是否能在同一预算和同一失败分母运行。

因此论文中应把三层写清楚：HM3D 提供外部真实扫描建筑；我们提供公开任务协议和传感/动力学 adapter；AeroCityBench 是独立高保真验证协议。不能把自有场景包装成外部 benchmark，也不能用自有场景结果替代 HM3D 未见建筑结果。

## 7. 为了降低难度、提高科研性，保留什么、砍掉什么

原则不是把任务变简单到人人都能做，而是**去掉会混淆因果的复杂度，保留一个可检验的核心压力**。

### 7.1 HM3D：保留和简化

保留：

- 官方 mesh、官方 scene-level split 和许可证；不改建筑几何；
- 真正的三维自由飞行、跨高度带/楼层、碰撞和机体净空；
- 目标确认链：range、FoV、LOS、surface orientation、dwell、source observation receipt；
- N=2/4/6 的可置换多机策略；
- confirmed-recall AUC-time、碰撞、能耗、通信和重复覆盖；
- 一个可靠通信 profile 加一个受控丢包/延迟 profile；
- sparse 3D range/LiDAR 为主，event-driven depth 作为对照，不让每架机每个物理步持续 RGB-D；
- 训练/验证/测试按 scene 冻结，测试场景从不调参。

简化或暂时砍掉：

- 不在 HM3D v1 同时加入 VLM/VLA、世界模型、动态行人、风场、GPS 漂移、真实无线射线和复杂故障组合；
- 不把五层楼强行要求成每个 episode 都跨层，先按可飞净空和任务预算筛选有真实垂直机会的场景；
- 不在同一主表混合 RGB、depth、私有 mesh、oracle ESDF 等不同观测权限；
- 不自造数百米城市地图来补 HM3D 的尺度不足；大尺度问题留给独立室外/城市验证；
- 不做几十种弱基线，先保留 random、3D frontier、greedy/auction、单 RL、no-QD、no-RFG、强规划器和 oracle。

### 7.2 AeroCityBench：保留和简化

保留：

- 原生四旋翼动力学、PhysX 碰撞、OBSERVE/dwell、确认 receipt 和返航；
- G2-I 的 public/private 边界、coarse/full prior、通信图、目标过程和 failure ledger；
- 至少一个真正能在公开 adapter 上运行的外部方法；
- 以 ancestor 为统计单位的 paired method-by-factor 设计；
- “coverage 不等于 confirmed search”或“topology/target-process/attrition 改变方法排序”这样的可证伪测量结果。

简化或暂时砍掉：

- 先用 2--4 机完成闭环，6 机只作为扩展压力测试；不要在四机尚未闭环时并行八机故障矩阵；
- 只启用一种通信掉线 profile 和一种单机失效 profile，禁止一开始叠加风、GPS、带宽、丢包和多机失效；
- 公开 atlas 先提供可搜索的 coarse/full 两档，不继续无限增加 cell、城市和指标；
- 暂不引入 VLM/VLA、世界模型、HIL、盲测服务和真实灾害叙事；
- 不把候选 `sweep-3d` 的预飞行、shared-hold 或 L0 coverage 诊断写成正式 benchmark 分数。

### 7.3 推荐的主实验分工

```text
HM3D official scenes
  -> 大规模训练、scene-level 泛化、QD/RFG 机制与感知预算

AeroCityBench
  -> 小规模但真实四旋翼的 L1 控制、碰撞、receipt、通信/故障机制复核

AeroCityBench 未来若完成正式发布
  -> 独立 benchmark 测量论文或高保真验证附录
```

不要让两个平台各自拥有一套网络、奖励、descriptor 和调参规则；允许场景 adapter 不同，但方法核心、目标确认语义、预算和指标必须保持同一套可解释合同。

## 8. 最终执行建议

1. 先冻结并完成 AeroCityBench 的六项最小闭环，但不修改其现有代码来迎合自有方法。
2. 在 HM3D 上先实现 geometry/range-only 的小矩阵，再按 H15 pilot 决定是否加入事件驱动 depth。
3. 将 `Evidence-Weighted Receipt-Gated SF-SAC` 作为研究假设，先做 no-QD/no-RFG/whole-replay/ordinary-SF-SAC 对照。
4. 只有在机制 pilot 证明 selection gain、negative-transfer reduction 和风险改进后，才扩展 N=2/4/6、更多 scene 和跨域实验。
5. 若 receipt 门控、通信条件化和反事实 selector 没有稳定增益，应缩小论文主张；不能靠再加网络层、更多地图或更多指标掩盖负结果。

### 证据状态

本文是计划和审查，不是正式实验报告。AeroCityBench 的正式分数仍为 `formal_score_eligible=false`；HM3D 的四旋翼 adapter、3D ESDF、目标机会、传感器吞吐和大规模训练也不能因本文存在而视为完成。

### 基线准入补充（2026-08-01）

2026 年论文重新核验后，HM3D-UAV 的首选外部入口确定为 AAAI 2026 的 `IndoorUAV`。它只作为 N=1 连续三维飞行校准轨道，不替代 N={2,4,6} 的多机主动搜索主表；地面二维 ObjectNav 方法只进入辅助模块表，不能把原始 SR/SPL 当作四旋翼结果。正式发表状态、预印本隔离、统一动作/传感器/通信/预算合同和主表矩阵见 [HM3D 正式发表论文与 2026 候选基线矩阵](HM3D正式发表论文与2026候选基线矩阵_2026-08-01.md)。

### 主要参考链接

- IndoorUAV（AAAI 2026）：<https://doi.org/10.1609/aaai.v40i28.39562>
- GoalSwarm（预印本）：<https://arxiv.org/abs/2603.12908>
- Remember to be Curious（预印本）：<https://arxiv.org/abs/2605.22814>
- Multi-Agent Deep RL for Persistent Monitoring（IEEE T-ASE 2024）：<https://doi.org/10.1109/TASE.2024.3385412>
- Adaptive Safety-Certified RL（IEEE IoT Journal 2025）：<https://doi.org/10.1109/JIOT.2025.3554521>
- Lifelong robotic RL knowledge combination（Nature Machine Intelligence 2025）：<https://doi.org/10.1038/s42256-025-00983-2>
- Communication MARL survey（AAMAS 方向）：<https://doi.org/10.1007/s10458-023-09633-6>
