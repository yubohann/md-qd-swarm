# 2025--2026 文献审查与 RL 核心算法决策

- 审查日期：2026-07-27
- 当前研究基线：`main@112601cfc461cc97b462ce881664c193659c22b7`
- 修订：R4；修正 reward context 与 dynamics context 混用的理论错误
- 用途：回答真实执行 descriptor、策略内安全约束、上下文适应、泛化和主算法可行性
- 证据纪律：同行评审、预印本、开源实现和本项目假设严格分层

## 1. 直接结论

已经有论文分别做出了本计划的关键部件，但本轮核验没有发现一篇工作同时完成以下组合：

1. descriptor 来自多无人机原生 applied trajectory/packet/guard receipt，而不是计划路线或仿真状态；
2. descriptor 的后继预测直接进入联合 route-option actor 更新；
3. 任务质量、安全代价与 target-free 行为后果由不同 critic 学习；
4. 烟雾、通信、先验误差和故障作为会改变观测/转移的上下文进入 critic；
5. 显式测量并校准 `planned descriptor -> realised descriptor` 坍缩。

最接近的组件先例是：

- QDAC（ICML 2024）：value critic、successor-feature critic 和自适应 Lagrangian 共同更新 actor；
- SafeDreamer（ICLR 2024）：reward 与 cost 分开预测，Lagrangian 约束直接进入规划/actor；
- FISOR（ICLR 2024）：先识别可行域，再提取受安全约束的策略；
- RefQD（ICML 2024）：处理共享表示变化造成的 archive representation mismatch 和重评估；
- MARVEL（ICRA 2025）：图注意力、动作剪枝和离散 SAC 用于多机器人探索；
- 2026 SF/QD 工作：提供非线性 SF 稳定性、结构条件分支和价值不确定度的前沿线索。

因此，论文不能宣称“首次把 descriptor、安全或上下文写进 RL”。可辩护的新颖性只能限定为：

> **native receipt-grounded joint-option successor critic，以及它对 planned-to-realised 行为失配的
> 校准和在线适应作用。**

这仍是研究假设。若 realised SF 不比 planned SF、普通离散 SAC 或静态选择器稳定有效，RL
创新不成立，不能用系统总分掩盖。

## 2. 已有工作到底做到了什么

| 工作 | 证据级别 | 已做到 | 没有替我们做到 |
| --- | --- | --- | --- |
| QDAC，ICML 2024，arXiv `2403.09930` | 同行评审 + 官方代码 | value/SF critic、自适应 Lagrangian、quality/diversity 分离并共同训练 actor | 单体连续控制；descriptor 来自任务 feature，不是多机物理 receipt；不研究计划到执行坍缩 |
| SafeDreamer，ICLR 2024，arXiv `2307.07176` | 同行评审 + 官方代码 | reward/cost world model、OSRP-Lag/BSRP-Lag，把安全预算写进规划和 actor | 大型世界模型；不处理 QD archive、联合路线候选或 evaluator receipt |
| FISOR，ICLR 2024，arXiv `2401.10700` | 同行评审 + 官方代码 | 离线识别 feasible region、advantage learning、classifier-guided diffusion policy | 不是在线候选选择；不适合当前昂贵而稀少的原生回执主线 |
| RefQD，ICML 2024，arXiv `2406.03731` | 同行评审 | 表示共享、archive mismatch 和 re-evaluation | 不处理 dynamics context 重组，也不证明 realised descriptor |
| MARVEL，ICRA 2025，DOI `10.1109/ICRA55743.2025.11127700` | 同行评审 + 官方代码 | 图注意力、信息增益动作剪枝、privileged critic、离散 SAC；大规模未见二维地图测试 | 二维 occupancy/viewpoint；普通图 SAC 应是基线，不是我们可重命名的创新 |
| TaskExp，ICRA 2025，DOI `10.1109/ICRA55743.2025.11128456` | 同行评审 + 官方代码 | 决策模仿、地图预测和位置估计的多任务预训练 | 训练技巧，不是三维 realised QD-RL 的主方法 |
| Lifelong robotic RL，Nature Machine Intelligence 2025，DOI `10.1038/s42256-025-00983-2` | 同行评审 | Bayesian non-parametric knowledge space 与语义表示支持知识保存和组合 | 不是 SF/GPI 的直接先例，也不证明本项目跨灾区迁移 |
| FALCON，T-RO 2025，DOI `10.1109/TRO.2024.3522148` | 同行评审 + 开源项目 | 有限 FOV、在线 voxel/belief、coverage guidance、local frontier replanning | 不提供 realised QD 或上下文 RL；适合作为三维规划强基线 |
| Realm，ICRA 2025，DOI `10.1109/ICRA55743.2025.11128211` | 同行评审 | 未知障碍下实时 LoS/连通图约束 | 主要回答连通性，不回答语义目标确认和 QD-RL |
| DP-GMM probabilistic frontier，RA-L 2026，DOI `10.1109/LRA.2026.3703222` | 同行评审 | 概率 frontier prioritization，覆盖 clutter、team size、通信并有双机演示 | 没有确认的官方实现；不是 hidden-target realised QD-RL |
| QDHUAC，GECCO 2026，DOI `10.1145/3795095.3805197`，arXiv `2604.20381` | 已核验会议论文 | 无 target network 的 distributional value estimation，面向 robust QD | 不能直接证明多机 receipt SF 或安全上下文适应 |

上述证据表明，“QD 产生候选 + PPO/SAC 选择”本身已经不够新。另一方面，把 SafeDreamer
整个世界模型或 FISOR 整个 diffusion policy 搬进来会扩大实现面、增加模型偏差，并且在当前
原生数据量下很难做出可归因结果。因此不采用大世界模型或低层飞控 MARL 作为当前主线。

## 3. QDAC 代码层面给出的真实启示

本轮核验了官方仓库 `adaptive-intelligent-robotics/QDAC` 的固定 commit
`91bee025c23da6bd8598d05adc23bc2b7efd1c39`。其 Dreamer 实现不是简单地给 archive 计数：

- `SFFunction` 预测 feature return；
- actor loss 在 task advantage 与 SF-to-requested-skill 的 pseudo-Huber distance 之间组合；
- Lagrangian network 根据 descriptor constraint 是否满足而更新；
- actor、value 和 successor-feature 分支共享训练闭环。

这证明“descriptor 后果进入 actor 更新”已有严肃先例。但 QDAC 的约束是 skill/descriptor
约束，不等于碰撞、返航、通信预算等物理安全约束；其 feature 也不是由原生 applied pose、
packet 和 guard 回执重建。我们的计划必须引用它、复现组件消融，并把差异落实到数据链和实验，
不能只靠命名区分。

## 4. SafeDreamer、FISOR 与安全边界

SafeDreamer 官方仓库 `PKU-Alignment/SafeDreamer` 固定于
`529221f02b54d5093e304d877eb2aaf6da63a9ff`。它说明 reward 与 cost 应分开建模，Lagrangian
预算可以进入 actor/planning，而不是把碰撞全部压成 reward 权重。FISOR 官方仓库
`ZhengYinan-AIR/FISOR` 固定于 `2097e8bbc96ef49183f22cb2a1b05948b5859ec0`，进一步说明
“可行域”与“偏好优化”不能混为一谈。

本项目因此采用三层安全：

1. hard action mask、collision checker、guard 和返航规则负责不可绕过的执行边界；
2. 独立 `Q_cost^k` 预测碰撞、guard、失联、能耗/返航和预算代价；
3. dual variables 使 actor 在允许候选中提前避开高风险 option。

cost critic 只能改善经验约束满足率，不能替代 hard guard，也不能被写成形式安全证明。

## 5. 必须修正的 SF 理论边界

原 R3 计划把烟雾、通信、先验误差和故障都当成 reward weight，再用固定 successor features
做价值重组。这个说法不成立，因为这些因素会改变 observation 或 transition dynamics。

上下文必须拆成：

- `c_r`：只改变公开任务偏好或安全预算，例如覆盖、垂直工作、能量和通信取舍；
- `c_d`：改变观测/转移，例如 visibility、packet loss、prior corruption、fleet fault、控制延迟。

只有 `c_r` 可以在同一动力学假设下通过行为后果权重重组。`c_d` 必须作为条件进入 actor 和所有
critics，并靠 held-out context block、OOD 检测、安全回退和真实在线回执验证。本论文不声称
固定 `Psi` 对未见 `c_d` 具有标准 SF/GPI 的零样本保证。

arXiv `2604.00686` 的 Full-Gradient Successor Feature Representations 还指出，非线性 SF 的
semi-gradient TD 可能不稳定，并提出 full mean-squared Bellman error 优化。它目前按预印本
处理：可用于 toy/native-overfit 阶段比较优化稳定性，但在没有本项目证据前不把 full-gradient
并入标题或堆成第二项算法创新。

## 6. 修订后的主算法

主算法仍名为 **Realised-Behavior Successor-Feature Constrained Discrete SAC**，即
`RB-SF-SAC`。动作是经过 N3 admission 的可变时长联合多机 route option，而不是电机控制。

```text
Psi_beh(c_d,x_t,o_t)
  <- phi_real,t + gamma^tau Psi_beh(c_d,x_{t+1},o_{t+1})
Q_task(c_d,x_t,o_t)
  <- delta_confirmation_t + shaping_t + gamma^tau Q_task(c_d,x_{t+1},o_{t+1})
Q_cost^k(c_d,x_t,o_t)
  <- g_t^k + gamma^tau Q_cost^k(c_d,x_{t+1},o_{t+1})
```

- `phi_real` 只来自 applied pose、真实覆盖、结构/高度工作、角色互补、packet 与重复覆盖回执；
- `phi_real` 不含目标坐标、目标 ID、N5、reward 或 evaluator oracle；
- `Q_task` 单独学习 evaluator-admitted 增量确认质量；
- `Q_cost` 单独学习碰撞、guard、失联、预算和返航风险；
- `beta(c_r)` 是预注册的有符号偏好，不把 `c_d` 伪装成 reward weight；
- uncertainty 只触发保守惩罚、OOD 拒绝或安全 fallback，不能生成 realised archive evidence。

actor 目标为：

```text
J_pi = E[alpha log pi
         - Q_task
         - beta(c_r)^T Psi_beh
         + lambda^T(Q_cost - budget)
         + kappa U_beh]
```

真正需要验证的新链条是：

```text
native receipt -> realised phi -> successor critic -> actor logits/action
```

如果只改变 critic 数值而不改变下一次 ActionToken/applied route，不算有效 online RL。如果
`No-SF` 与完整方法等价，不能宣称 realised successor-feature 创新。

## 7. 泛化性：当前最危险的短板

一个 City-Lite geometry 上换目标 seed，只能证明同布局任务泛化，不能证明陌生灾区泛化。
目标点很多也不能弥补几何拓扑单一。泛化必须分层报告：

| 层级 | 测试变化 | 允许的声明 |
| --- | --- | --- |
| G0 | 同 geometry，held-out target/start | 同布局任务泛化 |
| G1 | held-out visibility/communication/prior/fault block | 已见几何族内上下文泛化 |
| G2 | held-out structure/candidate-generator family | 局部结构和候选生成扰动泛化 |
| G3 | 从未用于训练/调参的第二 geometry/overlay hash | 跨仿真布局泛化 |
| G4 | 真实或独立来源的灾区几何/遥感数据 | 有限外部有效性 |

最低科研目标是 G0--G2；“陌生灾区”声明最低需要 G3。G4 做不到时必须明确 simulator-to-real
仍未解决。相较 MARVEL 报告的 5,663 个训练地图和 100 个未见测试地图，当前单图几十个 target
manifest 明显不足；无需机械复制其规模，但必须承认数量级差距并用程序生成、多 geometry 和
held-out block 缩小风险。

泛化失败的主要来源包括：

- actor 记住绝对 ViewPose/route ID，而不是相对几何和集合特征；
- 同一 simulator 生成的卫星误差可以被策略学会逆变换；
- archive 对旧 geometry 的绝对坐标和旧 representation 过拟合；
- `c_d` 超出训练支持时 critic 仍自信外推；
- 1/2/4/8 机共享模型出现负迁移；
- online update 在稀疏确认 reward 下灾难性漂移。

对应措施是相对/集合编码、geometry hash 隔离、RefQD 风格版本与重评估、leave-one-block-out、
ensemble OOD 拒绝、强 frontier fallback、fleet mask/head 诊断以及测试时严格限定更新预算。

## 8. 当前计划为何仍然过于乐观

当前同时缺少项目自有 native batch backend、formal N2、完整 N3--N5、realised archive 数据、
可执行强基线和稳定 RL receipt。它们存在串行依赖：没有可信 receipt 就不能训练或验证主 RL；
没有 N2/N5 就无法判断 reward 和确认率；没有同预算基线就无法归因。

因此，剩余窗口不能可信承诺完成正式 E0--E6、三 policy seed 和一次 blind test。合理承诺只有：

1. 关闭或形成可审计 verdict 的 E0 身份/执行链；
2. 在小规模原生 slice 判断 planned-to-realised 现象是否存在；
3. 通过 toy optimum、native receipt overfit、held-out `c_d` 三道 RL admission；
4. 根据实测吞吐和方差决定是否具备冻结正式实验的资格。

若这些 Gate 未通过，输出应是准确 blocker 和根因，不是减少 seed、弱化基线或把 pilot 改名为
正式结果。完整盲测需要按实际吞吐另排，不应被硬塞进最后几个小时。

## 9. RL admission 与消融

正式三 seed 训练前依次通过：

1. **toy SMDP**：可枚举最优 option，验证 `gamma^tau`、mask、三 critic 和最优 action；
2. **native receipt overfit**：小数据故意过拟合，证明数据绑定、梯度和每个分支确实工作；
3. **leave-one-`c_d`-block-out**：验证 context conditioning、OOD 拒绝和 fallback；不要求伪造
   零样本胜利，拒绝未知条件也是有效结果。

必须比较：`No-SF`、`planned-SF`、`no-online-update`、`no-context-conditioning`、
`no-cost-critic`、普通 graph discrete SAC、masked PPO/IPPO、R-light。诊断至少包括 actor entropy、
task explained variance、SF calibration/Bellman error、cost calibration、dual 变化、每个分支对
actor logit 的梯度贡献和 `t -> t+1` applied action 变化。

## 10. 强基线与公平性

| 层级 | 方法 | 作用 |
| --- | --- | --- |
| B0 | independent 3-D coverage | 非协作下限，不故意弱化 |
| B1 | cooperative region/frontier | 检验简单协作是否已经足够 |
| B2 | FALCON-style FOV-aware online frontier | 三维有限视场强规划基线 |
| B3 | communication/rendezvous+safety | 检验收益是否只来自通信规则 |
| B4 | 2026 DP-GMM probabilistic frontier | 最新同行评审 frontier 强基线 |
| B5 | MARVEL-style graph discrete SAC | 检验普通离散 SAC 是否已经足够 |
| B6 | masked PPO/IPPO | 检验 SF/off-policy 结构的必要性 |
| B7 | evaluator-private bounded oracle | 只给理论上界，不向方法公开 |

所有方法共享 public observation、候选数量、RouteCandidate ABI、ActionToken、hard guard、Isaac
N4/N5、墙钟、训练数据、物理 interaction 和失败分母。DP-GMM 只能称按论文原理的三维适配，
不能声称官方复现。

## 11. 开源实现固定点

| 仓库 | 固定 commit | 用途和许可证边界 |
| --- | --- | --- |
| `adaptive-intelligent-robotics/QDAC` | `91bee025c23da6bd8598d05adc23bc2b7efd1c39` | MIT；value/SF/Lagrangian 训练结构参考 |
| `PKU-Alignment/SafeDreamer` | `529221f02b54d5093e304d877eb2aaf6da63a9ff` | Apache-2.0；reward/cost/Lagrangian 参考 |
| `ZhengYinan-AIR/FISOR` | `2097e8bbc96ef49183f22cb2a1b05948b5859ec0` | 安全可行域算法参考；不直接移植 |
| `PKU-Alignment/omnisafe` | `15603dd7a654a991d0a4648216b69d60b81a6366` | Apache-2.0；安全 RL 实现核对 |
| `marmotlab/MARVEL` | `318c2a6016d0f2d1dbb0dd08b3f8f8224b361e4c` | MIT；图离散 SAC 基线参考 |
| `DuangZhu/TaskExp` | `3e7198d8ac3547939ed1951ce81e8cf4560e9965` | MIT；公共 belief 预训练参考 |
| `marmotlab/HeteroMRTA` | `db51e29535e34bcaa8cb75f70be3fd28b0027988` | Apache-2.0；可变任务/约束前向参考 |
| `thu-uav/FlightBench` | `af88801836c4a21c3e80f8a3e2182961afcb73a1` | GPL-3.0；指标参考，不复制代码 |
| `HKUST-Aerial-Robotics/FALCON` | `312eb4d32c6c7af1a482f94a0a204aa2bb150cca` | 许可证未在本轮 API 证据中确认；只参考 |
| `ntu-aris/caric_baseline` | `4fcf27914731e30abc03c8a0dc5778a0fd949033` | GPL-2.0；三维 ViewPose/LoS 参考，不复制 |

## 12. 2026 前沿线索的证据边界

- arXiv `2604.00686`，Full-Gradient Successor Feature Representations：预印本；用于 SF 稳定性
  诊断，不作为同行评审成立性证据；
- arXiv `2606.08735`，Structure-Conditioned Actor-Critic Branches for QD-RL：预印本；
  branch-specific actor/mask/critic/replay 可作未来结构参考，当前不增加多分支主线；
- arXiv `2604.20381` / DOI `10.1145/3795095.3805197`：Crossref 已核验为 GECCO 2026
  proceedings article，不再误标为“只有预印本”；
- arXiv `2602.13040`，TCRL：本轮未得到足够会议正文核验，仍按预印本线索处理。

这些工作说明最新 RL/QD 关注 critic 稳定性、结构条件化和价值不确定度。它们可以帮助设计
诊断，但不应同时堆入四天量级实现，否则每个收益都无法归因。

## 13. 检索与核验记录

2026-07-27 使用 Crossref 精确 DOI、OpenAlex 精确 DOI、Semantic Scholar batch、GitHub API 和
本地固定 commit 代码检查。关键元数据：

```json
{"doi":"10.1109/icra55743.2025.11127700","venue":"ICRA 2025"}
{"doi":"10.1109/icra55743.2025.11128456","venue":"ICRA 2025"}
{"doi":"10.1109/lra.2025.3534682","venue":"IEEE RA-L 2025"}
{"doi":"10.1038/s42256-025-00983-2","venue":"Nature Machine Intelligence 2025"}
{"doi":"10.1109/lra.2025.3573167","venue":"IEEE RA-L 2025"}
{"doi":"10.1109/icra55743.2025.11128211","venue":"ICRA 2025"}
{"doi":"10.1109/tro.2024.3522148","venue":"IEEE T-RO 2025"}
{"doi":"10.1109/lra.2026.3703222","venue":"IEEE RA-L 2026"}
{"doi":"10.1145/3795095.3805197","venue":"GECCO 2026","published":"2026-07-10"}
```

Semantic Scholar batch 精确查询成功；关键词 search 遇到 HTTP 429，等待后重试一次仍失败，
因此没有从关键词搜索失败推断“没有相关论文”。arXiv API 本轮没有返回可用记录，预印本信息由
已核验的精确题名/标识交叉检查。结论“未发现完整组合先例”只限本轮数据库、关键词和截至
2026-07-27 的公开记录，不等于数学意义上的绝对首创。
