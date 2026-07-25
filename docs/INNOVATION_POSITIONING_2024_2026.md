# 论文创新定位（2024-2026）

## 一句话方法定义

在真实三维多无人机搜救的动态公共 context 下，在线生成多样、完整、非模板复制且满足
安全/通信约束的协作路线 archive；只用原生物理执行后的 realised descriptors 与 N4/N5
receipts 更新 archive，并由 constrained TD-RL 在 N3-admitted 候选中选择和 retask。

这不是“把 QD 和 RL 接起来”这么简单。真正要投稿的贡献是 benchmark、因果漏斗、协作
动作表示和 receipt-grounded online learning 的组合机制。任何一项没有原生实验，相关措辞
都必须降为设计或假设。

## 与最新工作的实质差异

| 工作 | 它解决什么 | 本项目不能照抄什么 | 本项目新增的可检验部分 |
| --- | --- | --- | --- |
| QDAC, ICML 2024, arXiv:2403.09930 | 单智能体 locomotion 的 quality/descriptor 分离和 constrained actor-critic | 无多机职责、通信、三维相机、隐藏目标或 N5 | 将 descriptor/quality 分离用于完整多机路线，并要求原生 receipt 后才更新 |
| RefQD, arXiv:2406.03731 | 资源受限 QD archive、共享 representation 和重评估 | 无 SAR、Isaac、多机动作或在线物理 evidence | archive entry 绑定公开几何、representation/hash 和 realised receipt；旧 fitness 不静默继承 |
| CARIC, IEEE RAM 2025, DOI `10.1109/MRA.2025.3584341` | 多 UAV 三维表面 inspection、ViewPose allocation、LoS 通信 | 表面兴趣点不是隐藏幸存者，多次取最好成绩不适合统计 | 方法独立隐藏目标、多帧 semantic/depth N5、全部失败和四臂配对因果实验 |
| MARVEL, 2025 preprint, arXiv:2502.20217 | 受 FOV 约束的多机器人 MARL 探索 | 实现仍是固定高度/二维 occupancy 且假设共享地图 | 连续三维位置/高度/遮挡，原生相机视锥与 semantic confirmation 分层 |
| Realm, ICRA 2025, arXiv:2502.15162 | 未知障碍下 LoS connectivity maintenance | 二维 LiDAR/激光证据不是三维目标搜索 | 将时序连通、packet、handoff/rendezvous 和实际动作改变纳入协作 receipt |
| Probabilistic Frontier Prioritization, IEEE RA-L 2026, DOI `10.1109/LRA.2026.3703222` | 多机 frontier prioritization；系统比较 fleet、clutter 和通信范围 | coverage 不等于隐藏目标 N5；不能从其结果推断 QD/RL | 在同样严谨的 scaling/通信交互上增加 N0-N5、相机/语义和四臂因果归因 |
| SEAMLiS, 2026 preprint | 感知受限安全与 unknown-obstacle failure accounting | 主要二维、硬件固定高度，不能证明 onboard 3-D N5 | 将 guard 干预、碰撞和未知障碍写入每个 token receipt，并与搜索收益联合评价 |
| FlightBench, IEEE RA-L 2025 | 单机三维导航难度与动力学/延迟评测 | start-to-goal 成功不是多机隐藏目标确认 | 独立校准三维可见、可达、执行和感知难度，并加入协作扩展性 |

在截至 2026-07-25 已核验的论文和作者代码中，尚未发现同时具备以下全部要素的工作：

1. 方法独立的真实三维多 UAV SAR 隐藏目标；
2. N0-N5 把合法、可见、可达、方法机会、原生视锥兑现和语义确认逐层分开；
3. QD 生成完整协作路线，而不是单机路线并集或平移/旋转/镜像模板；
4. archive 只由 realised native receipt 更新；
5. constrained online RL 只在 admitted 候选中选择；
6. 真实双 episode 证明 receipt 改变下一 candidate/token；
7. 四臂配平和完整失败账本提供因果归因。

这支持“与现有已核验工作相比的组合创新”表述，不支持未经系统综述证明的“世界首个”。

## 论文主贡献应写成什么

第一项贡献是一个独立、方法无关、真实三维、可复现的 City-Lite SAR benchmark。它解决
历史版本中“方法先定路线、生成器再保留路线可见目标”的循环依赖。目标由场景/结构/seed
决定，不随 fleet、sensor、communication 或 method 变化；三维分布、真实遮挡、容量和
ViewPose convergence 都能审计。

第二项贡献是 N0-N5 因果漏斗。低召回不再只有一个 found count，而能定位为目标本身、
理论可见、资源可达、候选机会、物理执行或语义感知损失。这既是 benchmark 贡献，也是
方法分析工具。

第三项贡献是 context-conditioned online cooperative QD。archive 的个体是一条完整多机
waypoint-heading-role-communication chain，路线不得经刚体变换后复制；quality 是 N5/资源/
安全综合结果，descriptor 是 realised 空间、垂直和通信行为。archive parent 必须变异，
不能把旧路线原样冒充在线生成。

第四项贡献是 receipt-grounded constrained TD selection。RL 看不到 target truth 或 oracle，
只从 N3-admitted 且有 N4/N5 原生证据的 outcome 学习；奖励同时惩罚碰撞、误报、重复、
能耗、通信、超时和返航失败。它学习的是“当前公开 context 下选哪个安全协作行为”，不是
重新学习底层飞控。

第五项贡献是可归因的实验设计。Q1R1/Q1R0/Q0R1/Q0R0 在相同任务、物理 seed、候选数和
预算上配对；episode 1 到 2 的 state/action 差异是 online 的必要证据；1/2/4/8 fixed-task
和 proportional workload 分开检验加机是否真提高效率。

## 必须由实验决定的边界

- 若 Q1R0 不优于 Q0R0，不能声称 QD 增益。
- 若 Q0R1 不优于 Q0R0，不能声称 RL 增益。
- 若 episode 2 token 不变，不能声称 online adaptation。
- 若收益来自更多候选或计算，不能归因给 QD/RL。
- 若 8 机因通信/冲突变差，应报告扩展饱和点，不能修改数据强迫单调。
- 若任务上下文和 realised behaviors 没有多样性，QD 不适合该 benchmark；这属于研究结果，
  不是改目标生成器配合方法的理由。
- VLA/VLM 只可在几何、执行和感知瓶颈量化后做独立语义先验消融，不能代替 N0-N5。

## 本轮在线核验记录

2026-07-25 使用 Crossref 精确查询
`/works/10.1109%2FLRA.2026.3703222`，确认 Probabilistic Frontier Prioritization 的
IEEE RA-L 2026 正式元数据、题名和 DOI。OpenAlex 查询 2024-01-01 至 2026-07-25 的
`multi robot 3D exploration communication quality diversity` 返回 6,410 条高噪声记录，
首批结果大量与机器人无关，因此没有把命中数或摘要当文献结论。Semantic Scholar 同类
查询返回 HTTP 429，已如实记录。论文实验细节和 GitHub commit 的全文/源码证据继续以
[`LITERATURE_REVIEW_2024_2026.md`](LITERATURE_REVIEW_2024_2026.md) 为准。
