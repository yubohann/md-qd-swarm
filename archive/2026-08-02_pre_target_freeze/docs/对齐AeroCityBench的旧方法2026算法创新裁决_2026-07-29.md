# 对齐 AeroCityBench 的旧方法 2026 算法创新裁决

日期：2026-07-29

证据快照：2026-07-29（Asia/Shanghai）

状态：`EVIDENCE BASIS / QD+RL FIXED BACKBONE / RFG IN-CHAIN M0 / LOCAL ONLY / NO FORMAL RESULT`

适用目录：`experiments/aerocity-method`

对齐文件：[AeroCityBench 权威科研执行计划](../../aerocity-bench/docs/权威科研执行计划.md)

> **当前路线覆盖通知：** 本文提供 2026 方法、场景与仓库证据，但不再授权“RFG 先脱离 QD 成立”或“no-QD 相当即删除 QD”。当前完整方案是 `realised-QD + RFG-enhanced RB-SF-SAC`；QD+RL 固定为主链，RFG 是链内经验复用改进，no-QD 仅作诊断。所有负结果先检查实现、场景丰富度/难度、目标/opportunity、任务、指标、协议和统计功效；这些层通过后才执行算法内部的 `PAUSE_CURRENT_RUN → DIAGNOSE → ADJUST`。未能归因时登记 `MULTI_FACTOR/ATTRIBUTION_UNRESOLVED`；首个调整周期后进入 `USER_REVIEW_REQUIRED`，不自动停止、降级、冻结或回退。

本文件不修改 benchmark，也不授权读取 AeroCityBench blind/private test。其 RFG 候选现已被 [自有方法权威科研执行计划](自有方法权威科研执行计划.md) 接纳为 QD+RL 主链内的 M0 改进；本文件提供算法、2026 文献、仓库和反证依据，具体实施顺序与硬门以权威计划为准。

## 0. 先给最终答案

无法通过一次联网检索“保证创新性”。能做到的是：把主张缩到一个没有被当前证据直接覆盖、能被实验诊断、能通过机制调整不断提高证据质量的算法假设；失败不自动等于砍线。

本轮不建议：

- 直接恢复 BCRR；
- 只把普通 SAC 换成 QSIM、QDHUAC、Transformer 或 distributional critic；
- 直接把 C²-Explorer/Dec-MARVEL 加一个 QD archive 后称为新方法；
- 为了迁就自有方法修改 AeroCityBench 的任务、私有真值、观测权限或难度。

本轮推荐进入 `M0` 的算法改进候选是：

> **RFG — Receipt-grounded Fragment-Graph reuse**，嵌入 realised-QD + RB-SF-SAC；完整暂名 `QD-RFG-SAC`。  
> 中文：**回执锚定片段图经验复用**。

它继承旧方法，但把学习单位从“一条完整联合路线”改成“由真实执行回执证明的路线/观察片段”。核心问题是：

> 多条联合路线共享入口、通道、观察位或部分无人机子路径时，能否让一次昂贵的真实执行只更新确实执行、确实共享的片段，从而提高样本效率和真实结果校准；同时绝不把未执行后缀当成真值？

这不是“换一个神经网络”。它改变的是 Bellman/SF 监督的证据粒度和复用规则。

当前裁决是：

`REFORMULATE OLD METHOD -> GO TO M0 ONLY`

RFG 只有通过 toy 反例、外部 MARVEL、C²-Explorer/MARSIM 和严格消融，才允许作为论文改进升级；realised-QD + RL 从 M0 同期建立，不以 RFG 成败决定是否存在。MIQD-compatible 是强基线和机制参考。

## 1. 为什么这个任务是真问题，不是虚空打靶

### 1.1 2026 综述给出的任务缺口

Jouannet-Contreras 和 Figueroa-Flores 的 2026 系统综述协议论文（CLEI 2026，arXiv `2607.13054`）检索了 2015--2026 年的 UAV coverage/path-planning 文献。其阶段性结果为 562 条记录、401 条去重后筛选记录、247 篇进入全文资格评估。作者观察到：

- 文献高度集中在 coverage、多 UAV 协调和能量优化；
- 对天气、不确定性和 obstacle-rich 环境的明确处理较少；
- 多数仍是仿真验证，sim-to-real gap 明显；
- RL、混合优化和 geometry-aware planning 正在增加，但研究景观仍碎片化。

因此，“多无人机覆盖”本身已经很成熟；仍然真实且未被统一解决的是：复杂几何、有限感知、通信/预算、执行偏差和昂贵物理验证共同存在时，怎样可靠地选下一段行动。

### 1.2 2026 方法论文给出的直接证据

- **C²-Explorer** 指出：用 frontier/viewpoint 或规则网格当任务单元，会在复杂拓扑下合并不连通区域；短视分配会频繁跨区绕行。它用 connectivity-aware task representation 和 contiguity penalty，在 MARSIM 三个场景中平均减少 43.1% 探索时间、33.3% 路径长度。
- **VORL-EXPLORE** 指出：高层分配器看不到局部执行难度时，会在瓶颈处聚集、振荡重规划和重复覆盖；它显式学习 execution fidelity 并在线重校准。
- **SEAMLiS** 指出：有限 range/FoV 下，上游信息增益规划与局部避障分离可能不安全，因为传感器朝向信息增益方向时，运动方向上的隐藏障碍发现过晚。
- **Dec-MARVEL** 同时研究有限 FoV、无通信和返航预算，并在 `N={2,4,8}`、三种预算的 900 个 held-out trials 上评价 waypoint-heading policy。
- **QUARTZ** 已把质量目标、TSDF 置信信息增益、局部离散和失衡触发的稀疏工作量重分配组合到多 UAV 三维重建中。这证明 workload imbalance 是现实问题，也直接排除“首次做质量自适应/稀疏工作量重分配”的主张；其仓库当前仍只是占位页。
- **SDLW** 证明在无通信、极少传感和 nano-UAV 资源约束下，常数复杂度的自适应 Lévy walk 已能成为很强的探索基线。复杂 RL 若不能在相同场景和预算下稳定胜过它，就没有必要性。
- **DTAPP-IICR** 在三维动态城市空域中处理时间禁飞区、异构 UAV、往返任务和最多 1000 架 UAV 的时空冲突，说明完整联合路线、冲突图和组合规模本身就是实际瓶颈；但它解决的是已知任务的 preflight planning，不是未知环境搜索。
- **QDHUAC** 指出 QD-RL 常需数千万环境步；高 UTD 虽能重复利用数据，但 target lag 和不稳定会成为瓶颈。

这些论文共同证明：真实痛点不是“QD 有没有档案”，而是任务表示、候选关系、执行反馈、预算安全和昂贵 rollout 的信息利用率。

### 1.3 我们真正研究的问题

RFG-SAC 不声称首次研究多无人机探索、有限 FoV、通信故障、QD、SF 或安全 RL。它只研究一个更窄的问题：

> 在动态候选集合中，一次真实执行只覆盖候选的一部分结构；怎样把这份带 provenance 的局部证据安全复用于共享这些片段的候选，同时控制未观测部分和跨机交互造成的偏差？

这个问题与昂贵 Isaac/MARSIM 过程直接相关，也能在 AeroCityBench 完成前用带场景的开源 benchmark 验证。

## 2. 与 AeroCityBench 权威计划的对齐

### 2.1 任务和评测对齐

| 权威计划要求 | RFG-SAC 的处理 | 禁止的捷径 |
| --- | --- | --- |
| `exploration-3d` | 第一外部任务；用 C²-Explorer/MARSIM 和 MARVEL 验证 coverage、time、distance、overlap 与安全 | 不伪造离散目标或 detector |
| `geometry-search-3d` | AeroCityBench 冻结后接入；fragment 可含 transit、viewpoint、observation、hold | 不用距离自动确认 |
| core `N=4` | 主训练/主比较 | 不只挑单机或双机结果 |
| scaling `N={2,4,8}` | 候选—片段图用 pad+mask/set encoder；分别报告每个 N | 不用同一地图重复 episode 冒充独立样本 |
| resilience `N=8,k={0,1,2}` | 后期仅用 heartbeat、消息、运动、能量和传感器质量作为公开上下文 | 不读取 failed-agent IDs、真实 onset 或 FaultSpec |
| topology/scale/target-process OOD | 用 receipt history 和 distributional outcome 检查校准；不把 target process 标签输入策略 | 不读取 split/family/seed/target process |
| FoV、LOS、surface orientation、dwell | observation fragment 必须绑定相同 timing/model 和 source observation | 不把计划可见性当成实际确认 |
| `source_observation_id` | fragment receipt 的强制 provenance 字段 | 缺失时 fail closed，不参与学习 |
| 主指标 `confirmed-recall AUC` | geometry-search 正式主指标；exploration 外部任务报告 coverage AUC/time | 不把 QD-score 替代任务主指标 |
| 安全为硬约束 | hard action mask/guard 继续存在；critic 不能放行硬非法动作 | 不用 reward penalty 替代硬安全规则 |
| blind evaluator | Paper I 冻结后只用公开 train/validation；冻结容器提交 | 不读取或反向调参 blind/private test |

### 2.2 为什么不用 BCRR 作为第一步

AeroCityBench 的 resilience track 确实适合以后研究成员减员，但 benchmark 主矩阵仍是 `N=4` 的 geometry search，且 runtime FaultInjector、F0(8-k) 和正式 evaluator 尚未完成。现在跳到 responsibility repertoire 会同时引入变量团队、health belief、任务修复、QD 选择和理论界，工程和查重风险过大。

RFG-SAC 先解决所有任务都会遇到的候选执行与证据利用问题；它可以在无故障 `exploration-3d` 上成立或被杀死。故障只是以后的一种公开 context，不是第一篇方法的主创新。

### 2.3 是否要改 AeroCityBench 的任务

不改 benchmark 规范。方法论文可以调整自己的首个验证任务顺序：

1. 先在 `exploration-3d` 证明算法机制；
2. 再在 `geometry-search-3d` 证明对 confirmed target 的实际价值；
3. 最后才加 resilience。

这是选择已有 track 的研究顺序，不是把 benchmark 改成只利于自有方法。

## 3. 旧方法到底有什么，以及哪里不够

旧 `RB-SF-SAC` 是离散候选级 SMDP SAC，不是直接输出电机控制。基本链路为：

```text
公开 context + 完整联合路线候选
  -> hard mask
  -> actor / twin task Q / twin realised-SF / twin cost Q
  -> 选择一个 candidate
  -> ActionToken
  -> 原生执行
  -> receipt + realised descriptor + costs + duration
  -> replay / realised-QD archive / 下一次选择
```

已实现的有价值部分：

- 可变候选数与 mask；
- twin task critic；
- realised-behavior successor-feature critic；
- 多维 cost critic 和 Lagrangian dual；
- `gamma ** duration` 的可变时长折扣；
- ActionToken、receipt、descriptor hash 和审计链；
- realised-QD 使用真实执行描述符，而不是计划描述符。

### 3.1 旧方法的算法缺陷

| 缺陷 | 代码/机制表现 | 后果 | 2026 证据或近邻 |
| --- | --- | --- | --- |
| 偏好不是动态条件 | `behavior_preferences` 在配置中冻结为静态向量 | 一个网络不能随任务预算/偏好切换 | STEP 已做 preference-conditioned policy；静态向量必须改，但不能声称首创 |
| mean pooling 丢关系 | 所有合法 candidate embedding 求平均后再评分 | 看不到路线重叠、竞争、互补、连通性和相似性 | STEP 用 attention；C²-Explorer 显示 topology/adjacency 关系很关键 |
| 完整 joint route 组合爆炸 | candidate 是整队下一段路线 | 随 N、航点和生成器数量爆炸，agent 删除后难复用 | C²-Explorer 用任务单元；Dec-MARVEL 用局部 waypoint-heading action；DTAPP-IICR 用 conflict graph/LNS 处理大规模时空冲突 |
| SF 的迁移假设过窄 | SF 更适合 dynamics 固定、reward weights 改变 | topology、visibility、communication、fault 会改变转移和可实现行为 | FG-SFRQL 改稳定性但仍不解决 dynamics shift；DiSPO 已覆盖 distributional SF |
| 不确定度未校准 | twin disagreement 只是两网络差值 | 不能解释 coverage 或 chance constraint | GEM、risk gating、Latent Q-Barrier 已使用 ensemble/LCB/risk gate |
| receipt 直接推 actor | 同一次 reward/cost 既训练 critic，又直接改变执行动作概率 | 可能重复计权、放大偶然 receipt | RFG-SAC 改为 provenance-gated critic/SF target，不再额外硬推 actor |
| receipt 只绑定完整动作 | 一次执行只给被选 candidate 一个整体 transition | 相似候选共享的大量真实片段没有被利用 | 本轮拟解决的核心 |
| hash 只是格式/审计 | hash 保证身份一致，不自动产生学习价值 | 不能把“有 hash”写成算法创新 | RFG-SAC 只把 hash 用作允许/拒绝片段监督的证据门 |
| realised mismatch 缺外部证据 | 目前主要是自建环境和 toy 单测 | 可能是 CityLite/执行器特有现象 | VORL 和 SEAMLiS 支持问题存在，但仍需 C²/MARVEL 外部验证 |
| QD 必要性未证明 | archive 默认存在 | 普通 ensemble/no-QD 也可能获得同样收益 | QD 综述、QDHUAC、MIQD 均说明 QD 已成熟；必须独立消融 |

### 3.2 哪些不是新颖性

下列机制可以使用，但不得分别写成贡献：

- SAC、CTDE、twin critic、Lagrangian safe RL；
- successor features 或 full-gradient SF；
- distributional critic、C51/quantile critic；
- Transformer/set/graph attention；
- preference conditioning；
- candidate/action similarity；
- realised descriptor、fragment descriptor 或 QD archive；
- ActionToken、receipt、hash、source-observation binding；
- high UTD、persistent worker、JAX/QDax；
- common random numbers 和 paired experiment。

## 4. 2026 方法论文、代码与 benchmark 核验

### 4.1 直接可复现或有明确可复现母 benchmark

| 2026 方法 | 发表状态（截至快照） | 仓库与核验状态 | benchmark/场景 | 对我们的意义 |
| --- | --- | --- | --- | --- |
| [C²-Explorer](https://arxiv.org/abs/2603.07699) | 作者仓库称 IROS 2026 conditional acceptance | [`Robotics-STAR-Lab/C2-Explorer`](https://github.com/Robotics-STAR-Lab/C2-Explorer)；`fd1c76a49a4453f91da4984e123b56932c5382f3`；Apache-2.0；约 1046 文件，有 ROS launch/source | MARSIM；Cubicle Office、Open-plan Office、Octa Maze；2/4 UAV；实飞 3 UAV | **首选外部 3D development base**；复用场景、task-unit 输出和候选生成，不复制其创新主张 |
| [STEP](https://arxiv.org/abs/2603.07800) | ICRA 2026 accepted | [`nikitasarawgi/step-bpp`](https://github.com/nikitasarawgi/step-bpp)；`6f362a4e11877555ec923151638aec60eb091ac1`；MIT；127 文件，有 requirements/tests | RS 3D bin-packing dataset；可变候选集 | 学习 preference-conditioned variable-set selector；**直接否定“加 Transformer/偏好就是创新”** |
| [QSIM](https://arxiv.org/abs/2602.22786) | ICAPS 2026 accepted | [`MaoMaoLYJ/pymarl-qsim`](https://github.com/MaoMaoLYJ/pymarl-qsim)；`23be7bf2274002c05e47dca3c080f562f35e831d`；根许可证未核到 | SMAC、SMACv2、MPE、Matrix Games | similarity-weighted TD target 强 kill baseline；未澄清许可证前只读/隔离运行 |
| [Full-Gradient Successor Feature Representations](https://arxiv.org/abs/2604.00686) | 投稿 CDC 2026，不能写成已接收 | [`RitishShrirao/Full-Gradient-Successor-Feature-Representations`](https://github.com/RitishShrirao/Full-Gradient-Successor-Feature-Representations)；`1f2c4a445fb2102cb2ffed660618e3441e543528`；未核到根许可证；34 文件，无 tests | 论文的离散/连续 SF 转移任务 | SF 稳定性参考和消融；不是动态拓扑/执行失配的解法 |
| [SEAMLiS](https://arxiv.org/abs/2607.09959) | 2026 预印本，未核到刊会状态 | [`tkkim-robot/seamlis`](https://github.com/tkkim-robot/seamlis)；`ed9a280027e26866bf49541322e47f0dad58cafb`；未核到根许可证；20 文件，含 `run_benchmark.py`，另依赖 `safe_control` submodule | 自带 Python exploration benchmark；论文另报告 Isaac Sim/Crazyflie | 用作 execution-layer safety 对照；当前仓库规模不足以视为论文全部实验一键复现 |
| [SDLW](https://arxiv.org/abs/2607.25195) | arXiv comment 明确为 IROS 2026 accepted | [`williamleong/sdlw`](https://github.com/williamleong/sdlw)；`7d2fbbfce89b63de6f7e06f54df56add370e8484`；MIT；23 文件，有固定依赖、CI、pytest、单次运行 CLI 和三类 arena | IR-SIM 2.9.0；open、rooms/corridors、cluttered；coverage/collision/distance | **廉价 no-communication/minimal-sensing kill baseline**；README 明确不提供 paper-scale sweep，正式复现需自行冻结 sweep manifest |
| [DTAPP-IICR / 4DPlanning](https://arxiv.org/abs/2602.12055) | AAMAS 2026 accepted，DOI `10.65109/KPWJ5508` | [`amathsow/4DPlanning`](https://github.com/amathsow/4DPlanning)；`dd3cb7df458714a9e1f3ac4e54ad6e7287b32702`；C++17/Python；README 有完整复现实验脚本和 MIT badge，但该 commit 根目录未找到 LICENSE 文件 | 3D city-scale、temporal NFZ、异构 UAV、round trip、10--1000 agents；PP/CBS/ECBS 对照 | **联合路线/候选片段压力测试**；可检验共享路径、时空冲突与 interaction residual，但不能替代未知环境 search benchmark |
| [QDHUAC](https://arxiv.org/abs/2604.20381) | GECCO 2026 full paper | 本轮未找到官方方法仓库；论文明确基于公开 QDax | QDax/Brax 五个 locomotion tasks | distributional high-UTD QD 强参考；**不能直接移植后再称原创** |
| [Dec-MARVEL](https://arxiv.org/abs/2607.09060) | 2026 预印本，未核到正式刊会 | 未找到 Dec-MARVEL 官方仓库；其直接母体 [`marmotlab/MARVEL`](https://github.com/marmotlab/MARVEL) 为 MIT，`318c2a6016d0f2d1dbb0dd08b3f8f8224b361e4c`；本地有 `E:/github_repos/MARVEL-main` | 900 held-out trials，`N={2,4,8}`，预算 720/800/1024；有限 FoV，无通信 | **首选低成本带地图 development benchmark**；Dec-MARVEL 结果不能冒充已复现 |

### 4.2 有启发但当前不满足“直接可复现”的候选

| 方法 | 当前问题 | 裁决 |
| --- | --- | --- |
| [QUARTZ](https://arxiv.org/abs/2607.24233) | [`Chroma-CITI/QUARTZ`](https://github.com/Chroma-CITI/QUARTZ) 的 `7c6dd368d3efbd5f6500e796742eb5a881c52723` 只有一个 1037-byte `README.md`；页面写明 “Code ... will be released very soon”，无实现、依赖、测试或许可证 | 方法是极近邻，必须引用并收紧主张；当前**不能**算可复现仓库，也不能作为代码母体 |
| [VORL-EXPLORE](https://arxiv.org/abs/2603.07973) | [`21ning/VORL-EXPLORE`](https://github.com/21ning/VORL-EXPLORE) 仅 1 个 README、2 KB、无许可证；README 称 IROS 2026 accepted，但当前不是可运行实现 | 只作 execution-fidelity 近邻；不能作为复现母体 |
| [Latent Q-Barrier](https://arxiv.org/abs/2605.25267) | 预印本；本轮未找到官方仓库；摘要称 5 个 safe-ICRL benchmarks，但当前复现链未闭合 | 用来杀死“history + remaining budget + action filtering 是原创”的宽泛主张 |
| [Action-Conditioned Risk Gating](https://arxiv.org/abs/2605.14246) | 预印本；本轮未找到官方仓库；使用 Safety-Gym 等公开 benchmark | 作为 candidate risk gate 近邻和公式对照，不复制未知实现 |
| [GEM](https://arxiv.org/abs/2603.23232) | 预印本；本轮未找到官方仓库；使用 D4RL | ensemble LCB + behavior-normalized candidate support 已覆盖普通保守候选重排 |
| [SV-QD-RL](https://arxiv.org/abs/2606.08735) | 预印本；未找到代码 | branch-specific actor/critic/replay/archive 已覆盖“每个 archive branch 配独立 critic”的方向 |

### 4.3 代码复用裁决

- C²-Explorer：可在独立 ROS/MARSIM workspace 运行；Apache-2.0 允许在履行 NOTICE/归因后复用接口或适配代码。第一阶段建议通过 adapter 读取 task units/candidate tours，避免整仓拷贝。
- MARVEL：MIT，可作为快环境和 graph-SAC baseline；必须锁在线 commit，不能只依赖无 `.git` 的本地压缩包。
- SDLW：MIT，可直接在隔离的 IR-SIM 环境中复现单次运行、测试和指标；论文规模 sweep 需要我们自行写 manifest，不能声称仓库原生一键复现全部论文表格。
- 4DPlanning：README 提供构建、场景和论文实验脚本，适合隔离运行；虽然 README 展示 MIT badge，但锁定 commit 未发现根 LICENSE，许可证澄清前不得复制源码到拟公开主仓库。
- QUARTZ：当前只有 README，占位状态下无代码可复用；只能引用论文思想并监测后续 release。
- STEP：MIT，可学习 variable-set/pref-conditioned 实现，但只能 cleanly port architecture idea，不能把其网络当自有创新。
- QSIM、FG-SFRQL、SEAMLiS：根许可证缺失；可只读、引用、独立运行。许可证澄清前不得复制源码进拟公开主仓库。
- QDHUAC、Dec-MARVEL：没有当前可验证官方方法代码；只能基于公开 benchmark 做 compatible implementation，不能称官方复现。

## 5. 候选路线为何淘汰或保留

| 候选 | 与旧法的距离 | 2026 重叠风险 | 场景对齐 | 最终裁决 |
| --- | ---: | ---: | ---: | --- |
| MIQD confidence archive-neighbor backup | 中 | 高：MIQD/QSIM/REDQ/TQC/UQD | 低到中 | 保留为 QD 对照；不自动覆盖 active handoff |
| QDHUAC-style target-free high-UTD RB-SF-SAC | 低 | **极高**：主机制已由 QDHUAC 发表 | 中 | 只作 critic/加速消融 |
| STEP-style Transformer + dynamic preference | 低 | **极高**：STEP 已完整覆盖 | 中 | 必要工程改进，不作论文主张 |
| Dec-MARVEL + realised-QD | 高 | 高：容易成为“现有方法 + archive” | 高 | 强基线/外部任务，不作主方法 |
| C²-Explorer + SAC | 中 | 高：任务图和连续性已是 C² 主贡献 | **很高** | 用 C² 生成 task units/candidates，不声称图表示创新 |
| QUARTZ + RL/QD | 中到高 | **极高**：质量自适应、信息增益和稀疏工作量重分配已是其主机制 | 很高 | 只作极近邻和后续外部对照；不以 workload redistribution 立题 |
| RFG-SAC | 中 | 中到高：近邻很多，但未发现完整等价机制 | **很高** | `GO TO M0 ONLY` |

## 6. RFG-SAC 具体是什么

![RFG-SAC 算法流程](图表/RFG-SAC算法流程图.svg)

可编辑图源：[`图表/RFG-SAC算法流程图.mmd`](图表/RFG-SAC算法流程图.mmd)

### 6.1 两种 fragment ID，不能混淆

为了既可审计又能泛化，fragment 需要两个身份：

1. `instance_fragment_id`：绑定某次 episode 的真实 applied path、起止时间、agent capability、observation mode、姿态/FoV 区间、timing model 和 source observation。只有它能决定一份 receipt 是否可用于监督。
2. `fragment_type_signature`：去掉 episode/agent 具体 ID，保留拓扑角色、相对几何、视点类型、高度带、持续时间、通信/风险特征。它只供网络表示学习，不能单独授权把一条路线的 reward 复制给另一条路线。

这能防止“embedding 看起来相似，所以假装执行结果相同”的投机做法。

### 6.2 候选—片段图

每个决策时刻建立二部/超图：

- candidate nodes：完整联合路线候选；
- fragment nodes：每架无人机的 transit、turn、viewpoint、observation、hold、return 等片段；
- membership edges：候选包含哪些 fragment、次序和时间窗；
- interaction edges：两 fragment 的空间时间冲突、重复观察、通信互补、容量耦合。

C²-Explorer 的 connectivity task units 或 MARVEL 的 waypoint-heading candidates 可以生成初始候选。realised-QD archive 也可提供候选，但不是唯一来源。

### 6.3 学什么

第一版保留 target networks，避免一开始同时押注 QDHUAC 的 target-free 风险。共享 trunk 后输出：

- `Z_task(f | x)`：片段 task return 的分布或 quantiles；
- `Z_psi(f | x)`：realised behavior/SF outcome 的分布；
- `Z_cost(f | x)`：碰撞、能量、通信、超时等 cost 分布；
- `Z_duration(f | x)`：实际持续时间分布；
- `R_int(f_i,f_j | x)`：无法由片段相加解释的 pairwise/team interaction residual。

旧 `behavior_preferences` 从冻结配置改成运行时公开输入 `w_t`。公开 budget `b_t` 也进入选择器，但 target process、fault truth 和私有目标绝不进入。

候选的保守评分可写为：

```text
Score(c)
  = LCB_delta[sum task fragments + interaction residual]
  + w_t^T LCB_delta[sum realised-SF fragments]
  - lambda_t^T UCB_delta[sum cost fragments]
  - eta * E[duration(c)]
```

并要求：

```text
P(cost_j(c) <= remaining_budget_j | public history) >= 1 - delta_j
```

hard illegal candidate 仍由 mask/guard 直接拒绝，不能由概率分数放行。

### 6.4 一次 receipt 到底更新什么

执行候选 `c*` 后：

1. 校验 ActionToken digest、episode hash、实际起止时间和 applied trace；
2. 将 native receipt 切分/对齐到实际完成的 fragment intervals；
3. observation fragment 额外校验 FoV、LOS、dwell、surface orientation 和 `source_observation_id`；
4. 只更新 `c*` 中确实完成的 fragment distributions；
5. 其他候选如果包含同一个 `instance_fragment_id`，可共享该 fragment 的监督；
6. 其他候选未执行的 fragment、不同姿态的 observation 或不同时间上下文不获伪标签；
7. candidate-level selected return 仍用于校准 interaction residual；
8. 校验失败则不学习，写入 failure ledger。

旧方法中“同一 receipt 又训练 critic、又直接把执行动作概率推高/压低”的投影在 RFG 主归因分支中先隔离关闭，以避免重复计权；其原实现保留为锁定的兼容基线和消融，不直接删除。若后续证据表明它有独立价值，应先解决双计权归因，再通过预注册调整复验决定怎样接回。

### 6.5 伪代码

```text
for each decision t:
    x_t <- public observation + public budget + receipt history
    C_t <- candidate generators(x_t)
    G_t <- build_candidate_fragment_graph(C_t)
    mask <- hard_legality_and_return_feasibility(C_t)

    for candidate c in C_t:
        outcome_dist[c] <- compose_fragment_distributions(G_t, c)
        score[c] <- conservative_preference_budget_score(outcome_dist[c])

    c_star <- masked_entropy_policy(score, mask)
    token <- issue_action_token(c_star)
    receipt <- native_execute(token)

    verified <- verify_and_segment(receipt, token)
    if verified.failed:
        append_failure_ledger(verified)
        continue

    update_executed_fragment_heads(verified.fragments)
    update_selected_candidate_interaction_residual(receipt)
    update_realised_archive_if_enabled(receipt)
```

### 6.6 它与 BCRR 的区别

| RFG-SAC | BCRR |
| --- | --- |
| 学路线/观察执行片段的 outcome 和复用 | 学 agent 删除后的责任重组 |
| fragment 来源于 ActionToken/applied trace/receipt | responsibility 是区域、高度、relay、工作负载等任务对象 |
| 可在无故障 exploration 上成立 | 必须有成员变化、health belief、orphan repair |
| 主问题是昂贵执行的安全经验复用 | 主问题是 deletion stability/reallocation regret |
| 当前推荐 M0 | 当前继续旁线，不恢复 active |

## 7. 旧组件如何处理

| 旧组件 | 新处理 | 是否是创新 |
| --- | --- | --- |
| ActionToken | 保留，增加 fragment membership/interval manifest | 否，证据设施 |
| native receipt | 保留，增加 fragment-level outcome/provenance | **主机制的必要证据门，但 receipt 本身不是新发明** |
| task twin critics | 重构为 shared trunk + fragment/candidate residual heads | 否 |
| SF critics | 保留为 realised behavior outcome head；先做 mean，再做 distributional 消融 | 否 |
| cost critics | 保留，改成 calibrated distribution/UCB 候选 | 否 |
| static behavior preference | 主分支改成公开运行时 preference input；旧静态版本保留为兼容基线 | 否，STEP 已覆盖 |
| mean-pool candidate scorer | 主分支改成 candidate-fragment relation encoder；mean-pool 保留为相邻消融 | 否，图/attention 已有；新点在证据门控更新 |
| receipt direct actor projection | 主归因分支隔离关闭；旧实现保留为兼容基线/消融 | 否；用于诊断并避免双计权 |
| realised-QD | 固定 QD+RL 主链；M0 起重构 archive/emitter/descriptor/realised feedback；no-QD 只作诊断 | 类别本身不是创新，具体机制改进可验证 |
| full joint route elite | 可继续保存，但同时登记 fragment manifest | 否 |
| target networks | M0/M1 保留 | 否；QDHUAC-style target-free 后置消融 |
| persistent worker/vectorization | 实现 | 否，效率设施 |

## 8. 新颖性边界：能说什么，不能说什么

### 8.1 当前唯一可写成假设的贡献

> 提出一种 receipt-grounded candidate-fragment backup：通过严格 provenance 只复用真实执行的共享片段，并以显式 interaction residual 与未观测不确定性阻止整候选伪标签传播。

只有在 matched-budget 实验中，它相对下列简单解释仍有独立收益，才可升级为正式贡献。

### 8.2 不能说的主张

- 首次把 SAC/QD/SF 用于多无人机；
- 首次用图或 Transformer 处理动态候选；
- 首次做 preference-conditioned RL；
- 首次用 distributional critic 或 high UTD 提高 QD 样本效率；
- 首次用 action similarity 修正 target；
- 首次用 execution fidelity/receipt 校准规划；
- 首次处理有限 FoV、无通信、预算或故障；
- 首次做质量自适应多 UAV 重建、稀疏工作量重分配或全局失衡修正；
- 首次用 conflict graph/LNS 处理大机群三维时空路线冲突；
- 首次把路线拆成 options/fragments；
- 首次做 counterfactual/hindsight experience reuse。

### 8.3 为什么“精确检索为 0”仍不等于创新已保证

arXiv 和 GitHub 对 `Receipt-grounded Fragment-Graph`、`RFG-SAC`、`shared route fragments + reinforcement` 等精确组合均返回 0。这只能说明当前关键词快照没有直接命中。等价工作可能使用：factored MDP、compositional value、option reuse、partial trajectory replay、counterfactual credit assignment、subtrajectory relabeling 等不同术语。

在投稿前还必须做：

- Semantic Scholar/OpenAlex 引用图的前向/后向查重；
- C²-Explorer、VORL、MARVEL、MIQD、DiSPO、HER、options/factored RL 的引用链；
- IEEE/ACM proceedings 的正式 2026 元数据更新；
- 仓库、supplement、OpenReview 和作者主页复核。

## 9. 理论可以做到什么程度

用户不投顶刊顶会，可以不把大定理当硬门槛，但不能把标准结论包装成原创。

可做一个诚实的辅助命题。假设候选回报满足：

```text
G(c) = sum_{f in c} g(f) + r_int(c)
```

其中 `g(f)` 是 fragment outcome，`r_int(c)` 是非加性交互残差。若 fragment receipt 对已执行片段是条件无偏的，且：

```text
|r_int(c) - r_hat_int(c)| <= epsilon_int(c)
|g(f) - g_hat(f)| <= epsilon_f
```

则候选组合误差可由：

```text
|G(c) - G_hat(c)|
  <= sum_{f in c} epsilon_f + epsilon_int(c)
```

控制。这个界本身只是加法误差分解，不足以当强理论创新。真正有用的是用它定义何时禁止复用：时间上下文不一致、source observation 不一致或 interaction bound 过大时，fragment edge 必须断开。

## 10. 外部 benchmark 路线

### 10.1 第零层反证：SDLW/IR-SIM，检查复杂方法是否有必要

用途：在 open、rooms/corridors 和 cluttered 三类现成 arena 中，用无通信、极少传感、常数计算量的控制器建立廉价下限。

- 锁定 `williamleong/sdlw@7d2fbbf...` 和 IR-SIM `2.9.0`；
- 运行仓库 pytest，再冻结 team size、seed、duration 和三类 arena 的 sweep；
- 比较 coverage AUC、collision、distance 和 wall-clock；
- SDLW 不产生候选路线，因此不是 RFG-SAC 的训练母体，而是“根本不需要复杂 RL”的 kill baseline。

如果它在相同传感与计算预算下已解释绝大多数性能，自有方法必须缩小适用条件，不能用更多传感器或 planner calls 偷换比较。

### 10.2 第一层：本地 MARVEL，快速带场景验证

用途：便宜地验证可变候选、有限 FoV、不同 team size 和 fragment sharing。

- 官方仓库：`marmotlab/MARVEL@318c2a...`，MIT；
- 本地快照：`E:/github_repos/MARVEL-main`；
- 现有代码是 graph/discrete SAC，动作是局部 graph waypoint/heading；
- 先从相邻 waypoint、共享 graph edge、相同 heading-bin 定义 fragments；
- training maps 与 test maps 明确分开，固定其中一组为未调参 holdout。

MARVEL 是 2025 论文，不作为“2026 方法论文”主证据；它是 Dec-MARVEL 2026 明确继承的可复现 benchmark/母体，符合“2026 方法引用的可复现 benchmark”条件。

### 10.3 第二层：C²-Explorer/MARSIM，三维场景验证

用途：验证真实 3D topology、task units、B-spline route、通信范围和候选 tour 的共享片段。

- development：预注册使用两个场景；
- holdout：在调参前冻结第三个场景，或另冻结未参与设计的 `.pcd` 场景族；
- candidate generator：从 C² 的 CVRP/TSP 输出及受控扰动产生 joint tours；
- exact fragment：connectivity graph edge + viewpoint/observation primitive + timing interval；
- strong baselines：原 C²、RACER、FAME、旧 RB-SF-SAC。

不能把 C² 的 43.1%/33.3% 改进当成我们自己的结果；必须重新运行相同 commit、相同场景和相同预算。

### 10.4 结构压力测试：4DPlanning

用途：不用它证明未知环境搜索效果，只检验完整联合路线在动态三维城市中的组合规模、共享时空片段和非加性交互。

- 锁定 `amathsow/4DPlanning@dd3cb7d...`；
- 使用其 temporal NFZ、异构 UAV、round-trip 和城市 scenario；
- 从 SFIPP-ST/DTAPP-IICR 输出中构造候选—片段 manifest，比较 exact spatial fragment 与 time-aware fragment；
- 用 conflict graph 标注不能相加的 agent-agent/route-route interaction；
- 报告图构建时间、共享比例、冲突漏检、组合误差和随 agent 数的内存/时间。

这里不使用 coverage 或 target recall 作结论，因为 4DPlanning 是已知任务的 preflight planning。若只靠其 conflict graph/LNS 就解决问题，RFG-SAC 的学习部分没有必要。

### 10.5 第三层：AeroCityBench

只有 Paper I 冻结后才进入：

1. `exploration-3d` public train/validation；
2. `geometry-search-3d` public train/validation；
3. 冻结容器后 blind submission；
4. resilience 最后加入，且只能由 health evidence 感知。

## 11. 必须击败的基线和消融

### 11.1 算法 kill baselines

1. 原始 RB-SF-SAC；
2. RB-SF-SAC + Transformer/set encoder only；
3. RB-SF-SAC + dynamic preference only；
4. RB-SF-SAC + distributional critics only；
5. QSIM-style learned-similarity target，但无 exact provenance；
6. exact fragment graph，但禁止跨 candidate receipt reuse；
7. RFG-SAC，无 interaction residual；
8. RFG-SAC，完整机制；
9. oracle counterfactual fragment outcomes，只作上界；
10. C²-Explorer / MARVEL 原方法，以及任务适用时的 SDLW；
11. 4DPlanning 原 planner/conflict graph，只在预飞路线压力测试中比较；
12. no-QD RFG-SAC；
13. planned-QD、realised-QD 与普通 ensemble。

### 11.2 公平预算

每个方法同时记录并尽量匹配：

- 原生 environment transitions；
- physics/sensor steps；
- actor/critic gradient updates；
- planner/CVRP/TSP calls；
- candidate 数及生成预算；
- archive evaluation/re-evaluation 次数；
- 参数量、replay 容量、worker 数；
- CPU/GPU/显存；
- wall-clock 与能耗；
- 失败、timeout 和丢弃 transition 数。

“环境步数少”但 GPU 更新多十倍、总 wall-clock 更长，不算加速成功。

### 11.3 指标

机制指标：

- shared-fragment ratio；
- verified receipt utilization；
- fragment/candidate calibration error；
- interaction residual magnitude；
- negative transfer rate；
- samples-to-threshold；
- wall-clock-to-threshold。

外部 exploration 指标：

- coverage AUC、completion time、path length；
- sensing overlap、replanning/switch count；
- collision、visibility violation、return feasibility；
- 跨 `N={2,4,8}` 和通信条件的泛化。

AeroCityBench 正式指标：

- `confirmed-recall AUC` 为主质量指标；
- safety 为硬约束；
- final recall、time-to-first-confirmation、能量、通信、切换成本为 secondary；
- resilience 另报告 paired loss 和恢复过程，不能混成单一总分。

## 12. 预注册假设和停止条件

### H1：候选共享结构真实存在

在预注册候选生成预算下，合法候选间有足够的 verified shared fragments，而不是几乎完全独立。

停止条件示例：跨任务共享比例长期低于预注册下限（pilot 可用 15% 作为候选值），且去重/图构建成本超过可复用监督价值。

### H2：片段组合误差可控

加入 interaction residual 后，candidate outcome calibration 明显好于简单 fragment sum，且不差于完整候选 critic。

调整触发条件：交互残差占 outcome 尺度过大，或在 topology/通信 shift 下系统性失准。此时定位 fragment 粒度、residual 建模与适用条件，调整后复验，不自动停止 RFG。

### H3：receipt reuse 有独立收益

相同环境 interactions、相同 updates 和候选预算下，RFG-SAC 比“同图但不传播 receipt”更快达到相同 held-out performance。

调整触发条件：Transformer、distributional critic 或更多 updates 当前解释全部提升。此时先审计 matched budget、共享率和收益归因，再修改 RFG 与 critic/replay 的耦合并复验。

### H4：没有伪标签和安全代价

provenance 校验后的 negative transfer 不增加，硬安全违规不高于基线。

正确性暂停条件：任何未执行后缀、不同 source observation 或不一致时间上下文获得训练标签。立即 `PAUSE_CURRENT_RUN`，清理污染数据、修复 provenance 并从干净 checkpoint 重跑；不允许靠调权重掩盖，也不等于停止 RFG 路线。

### H5：QD 当前实现是否真正产生可用多样性

扣除 archive 构建、重评估、存储和选择成本后，realised-QD 应在 archive 多样性、质量、selection gain/regret 和任务收益中表现出至少一个明确机制价值。

调整条件：no-QD 与 QD 相当时，先验证场景难度/丰富度、目标合法性与机会、任务可解性、指标动态范围、预算权限和统计功效；这些层通过后，再定位 descriptor、emitter、archive、selector 或 realised feedback。未能区分时登记 `ATTRIBUTION_UNRESOLVED`；完成首个多轮预注册调整周期后仍未解决，则暂停扩大实验、保留全部证据并提交用户审查，不自动冻结、删除或回退。

## 13. 实施顺序：先小后大

### M0：QD/RFG 双轨形式化和 toy，不训练 Isaac

1. 冻结最小 `qd-archive-v0` 与 fragment schema、instance/type 双 ID 和 interaction schema；
2. 重构 planned/realised descriptor、cell/admission、emitter、replacement 和最小 RL selector；
3. 构造有精确 counterfactual truth 的小图环境并写共享合法/非法反例；
4. 实现 Q0/Q1/Q2、whole/similarity/no-reuse/exact/oracle 对照；
5. 同时测 archive 五组指标、bias、calibration、negative transfer 和计算开销；
6. 扩大 QD-RL、options/factored RL/counterfactual replay 查重。

### M1：MARVEL 快速 pilot

先运行 realised-QD + RB-SF-SAC 最小闭环与 RFG 相邻版本；不同时堆 full quantile/high-UTD。证明 archive、selector、fragment contract 和跨 candidate reuse 的各自作用，再逐个加后端机制。

同时在 SDLW/IR-SIM 冻结三个 arena 的简单基线，并在 4DPlanning 的小规模城市场景只做 candidate-fragment/interaction schema 压力测试；二者都不进入 RFG-SAC 训练回路。

### M2：C²-Explorer/MARSIM

锁定 C² commit、ROS/Ubuntu 版本、三张地图、通信范围和 baseline commands。先 reproduce 原论文相对趋势，再接 adapter；失败时不能偷偷改变原 baseline。

### M3：critic 与 QD 机制消融

realised-QD 已从 M0 存在。M3 逐项测试 distributional、dynamic preference、full-gradient SF、target-free high UTD 和 archive/descriptor/emitter 变体。某项没有收益时先完成有假设的调整与复验；仍未解决只登记当前配置未通过并进入 `USER_REVIEW_REQUIRED`，是否冻结该具体机制由用户确认，不得一次消融删除 QD+RL 主链。

### M4：AeroCityBench public train/validation

只在 benchmark 冻结后开始；先 exploration，再 geometry-search，最后 resilience。

### M5：冻结与 blind evaluation

冻结代码、容器、seed、预算、定理、消融和 failure policy 后提交。blind 结果不用于重写 benchmark。

## 14. 计算加速与“不投机取巧”的边界

允许：

- persistent method worker；
- 同一静态城市多 episode reset，并做 A-B-A state/hash 检查；
- pad+mask、shared trunk、批量 fragment/candidate graph；
- 异步 actor-learner，并限制 policy lag；
- toy/MARVEL/MARSIM/Isaac 多保真筛选；
- 正式传感的冻结 cadence 和事件驱动执行；
- common random numbers 和 paired design；
- QDax/JAX 做低保真 archive/critic 原型。

禁止：

- 删除困难 seed 或失败运行；
- 减少独立地图后用更多 episode 冒充样本量；
- 用距离、私有目标或 oracle fault truth 生成 fragment reward；
- 给未执行路线后缀复制 receipt；
- 低 fidelity elite 不经正式复评直接进入主结果；
- 只报告 environment steps，不报告 wall-clock/硬件/updates；
- 给自有方法更多 planner calls、候选数或预训练数据却不计预算。

## 15. 本轮反复质疑后的总裁决

### 为什么不继续原样做旧方法

旧方法的真实资产是证据链和多头候选 critic；它的薄弱点是完整 joint route、mean pooling、静态偏好和低效 receipt 使用。原样训练很可能得到“复杂但每个部件都已有”的结果。

### 为什么不直接用 2026 新算法替换 SAC

- 用 QDHUAC：主机制已经发表；
- 用 QSIM：相似度 backup 已发表；
- 用 STEP：偏好 Transformer 已发表；
- 用 FG-SFRQL：SF full-gradient 已发表；
- 用 Q-Barrier/risk gate：history/budget candidate shield 已有。

换后端可能提高结果，但只能算工程改进或消融，不能单独保证论文创新。

### 为什么 RFG-SAC 暂时最合理

它从旧方法最难替代的 native receipt 出发，解决昂贵场景中的信息浪费；能在 C²/MARVEL 的真实任务结构上验证；与 AeroCityBench 的 ActionToken、FoV/LOS/dwell/source observation 和多 N 评价自然一致；同时不需要先跳到 BCRR 的责任修复领域。

### 最诚实的结论

RFG 目前是 QD+RL 链内“值得做 M0 的研究假设”，不是“已保证创新的新方法”。若 exact fragment reuse 在首个多轮调整周期后仍无独立收益，只暂停扩大昂贵实验，保留 realised-QD + RL、RFG 分支、执行设施和全部负结果，形成失败归因与下一轮调整选项并进入 `USER_REVIEW_REQUIRED`。是否继续调整、收窄适用条件或冻结某个 RFG 主张由用户决定；在此之前既不能自动砍线，也不能无假设叠模块维持表面新颖性。

## 16. 文献与代码索引

### 16.1 2026 综述/方法

1. Jouannet-Contreras, S.; Figueroa-Flores, C. *Autonomous UAV Route Planning for Coverage Maximization in Environmental Monitoring: A Systematic Literature Review*. CLEI 2026. [arXiv:2607.13054](https://arxiv.org/abs/2607.13054).
2. Yan, X. et al. *C²-Explorer: Contiguity-Driven Task Allocation with Connectivity-Aware Task Representation for Decentralized Multi-UAV Exploration*. 2026. [arXiv:2603.07699](https://arxiv.org/abs/2603.07699).
3. Sarawgi, N. et al. *Preference-Conditioned Reinforcement Learning for Space-Time Efficient Online 3D Bin Packing*. ICRA 2026. [arXiv:2603.07800](https://arxiv.org/abs/2603.07800).
4. Li, Y. et al. *QSIM: Mitigating Overestimation in Multi-Agent Reinforcement Learning via Action Similarity Weighted Q-Learning*. ICAPS 2026. [arXiv:2602.22786](https://arxiv.org/abs/2602.22786).
5. Koohy, B.; Bayne, J. *Distributional Value Estimation Without Target Networks for Robust Quality-Diversity*. GECCO 2026. [arXiv:2604.20381](https://arxiv.org/abs/2604.20381).
6. Shrirao, R.; Priyadarshi, A.; Diddigi, R. B. *Full-Gradient Successor Feature Representations*. submitted to CDC 2026. [arXiv:2604.00686](https://arxiv.org/abs/2604.00686).
7. Cho, J. et al. *Dec-MARVEL: Decentralized Multi-Agent Exploration without Communication under Budget Constraints*. 2026 preprint. [arXiv:2607.09060](https://arxiv.org/abs/2607.09060).
8. Kim, T. et al. *SEAMLiS: Visibility-Aware Safety for Perception-Limited Multi-Robot Exploration*. 2026 preprint. [arXiv:2607.09959](https://arxiv.org/abs/2607.09959).
9. Sportich, B. et al. *Quality-Adaptive Multi-UAV 3D Reconstruction with Sparse Workload Redistribution*. 作者仓库称 IROS 2026 accepted. [arXiv:2607.24233](https://arxiv.org/abs/2607.24233).
10. Leong, W. L.; Teo, S. H. R. *Decentralized Scalable Exploration via Emergent Adaptive Lévy Walks on Minimal-Sensing Platforms*. IROS 2026 accepted. [arXiv:2607.25195](https://arxiv.org/abs/2607.25195).
11. Sow, A. et al. *Multi UAVs Preflight Planning in a Shared and Dynamic Airspace*. AAMAS 2026 accepted. [arXiv:2602.12055](https://arxiv.org/abs/2602.12055), DOI [`10.65109/KPWJ5508`](https://doi.org/10.65109/KPWJ5508).
12. Liu, N. et al. *VORL-EXPLORE: A Hybrid Learning Planning Approach to Multi-Robot Exploration in Dynamic Environments*. 2026 preprint. [arXiv:2603.07973](https://arxiv.org/abs/2603.07973).
13. Kwon, M. et al. *Latent Q-Barrier Shielding for Safe In-Context Reinforcement Learning*. 2026 preprint. [arXiv:2605.25267](https://arxiv.org/abs/2605.25267).
14. Liu, Y. et al. *Action-Conditioned Risk Gating for Safety-Critical Control under Partial Observability*. 2026 preprint. [arXiv:2605.14246](https://arxiv.org/abs/2605.14246).
15. Wang, H. et al. *GEM: Guided Expectation-Maximization for Behavior-Normalized Candidate Action Selection in Offline RL*. 2026 preprint. [arXiv:2603.23232](https://arxiv.org/abs/2603.23232).

### 16.2 不能省略的较早近邻

- Zhu, C. et al. *Distributional Successor Features Enable Zero-Shot Policy Optimization*. 2024. [arXiv:2403.06328](https://arxiv.org/abs/2403.06328). 它说明 distributional SF 不是 2026 新概念。
- Qin et al. *A survey on Quality-Diversity optimization: Approaches, applications, and challenges*. *Swarm and Evolutionary Computation*. DOI [`10.1016/j.swevo.2025.102240`](https://doi.org/10.1016/j.swevo.2025.102240). OpenAlex 当前记录为 2025-11-28 online；不能仅凭卷期把它模糊写成“2026 首发”。
- Chiun et al. *MARVEL*. ICRA 2025. [arXiv:2502.20217](https://arxiv.org/abs/2502.20217). 作为 Dec-MARVEL 的开源 benchmark 母体，不作为本轮 2026 方法主证据。

## 17. 检索数据库、endpoint 与原始响应片段

本节是 `paper-lookup` 复现记录。搜索结果是 2026-07-29 快照，不是永久结论。

### 17.1 arXiv API

主要 endpoint：

```text
https://export.arxiv.org/api/query?id_list=2603.07699
https://export.arxiv.org/api/query?id_list=2603.07800
https://export.arxiv.org/api/query?id_list=2602.22786
https://export.arxiv.org/api/query?id_list=2604.20381
https://export.arxiv.org/api/query?id_list=2607.09060
https://export.arxiv.org/api/query?id_list=2607.09959
https://export.arxiv.org/api/query?id_list=2607.24233
https://export.arxiv.org/api/query?id_list=2607.25195
https://export.arxiv.org/api/query?id_list=2602.12055
https://export.arxiv.org/api/query?id_list=2605.25267
```

关键 XML 片段的等价摘录：

```xml
<entry>
  <id>http://arxiv.org/abs/2603.07699v1</id>
  <title>C^2-Explorer: Contiguity-Driven Task Allocation with Connectivity-Aware Task Representation ...</title>
  <published>2026-03-08T15:54:33Z</published>
  <summary>... constructs a connectivity graph ... contiguity-driven allocation ...</summary>
</entry>
```

新增核验的关键字段：

```xml
<id>http://arxiv.org/abs/2607.24233v1</id>
<title>Quality-Adaptive Multi-UAV 3D Reconstruction with Sparse Workload Redistribution</title>
<published>2026-07-27T10:10:31Z</published>

<id>http://arxiv.org/abs/2607.25195v1</id>
<title>Decentralized Scalable Exploration via Emergent Adaptive Lévy Walks on Minimal-Sensing Platforms</title>
<arxiv:comment>Accepted ... IROS 2026 ...</arxiv:comment>

<id>http://arxiv.org/abs/2602.12055v1</id>
<title>Multi UAVs Preflight Planning in a Shared and Dynamic Airspace</title>
<arxiv:comment>AAMAS 2026 accepted paper</arxiv:comment>
<arxiv:doi>10.65109/KPWJ5508</arxiv:doi>
```

```xml
<entry>
  <id>http://arxiv.org/abs/2602.22786v1</id>
  <title>QSIM: Mitigating Overestimation in Multi-Agent Reinforcement Learning via Action Similarity Weighted Q-Learning</title>
  <comment>... Accepted to ... ICAPS 2026</comment>
</entry>
```

精确查重 endpoint 使用：

```text
https://export.arxiv.org/api/query?search_query=all:%22Receipt-grounded%20Fragment-Graph%22
https://export.arxiv.org/api/query?search_query=all:%22shared%20route%20fragments%22%20AND%20all:%22reinforcement%20learning%22
```

两者 `<opensearch:totalResults>` 均为 `0`。这只记录精确词零结果。

### 17.2 OpenAlex

查询 endpoint：

```text
https://api.openalex.org/works/https://doi.org/10.1016/j.swevo.2025.102240
https://api.openalex.org/works?search=Preference-Conditioned%20Reinforcement%20Learning...
```

关键 JSON 片段：

```json
{
  "id": "https://openalex.org/W4416795735",
  "doi": "https://doi.org/10.1016/j.swevo.2025.102240",
  "display_name": "A survey on Quality-Diversity optimization: Approaches, applications, and challenges",
  "publication_year": 2025,
  "publication_date": "2025-11-28",
  "type": "article"
}
```

对多篇 2026 新预印本的 title search 返回空 `results`；这反映索引滞后，不能据此否定论文存在，故以 arXiv 原记录为准。

### 17.3 Semantic Scholar Graph API

查询 endpoint：

```text
https://api.semanticscholar.org/graph/v1/paper/ARXIV:2603.23232?fields=title,year,venue,externalIds,authors
https://api.semanticscholar.org/graph/v1/paper/ARXIV:2605.13269?fields=title,year,venue,externalIds,authors
```

成功响应关键片段：

```json
{
  "paperId": "7747b871bcb17c80cfc1b38239b6874ad1be7c33",
  "externalIds": {"ArXiv": "2603.23232", "DOI": "10.48550/arXiv.2603.23232"},
  "title": "GEM: Guided Expectation-Maximization for Behavior-Normalized Candidate Action Selection in Offline RL",
  "venue": "arXiv.org",
  "year": 2026
}
```

其余多次请求返回 HTTP `429 Too Many Requests`，包括 `ARXIV:2603.07800`、`2605.14246`、`2602.22786`、`2604.20381`、`2606.08735`。本轮没有把 429 当成“无论文”。

### 17.4 Crossref REST API

查询 endpoint：

```text
https://api.crossref.org/works?query.bibliographic=2603.07699&rows=3
https://api.crossref.org/works?query.bibliographic=2604.20381&rows=3
https://api.crossref.org/works/10.1016%2Fj.swevo.2025.102240
```

批量查询返回 HTTP `429 Too Many Requests`；DOI 直查未返回可稳定解析的完整日期字段。本轮对 2026 预印本的接收状态采用 arXiv comment 和作者仓库双证据，并明确区分 accepted、conditional、submitted 和 preprint。

### 17.5 GitHub REST API

仓库核验 endpoint 示例：

```text
https://api.github.com/repos/Robotics-STAR-Lab/C2-Explorer
https://api.github.com/repos/Robotics-STAR-Lab/C2-Explorer/commits?per_page=1
https://api.github.com/repos/nikitasarawgi/step-bpp
https://api.github.com/repos/MaoMaoLYJ/pymarl-qsim
https://api.github.com/repos/tkkim-robot/seamlis
https://api.github.com/repos/Chroma-CITI/QUARTZ
https://api.github.com/repos/williamleong/sdlw
https://api.github.com/repos/amathsow/4DPlanning
```

关键 JSON 等价摘录：

```json
{
  "full_name": "Robotics-STAR-Lab/C2-Explorer",
  "default_branch": "main",
  "license": {"spdx_id": "Apache-2.0"}
}
```

```json
{
  "full_name": "nikitasarawgi/step-bpp",
  "license": {"spdx_id": "MIT"}
}
```

GitHub repository search 对 `Receipt-grounded Fragment-Graph` 和 `RFG-SAC` 返回 `total_count: 0`。同样，这不是最终新颖性证明。

新增仓库的 GitHub REST 请求在本轮后段触发 HTTP `403` secondary/rate limit，因此没有把 403 当作仓库缺失。改用公开 commit Atom feed、raw README/LICENSE 和 codeload 快照交叉核验：SDLW HEAD 为 `7d2fbbf...`，有 MIT `LICENSE`、23 个文件、pytest/CI；4DPlanning HEAD 为 `dd3cb7d...`，README 有完整复现实验入口但锁定 commit 根目录没有常见 LICENSE 文件；QUARTZ HEAD 为 `7c6dd36...`，codeload 中只有一个 `README.md`。

## 18. 相关本地证据

- AeroCityBench 权威边界：`aerocity-bench/docs/权威科研执行计划.md`
- 当前 active 方法边界：`aerocity-method/docs/新对话权威交接书.md`
- MIQD/QSIM/代码审计：`aerocity-method/docs/MIQD强化学习改进与开源近邻审计_2026-07-29.md`
- 旧实现：`md_qd_swarm/src/md_qd_swarm/method/rb_sf_sac.py`
- 本轮匿名推理：`aerocity-method/reason/旧方法2026算法创新裁决_20260729/rounds.md`
- 本轮裁决：`aerocity-method/reason/旧方法2026算法创新裁决_20260729/verdict.md`

## 19. 下一步只做什么

下一步不是长时间训练。RFG 已作为链内假设写入权威交接书，当前只做五项：

1. 写 `qd-archive-v0`、planned/realised descriptor、replacement 与 duplicate 单测；
2. 写 fragment schema 和合法共享/禁止共享的 10--20 个单元测试；
3. 做 exact counterfactual toy 与 Q0/Q1/Q2/B5/A0/A1/O0 最小矩阵；
4. 锁 MARVEL/C²/SDLW/4DPlanning 的 commit、环境和 baseline commands，形成第三方 manifest；
5. 扩展 QD-RL、options/factored RL/counterfactual replay 的同义词与引用图查重。

正确性问题必须先暂停并修复；性能弱先进入 M0-V/M2 多层归因，再对确认的载体或算法问题执行首个多轮调整周期。该周期不是修改上限；是否扩大 RFG 昂贵实验由复验和用户审查决定，不能写成自动停止或降级。

## 20. 2026-07-31 机器合同复核

本轮已经把审查中指出的三个 fail-closed 边界落到 `aerocity_method`：

1. `FragmentReceipt` 和 `FragmentReplayRecord` 的 outcome/cost/label payload 经过 public-boundary privacy walk，target、fault、oracle 和 evaluator-private 字段不能进入 replay supervision；
2. `receipt_to_replay` 为每个已执行片段生成公开 `execution_signature`，并将 fragment type、context hash、时间窗、pose/context bucket 和 observation binding 纳入兼容条件；`FragmentReplayBuffer.sample_compatible` 对上下文做精确匹配，legacy record 缺少签名时 fail closed；
3. `CandidateValueEstimate` 明确区分 additive estimate、interaction residual 和 uncertainty；缺失 residual 或超过不确定性阈值时不能声称完整 candidate value。

这些改动和新增单测只证明 schema、隐私隔离、来源一致性和 toy 反例可以被机器拒绝；它们没有证明 RFG 相对 route replay、plain subtrajectory replay 或 graph-no-reuse 的真实收益。论文仍必须执行等 native rollout、等 update、等 GPU/wall-clock 的 matched-budget 消融，并在 topology/communication/visibility shift 上复验。当前裁决保持：`RFG = M0 candidate / NOT_EVALUATED`，主线最稳健贡献仍是 `Q x R` 因子化有效性研究。
