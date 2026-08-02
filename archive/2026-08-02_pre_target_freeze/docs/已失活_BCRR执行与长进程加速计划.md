# 已失活：BCRR 执行与长进程加速计划

> **失活通知：** 本文件中的 BCRR M1--M5、阶段顺序和训练命令不得继续执行。当前由 `自有方法权威科研执行计划.md` 覆盖：`realised-QD + RL` 是固定主链，RFG 是链内改进。本文只保留持久 worker、静态 layout reset、pad+mask、shared trunk、异步 learner 和多保真等通用加速原则；不得用加速删减 QD、传感真实性或公平预算。

版本：`bcrr-execution-v1`

日期：2026-07-29

状态：`已失活 / 历史计划 / 仅保留通用加速原则`

## 1. 加速原则

目标不是少做实验，而是把昂贵 fidelity 放在真正需要物理证据的阶段。算法语义、信息权限、三维观测、故障不可见性、独立地图数、基线预算和最终原生复评不得因加速而改变。

每项加速必须回答三个问题：是否改变了方法可见信息；是否改变了成功/失败定义；是否只对自有方法有利。任一答案不清楚即不得进入正式实验。

## 2. 旧长进程的真实瓶颈

本地代码审计显示：

- `native_isaac_session.py` 虽保持 Kit 进程，但每个 job 调用 `_clear_simulation()`、`new_stage()`，重新组合场景、SimulationContext、目标、无人机和相机。
- `method/process_boundary.py` 在 proposal、archive preview 和 update 路径反复 `subprocess.run()`，每次涉及 Python 启动、sanitized environment、JSON 落盘和 checkpoint staging。
- `method/rb_sf_sac.py::update()` 对 transition 使用 Python 循环，逐条重建 tensor，并对 task/SF/cost 的 twin critics 重复 forward。
- `method/neural_selector.py` 用 Python list replay 与 `random.sample`，每个 outcome 后做小批同步更新，GPU 利用率和 actor/collector 重叠不足。
- `CURRENT_VALIDITY_STATUS.md` 显示 12 个物理 horizon 实际执行 289.77/300 s；单次飞行校准的物理时间 10.25 s、执行主体 9.65 s，而 Isaac shutdown/log return 明显更慢。物理 episode 与基础设施 overhead 必须分开优化和报告。

因此当前最大的潜在节省来自进程/场景生命周期和批处理，不是削减地图、目标、相机语义或盲测 seed。

## 3. 四级 fidelity 流水线

### L0：可穷举 toy graph

用途：定义 responsibility、deletion projection、orphan、repair、switching cost、通信断裂反例和 theorem proof obligation。

允许：小图穷举、整数规划 oracle、符号/数值反例。

不允许：用 toy 结果声称无人机性能或感知有效。

### L1：JAX/QDax 动力学抽象

用途：MIQD-compatible 复现、QD emitter、变量 N、code repertoire、fragment credit 和资源消融。优先使用 QDax 的 `jit/vmap/lax.scan` 和大 batch；MA-QDax 只作为旧接口参考。

必须记录：固定 commit、license、XLA 编译时间与 steady-state 时间分开、batch size、device、环境 interactions 和内存。

### L2：三维 kinematic/geometry-only 搜索

用途：大规模训练 health-conditioned set-policy、责任分配和 fault/communication context；保留三维 FoV、LOS、dwell、可见机会和运动时间，但不进行全频渲染/刚体仿真。

准入条件：与 L3 在冻结 pilot 上比较任务排序、碰撞/不可达判定、可见性和故障后策略排序。若 fidelity bias 改变方法名次，L2 只能做 warm-start，不能做候选淘汰。

### L3：原生 Isaac

用途：动力学、控制、RGB-D/传感时序、碰撞、能量、安全 guard、最终独立重评估和论文正式结果。

正式 elite、正式 baseline 与盲测 checkpoint 必须在同一 L3 合同下独立运行。低 fidelity 分数不能直接进入正式 archive 或结果表。

## 4. 基础设施加速

### 4.1 持久方法 worker

把每决策 `subprocess.run()` 改成长驻隔离进程，通过 pipe/socket 发送 schema-validated 消息。sanitized environment、import 和模型加载只执行一次；每条消息仍校验 schema、request hash、canary、policy ABI 和结果 hash。

checkpoint 按 episode、训练 batch 或显式 durability interval 原子保存，不再为每个 action 复制整个权重。崩溃时从最近已绑定 checkpoint 恢复，失败 attempt 仍进入 ledger。

准入测试：冷启动与 steady-state 延迟分别报告；故意注入私有 canary、stale request、错 checkpoint、worker crash 和消息重放，必须 fail closed。

### 4.2 静态场景持久化与动态层 reset

同一 `CitySpec/layout` 只加载一次，在其上执行多组合法 `EpisodeSpec`。只重置目标状态、无人机状态、通信、故障、传感器缓存和动态障碍；达到冻结 batch 上限后 recycle worker。

必须通过 A-B-A reset：A 首跑、B 首跑、A 重跑的初始 state hash、contact buffer、sensor frame index、RNG stream、active prim/collider census 和第一步观测一致。只隐藏旧 prim 而不清理 collider/contact buffer 禁止使用。

### 4.3 同布局向量化环境

在一个已加载静态 layout 上克隆 2/4/8 个动态 episode env，先做显存、renderer、同步和吞吐 pilot，再冻结并行度。不能假设“env 越多越快”；相机和 RTX 可能成为瓶颈。

统计上，多次 EpisodeSpec 不等于独立 layout。论文必须分别报告 layout ancestor 数与 episode 数，置信区间按 layout/scene cluster 处理。

### 4.4 事件驱动传感

物理控制继续保持正式频率；RGB/depth 可按 sensing profile 在 observation/dwell 或冻结的传感 cadence 触发。transit 期间的低频感知只能在所有方法共享且安全/避障语义不变时采用。

禁止用“进入目标半径自动发现”替代 FoV + LOS + dwell/confirmation。可保留一个 range-oracle diagnostic track，但不能与正式 perception-aware track 混报。

## 5. 学习与 QD 加速

### 5.1 完全向量化变长 batch

- 将 agent、responsibility、candidate 和 fragment pad 到 batch 内最大长度，使用显式 mask；
- 一次构造 batch tensor，禁止 per-transition `.tensor()`；
- task/descriptor/cost 使用共享 encoder/trunk + 独立 heads，避免重复编码；
- twin critics 对 batch 并行；target 计算使用 `no_grad`、fused gather 和向量化 duration discount；
- PyTorch 路线评估 `torch.compile`，JAX 路线使用 `jit/vmap/lax.scan`；分别记录编译与 steady-state。

AMP 可用于 actor/encoder 和非关键 critic；dual variables、target accumulation、概率归一化、安全阈值和 receipt 关键数值保持 FP32。任何精度变化必须经过固定 batch 数值误差和策略排序测试。

### 5.2 异步 actor–learner

L1/L2/L3 collectors 与 learner 重叠运行；transition 附带 policy version。冻结最大 policy lag，超期样本拒绝或使用有理论依据的 off-policy correction。

replay 按 team size、删除数 `k`、fault type、communication component、height/support group 和 descriptor cell 分层；采样权重进入 loss 修正，禁止只过采样成功或稀有故障而不校正。

### 5.3 紧凑 repertoire

共享一个 set-equivariant policy；archive 保存 responsibility code、prototype 或 low-rank adapter。禁止每个 cell 保存一套完整 N-agent 网络。

这不是纯工程优化：紧凑 code 是“可组合责任”理论对象。必须比较完整网络 archive、code archive、普通 ensemble 和 no-QD library 的存储、加载、在线选择与性能。

### 5.4 多保真 successive halving

候选依次通过 L0 反例、L1 学习、L2 geometry、L3 原生复评。淘汰只使用预注册 validation，不能查看 blind test。

surrogate/low-fidelity elite 必须带 `provisional` 标签；只有冻结预算下的 L3 独立重评估可以成为正式 elite。保留所有被淘汰候选与失败原因，避免选择性汇报。

### 5.5 共享 warm start

用 frontier、greedy repair、auction 和 centralized oracle 生成公开 demonstration。自有方法和学习基线共享相同 warm-start 数据、网络 encoder 初始条件与训练预算；报告 from-scratch 与 warm-start 两组，防止把专家数据优势算成方法优势。

## 6. 统计效率，不是样本量投机

- nominal/fault 使用同 layout、start、target process 和公共随机流，采用 paired common random numbers；
- 故障条件只改变预注册的 fault stream，其他随机源保持配对；
- 使用分层/混合效应或 scene-cluster bootstrap，不能把同一 layout 上的重复 episode 当独立地图；
- 先用 pilot 估方差和资源，再做功效分析；pilot 不并入 test；
- early stopping 只看 validation，并在训练前冻结 patience、最小效应和最大预算；
- 失败 seed、超时、OOM 和崩溃全部计入分母。

## 7. 资源公平报告

每个方法必须同时报告：

- environment interactions；
- 原生 physics seconds；
- sensing/rendered frames；
- candidate/repair/oracle calls；
- repertoire construction 与 re-evaluation 次数；
- steady-state 与端到端 wall-clock；
- CPU core-hours、GPU-hours、峰值 RAM/VRAM；
- model/adapter/archive bytes；
- timeout、crash、OOM 和 rejected attempt。

MIQD 使用 8 process/112 核的并行设计只能作为参考。我们的结果必须给普通工作站资源，并提供 matched-interactions 与 matched-wall-clock 两种表；任何单独一张“evaluation count”曲线都不够。

## 8. 禁止的“加速”

- 删除困难 seed、缩小 blind test 或读取 target/fault truth；
- 减少独立地图，却用同图大量 episode 冒充样本量；
- 把三维搜索压成二维主实验；
- 用纯距离触发代替正式 FoV/LOS/dwell 传感；
- 只让自有方法使用 warm start、更大网络、更多 actor 或更松 safety guard；
- 用 surrogate 分数直接更新正式 archive；
- 只报告吞吐，不报告编译、启动、重置和失败成本；
- 把 CPU 并行数增加称为算法效率；
- 因训练慢而删除变量 N、成员删除、通信图或 worst-context 测试。

## 9. 当前分阶段执行门

### R0：合同与 profiler

交付：第三方 manifest、固定 MAMuJoCo/BD/预算合同；旧 pipeline 的 startup/reset/render/learn/checkpoint 分项 profile。

通过条件：许可、observation privilege、interactions、updates、archive evaluations、硬件和 wall-clock 都可追溯；加速不能靠减少困难样本或改变任务。

### R1：MIQD-compatible 与向量化内核

交付：MAMuJoCo B0--B4 clean-room 趋势、fragment/MI/neighborhood 消融；QDax archive；向量化 actor-critic 与 replay。

通过条件：先复现趋势再改 target；同 batch 数值一致；加速来自 batch/JIT/persistent worker，而非减少 interactions。

### R2：target-backup 反例与最小改动

交付：max-neighbor optimism toy；`Max-neighbor / Twin-only / Conservative` matched-budget pilot。

通过条件：主机制在不加入 SF、fault、route repair 和额外真值的情况下，独立改善 realised return/calibration 或 descriptor/cost feasibility；否则 `REFORMULATE/STOP`。

### R3：kill baselines

交付：`REDQ-style / TQC-style / QSIM-style / No-QD` 对照，以及 uncertainty、mismatch、staleness、cost 各项消融。

通过条件：收益不能被普通 ensemble-min、quantile truncation、similarity weighting 或更高 UTD 完全解释；所有比较同时报告 sample、compute、memory 与 wall-clock。

### R4：外部 development 与 realised receipt

交付：applied-action/receipt 校正、一个独立外部任务和一个三维搜索开发任务。参与调参的任务全部登记为 development；变量 N/故障只在主机制通过后加入。

### R5：原生 pilot、预注册与 frozen evaluation

交付：L2/L3 fidelity bias、持久 reset、2/4/8 env 吞吐、事件传感、速度与安全校准；冻结算法、预算、seed、消融和停止规则。仅在 benchmark Paper I 冻结后评价 AeroCityBench；锁 container/checkpoint，不读取 blind/private test，不因结果修改 benchmark。

## 10. 下一次允许的代码改动顺序

1. 建立第三方 reuse manifest，锁 MAMuJoCo、MATD3、QDax、DCRL、QDAC、RefQD、REDQ/TQC commit 与 license；
2. 冻结 MIQD-compatible observation/action/fragment-BD 和 B0--B4 复现合同；
3. 实现 MIQD-compatible clean-room baseline，先跑原任务最小复现；
4. 新建 target-backup toy 与 `Max/Twin/Conservative` 机械测试；
5. pilot 通过后才加入 REDQ/TQC/QSIM-style kill baselines；
6. 主机制通过后才重写持久 method worker、向量化 replay/critic 并接入 receipt；
7. 最后才接变量队伍、故障、原生 Isaac 和 frozen AeroCityBench public interface。

当前禁止直接复制整个 `md_qd_swarm` 方法目录、直接跑几天 Isaac、或先做漂亮最终曲线再补理论。
