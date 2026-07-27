# 外部代码、数据与算法复用决策（2026-07-28）

## 结论先行

外部资源可以显著减少**训练数据闭环、候选级 RL 验证和感知预训练**的工程工作，但不能替代本课题的原生证据。我们的论文要证明的是：在隐藏搜救目标、真实 applied route、视觉受限和通信受限下，receipt-grounded realised-QD 与受约束候选级 RL 是否带来独立收益。操作臂、室内导航或第一人称手部数据不能替代这条证据链，也不能用于生成 N4/N5、正式 N2 或主结果。

因此采用三层策略：

1. **立即复用工程模式**：审计式 episode/replay schema、checkpoint lineage、离线数据加载、算法对照和训练监控。
2. **可选复用预训练数据**：只训练不读取私有目标信息的 RGB-D/几何 encoder；必须单独报告，不得把外部数据结果混进从零训练主表。
3. **不复用为主证据**：外部 manipulation / indoor data 的动作、目标语义、传感器、动力学和任务终点与多无人机 SAR 不同，不能直接训练或评价候选选择策略。

本文件是技术与科研范围决策，不是授权记录。所有引入的第三方代码、数据、权重和资产都必须在实际合并前记录上游 commit、许可证/数据条款、作者许可凭证、修改清单和引用；不能因为技术上可运行而省略归属和可复现信息。

## 与论文主线的关系

最终方法仍然是：

```text
public RGB-D / IMU / communication / coarse-prior
    -> public belief + cumulative coverage / height / fleet state
    -> target-free candidate bundle
    -> realised-QD repertoire (descriptor excludes target truth and N5)
    -> masked joint-option actor
    -> ActionToken -> Isaac applied route / frames / contact
    -> evaluator receipt (new N4/N5, safety, communication, cost)
    -> task critic + cost critic + realised successor-feature critic
    -> next-horizon candidate selection and archive update
```

外部资源只能接在 `encoder`、`episode ledger`、`offline warm-start/replay`、`algorithm baseline` 四处。它们不能绕过 evaluator，也不能给 actor 输入 private target manifest、N2 witness、目标 ID、真实目标数或未来帧。

## 资源审计与复用分级

| 资源 | 官方仓库 | 已核对的能力 | 可复用结论 | 禁止误用 | 优先级 |
| --- | --- | --- | --- | --- | --- |
| QDAC | [adaptive-intelligent-robotics/QDAC](https://github.com/adaptive-intelligent-robotics/QDAC) | ICML 2024 的 quality-diversity actor-critic；value 与 successor-feature critics | **算法参考和消融基线核心来源**。复现其 quality/descriptor 分离、SF critic 校准与 archive 评测，在本项目实现 PyTorch candidate-level 版本 | 不能把 planned descriptor 或 private success 伪装成 realised behavior；不把其连续控制结果移植为本项目结论 | P0 |
| OmniDrones | [btx0424/OmniDrones](https://github.com/btx0424/OmniDrones) | Isaac Sim 多旋翼平台；PPO、SAC、MAPPO、HAPPO、MATD3；TensorDict rollout | **强 RL 对照实现参考**。抽取离散 mask、GAE、actor/critic logging、multi-agent batching 的模式；实现 matched-budget masked PPO / discrete SAC / MAPPO baseline | 当前版本依赖 Isaac Sim 4.1 且项目使用 Isaac Lab 链路，禁止直接替换 executor 或混用其动力学结果 | P0 |
| RLDS | [google-research/rlds](https://github.com/google-research/rlds) | episode/step 契约、`is_first/is_last/is_terminal`、EnvLogger、时序对齐 | **训练账本数据模型来源**。以其 episode 语义定义本项目 `ReceiptEpisode v1`，防止跨 horizon tracker/reset、错位 reward 和空失败记录 | 不把 evaluator-private truth 写入 method replay；不强行引入 TensorFlow 到实时 Isaac worker | P0 |
| LeRobot | [huggingface/lerobot](https://github.com/huggingface/lerobot) | episode-aware dataset、断点 checkpoint、rollout 记录、可视回放 | **数据集 writer / checkpoint /回放 UX 参考**。借鉴“已完成 episode 才进入训练集”和可定位回放，不直接依赖其硬件栈 | 操作臂 policy/action schema 不能迁到 UAV 候选索引动作 | P0 |
| robomimic | [ARISE-Initiative/robomimic](https://github.com/ARISE-Initiative/robomimic) | IQL、CQL、TD3-BC、Diffusion Policy，HDF5/离线训练与 rollout | **离线 warm-start 与反事实基线来源**。在 native receipts 足够后实现 discrete CQL/IQL-style candidate scorer 作为离线基线 | 离线 Q 值不能代替 online RL；不能以 demonstrations 中的私有目标真值训练 | P1 |
| DROID policy learning | [droid-dataset/droid_policy_learning](https://github.com/droid-dataset/droid_policy_learning) | RLDS 多数据混训、shuffle buffer、相机标定、episode 训练脚本 | **数据混合与大 shuffle buffer 参考**。复用 epoch/manifest/样本加权思想，确保 checkpoint 真正跨场景累计 | 1.7 TB manipulation 数据和 7-DoF gripper action 与搜索候选不匹配，不能直接训练 actor | P1 |
| EmbodiedScan / MMScan | [InternRobotics/EmbodiedScan](https://github.com/InternRobotics/EmbodiedScan) | egocentric RGB-D、3D box、semantic occupancy、多视图 3D 感知 | **可选 encoder 预训练来源**。只在 detector/geometry encoder 上做冻结或有限微调，并与 scratch encoder 分表 | 室内扫描不证明灾后泛化；类别与城市瓦砾/人员目标不同，不能作为 N5 标签或 SAR test | P1 |
| TartanAir V2 | [castacks/tartanairpy](https://github.com/castacks/tartanairpy) | 合成飞行 RGB、depth、flow、segmentation、相机轨迹、数据下载工具 | **可选视觉/里程计鲁棒性预训练来源**。可用于无目标真值依赖的 depth/pose consistency auxiliary loss | 它不是灾后搜救数据，也不提供本任务的隐藏目标/通信/碰撞证据 | P1 |
| Habitat-Lab | [facebookresearch/habitat-lab](https://github.com/facebookresearch/habitat-lab) | vector environments、任务/度量分离、PPO baselines、held-out scene splits | **评测和并行环境设计参考**，尤其是 scene split、只用公开 observation 和指标注册方式 | 不额外迁移至 Habitat 重做主场景；那会产生第二套不等价模拟器并拖慢 Isaac evidence | P2 |
| RoboCasa365 | [robocasa/robocasa](https://github.com/robocasa/robocasa) | ICLR 2026 大规模场景/任务 split、demonstration、benchmark 工具 | **dataset split、场景随机化和成功定义参考** | 厨房 manipulation 数据、任务和控制器不进入主训练或主表 | P2 |
| Open X-Embodiment / RT-X | [google-deepmind/open_x_embodiment](https://github.com/google-deepmind/open_x_embodiment) | 统一 RLDS、多机器人数据、RGB + 语言到 gripper action | **RLDS 互操作性参考**，不作为策略数据源 | RT-1-X 不使用 depth 且 action 是 gripper；直接使用会形成严重 embodiment/task leakage | P3 |
| Open-AoE | [ant-research/Open-AoE](https://github.com/ant-research/Open-AoE) | 2000 小时第一人称视频、相机轨迹、数据质检/可视化/retarget 工具链 | **recording QC、相机轨迹可视化和数据发布结构参考** | 手部操作、手机相机与无人机搜索差异过大，不下载为主训练数据 | P3 |
| DROID platform | [droid-dataset/droid](https://github.com/droid-dataset/droid) | 真实机器人数据采集、相机校准和 teleoperation 流程 | 仅参考硬件采集/标定的审计思路 | 不引入其控制或数据到仿真 SAR | P3 |

`P0` 是现在可以降低代码风险的工作；`P1` 仅在 E0 的 native vertical slice 通过后开始；`P2/P3` 不得抢占主实验资源。

## 必须新增的 ReceiptEpisode v1

不直接将 RLDS/LeRobot 作为运行时依赖。新建轻量、不可变的 Parquet/Zarr（或 JSONL + frame content store）格式，语义对齐 RLDS，但为项目的 privacy/evaluator 分层扩展。每一段 rolling horizon 完结且 evaluator receipt 验证成功后才能 append；失败段也必须写完整 failure record。

### Episode metadata（方法可读与 evaluator 私有分开落盘）

```text
public:  scenario_hash, episode_hash, method_hash, parent_checkpoint_hash,
         policy_abi_hash, candidate_bundle_hash, public_context_hash,
         action_mask_hash, selected_candidate_index, ActionToken hash,
         horizon index, wall-clock/replanning time, reset-state hash
evaluator-private: private_manifest_hash, evaluator receipt hash, N4/N5 matching proof
```

### Step / transition fields

```text
public_observation:
  belief occupancy/frontier summary, visited-region histogram,
  height-coverage histogram, anonymous confirmed-progress summary,
  live-agent mask, communication graph/staleness, time/energy budget,
  coarse-prior confidence and visibility profile
action:
  candidate index, full candidate bundle digest, action mask, sampling log-probability
applied_evidence:
  applied pose/heading/time sequence hashes, public RGB-D frame hashes,
  contact/guard/communication packet evidence hashes
transition:
  next public context, reward vector, SMDP duration, terminal reason,
  new-confirmation count admitted by evaluator, failure classification
```

`target_id`、target coordinate、private witness、N2 route、N5 matcher internals 一律不进入 `public_observation`、actor replay 或 feature encoder。训练可使用 evaluator-admitted、聚合后的 reward vector，但不能使用使 actor 反推隐藏答案的字段。

## 具体算法落地：RB-SF-SAC，而非再接一个通用 actor

主算法暂称 **Receipt-Grounded Behaviour-Successor Soft Actor-Critic (RB-SF-SAC)**。它是候选级、半马尔可夫联合动作，而不是直接输出电机控制。

1. **联合候选动作**：一次 action 选择一个已通过 N3 admission 的多机 candidate bundle；每架机不独立抢同一 frontier。
2. **actor**：set/attention encoder 编码 public context 与可变候选集合；masked categorical distribution 只在合法 index 上归一化。
3. **三条 critic**：
   - `Q_task(s,a)`：只预测 evaluator-admitted 的增量确认与时间收益；
   - `Q_cost(s,a)`：分别预测碰撞/guard、通信、能耗、超时风险，拉格朗日乘子由验证集的硬约束校准；
   - `Psi_real(s,a)`：预测 target-free realised descriptor feature 的 successor feature，而非 planned descriptor。
4. **context reweighting**：公开 context 生成 `c_r`，在不改变 `Psi_real` 动力学预测的前提下评价不同 visibility/communication/remaining-budget 偏好；`c_r` 与 `c_d`（dynamics condition）分开，避免把上下文重组误宣称为任意环境泛化。
5. **QD archive**：descriptor 只来自 applied poses、覆盖/高度、通信角色和安全行为。不得含 N5、reward、target count 或 target truth；quality 才使用 evaluator reward。
6. **更新时机**：每个 horizon receipt 到达后更新 cumulative PublicContext、realised archive 与 replay；下一 horizon 的 action 需要证明变化。旧的“每 horizon 重建 tracker、只跑两轮、分数变而 token 不变”不得保留。

先完成四个严格相同 candidate bundle / mask / wall-clock / physics budget 的实现：`R-light`、masked PPO/MAPPO、普通 discrete SAC、RB-SF-SAC。然后做 `No-SF`、planned-SF、no-online-update、no-context、no-cost-critic 消融。若 RB-SF-SAC 对这些对照没有稳定优势，不得把它写成算法贡献。

QDAC 是最接近的先例：它将质量、多样性和 successor-feature critics 联系起来；本课题的新问题不在于声称“首次使用 QD+RL”，而在于 descriptor 必须由 **native applied execution** 回填，且其 effect 要通过下一 rolling horizon 的可审计联合候选动作证明。这个差异尚是待检验假设，不是既成事实。

## 最小接入路线与止损规则

### A. 现在：不新增重型依赖

1. 对齐 RLDS 语义，先写 `ReceiptEpisode v1` schema 与 validator；用现有 native receipt 导出 1 个成功、1 个失败、1 个早停样本。
2. 加入 replay dataset reader、episode hash/parent checkpoint lineage 检查和 frame-hash 索引。这个模块不读取 private manifest。
3. 依据 OmniDrones 的日志字段补齐 actor entropy、mask cardinality、TD error、critic calibration、TV distance、action-change rate、SMDP duration 与 rollout cost。
4. 用当前 toy optimum / CPU mechanism test 验证 masked discrete actor；这一步只验证算法链路，不冒充 native SAR gain。

### B. E0 native vertical slice 通过后：离线到在线

1. 从**真实、已验证** native receipt 导出训练集，不以外部操作臂轨迹代替。
2. 先训练普通 discrete SAC、masked PPO/MAPPO、R-light 与 planned-SF；所有模型读取同一 public trajectory feature，并在 held-out manifests 验证。
3. 再增加 `Psi_real`、cost critics 和 online receipt update。若 action entropy 坍缩、无动作变化、cost calibration 失真或 held-out 无增益，则停止扩展，修算法而不是调低难度。

### C. 可选 encoder pretraining：必须有独立实验表

1. 使用 EmbodiedScan/TartanAir 的公开 RGB-D/pose 数据训练 geometry encoder 的 depth/pose/occupancy auxiliary objective。
2. 在 City-Lite 上以 identical policy head、identical native budget 对比 `scratch`、`frozen external encoder`、`fine-tuned encoder`。
3. 主结果默认从零训练；只有预训练在 held-out geometry / visibility 条件稳定增益且不引入目标泄漏，才报告为外部预训练扩展。

### 明确止损

- 不将外部数据下载、格式转换或大模型微调置于 native N1/N2/N3-N5 修复之前。
- 不引入 Habitat、RoboCasa 或 OmniDrones 作为第二执行器。
- 不从 QDAC JAX 或 OmniDrones 旧 Isaac API 整块复制到项目；先写接口适配与 unit test，再逐段移植可验证逻辑。
- 不用 DROID/Open-X/Open-AoE 的动作数据训练候选 actor；action semantics 不同，获得的高分没有科学意义。
- 不因外部预训练提高数值而删除 scratch、弱条件、失败 seed 或不利场景。

## 近期文献与公开实现如何影响设计

| 工作 | 可学习的事实 | 对本项目的具体影响 |
| --- | --- | --- |
| QDAC, ICML 2024, [code](https://github.com/adaptive-intelligent-robotics/QDAC) | 用 successor-feature critics 将 QD 与适应式 RL 联系，质量与 descriptor 不能混为一谈 | `Psi_real` 必须预测 target-free realised behavior，`Q_task` 单独预测搜救收益；报告 SF calibration 和 action contribution |
| *Communication-Efficient Multi-Robot Exploration Using Coverage-Biased Distributed Q-Learning*, IEEE RA-L 2024, [DOI](https://doi.org/10.1109/LRA.2024.3358095) | 通信受限探索需要把覆盖偏差和通信代价带入决策，而不是仅在结果中统计通信 | PublicContext 必须累计 visited coverage、通信图和 staleness；通信是 action mask/cost critic 的输入 |
| *Reinforcement Learning Driven Multi-Robot Exploration via Explicit Communication and Density-Based Frontier Search*, ICRA 2025, [DOI](https://doi.org/10.1109/ICRA55743.2025.11128566) | frontier、显式通信和 RL 可以共同构成高层探索动作 | 候选应来自 target-free frontier/roles，RL 选择联合候选而不读目标真值 |
| *RoboCasa365*, ICLR 2026, [paper](https://robocasa.ai/assets/robocasa365_iclr26.pdf), [code](https://github.com/robocasa/robocasa) | 大规模训练应有明确的 task/asset split、演示来源和统一评测 | 训练/验证/测试要按 geometry/structure/start/visibility/communication split，并由 manifest commitment 固定 |
| EmbodiedScan, CVPR/NeurIPS 2024, [code](https://github.com/InternRobotics/EmbodiedScan) | egocentric RGB-D 与 dense occupancy 可服务多视角 3D 表示 | 外部数据只服务 encoder；N5 仍由本项目传感器和 evaluator 独立计算 |
| OmniDrones, [code](https://github.com/btx0424/OmniDrones) | 多旋翼 Isaac RL 需要共享观测契约、on-policy 统计和算法强基线 | 加入 MAPPO/HAPPO/TD3/MATD3 作为方法学参考；本项目先做最接近候选动作的 masked PPO 和 discrete SAC |

文献检索日期为 2026-07-28。Crossref/OpenAlex 对 2026 的索引并不完整，论文最终引用前必须用 DOI 或出版社页面再次核验，不得把预印本写成已同行评审论文。

## 可执行验收清单

- `ReceiptEpisode v1` 能表达 rolling horizon 的连续状态，且 E2 不会重新奖励 E1 已确认的目标。
- 所有 replay transition 具有 parent checkpoint、public context、candidate bundle、ActionToken、applied evidence 和 evaluator receipt 的内容哈希。
- 外部数据导入器默认无法访问 `private_manifest`，canary test 证明无泄漏。
- 创建的统一 reader 能复放同一 receipt 并得到同一 public features/action mask；失败 receipt 不能静默丢弃。
- 普通 discrete SAC、masked PPO/MAPPO、R-light 与 RB-SF-SAC 共享候选/信息/计算/物理预算。
- 在 toy optimum、native rolling slice、held-out condition 三个层次依次验证 actor 真正改变动作、收益和安全约束；任一层失败都阻断论文算法主张。
- 外部 encoder 的任何收益独立报告，主表有 scratch 对照。

## 推荐的下一次代码工作

在当前 v55 原生终点净空诊断结束并归档后，先实现 `ReceiptEpisode v1` 的 validator 和现有 receipt 的导出器。这比下载 TB 级 manipulation 数据或替换执行器更能直接修复目前的根因：PublicContext 不累计、tracker 重建、replay/checkpoint lineage 薄弱、RL 只证明线路接通而未证明学习。
