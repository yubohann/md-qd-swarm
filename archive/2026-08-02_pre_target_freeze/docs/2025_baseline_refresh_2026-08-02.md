# 2025 同行评审探索基线刷新

日期：2026-08-02

状态：BASELINE_REFRESH / SOURCE_AND_CODE_AUDITED / NOT_FORMAL_RESULT

## 结论

2025 年并不缺少与本项目相关的新工作。真正值得进入 HM3D 三维多无人机探索协议的不是单一算法，而是四类互补的压力基线：

| 类别 | 首选工作 | 为什么要纳入 | 在本项目中的准确名称 |
| --- | --- | --- | --- |
| 多机器人学习 | MARVEL，ICRA 2025 | 受限视场、多机器人、图注意力和探索策略学习 | MARVEL-style graph MARL selector |
| 单机 UAV 三维规划 | EPIC，RA-L 2025；HighStar，TASE 2025 | LiDAR 点云、轻量地图、高速轨迹和不停车执行 | EPIC-style / HighStar-style UAV planner |
| 多机器人规划与分配 | MGGPlanner，RA-L 2025 | 合并规划图、局部网格探索和多机器人分工 | MGGPlanner-style graph-merge allocation |
| 二维室内预测反事实 | MapEx，ICRA 2025；PIPE，IROS 2025 | 最直接检验二维 BEV 加地图预测是否已经足够 | MapEx-style / PIPE-style BEV planner |

这组基线把论文故事收束为一条可证伪链条：

1. 仅靠二维预测型探索是否已经足够；
2. 仅靠强三维 UAV 规划是否已经足够；
3. 仅靠图 MARL 的候选选择是否已经足够；
4. 若都不够，真实执行回执修正的行为库和带来源约束的片段复用是否带来独立增益。

所有在 HM3D/Isaac 上的结果必须标成 adapted-common-protocol 或 style。不能把改写后的结果表述为原作者在 HM3D 或 Isaac 上的官方复现。

## 发表状态与本地资产

| 工作 | 已核验的正式发表 | 代码状态 | 本地位置 | 正式基线资格 |
| --- | --- | --- | --- | --- |
| MARVEL | ICRA 2025，DOI 10.1109/ICRA55743.2025.11127700 | 完整 Python 代码，MIT | E:/github_repos/hm3d_2025_baseline_refresh/MARVEL_git，commit 318c2a6 | 是，首要学习基线 |
| EPIC | IEEE RA-L 2025，DOI 10.1109/LRA.2025.3555878 | 完整 ROS Noetic/C++ 代码 | E:/github_repos/hm3d_2025_baseline_refresh/EPIC_git，commit d73c315 | 是，强 UAV 规划基线 |
| HighStar | IEEE TASE 2025，DOI 10.1109/TASE.2025.3605375 | 完整 ROS Noetic/C++ 代码 | E:/github_repos/hm3d_2025_baseline_refresh/HighStar_git，commit 6dd50cb | 是，强 UAV 轨迹参考 |
| MGGPlanner | IEEE RA-L 2025，DOI 10.1109/LRA.2025.3532158 | 完整 ROS 多机器人代码 | E:/github_repos/hm3d_2025_baseline_refresh/MGGPlanner_git，commit e571ad8 | 是，多机器人规划参考 |
| MapEx | ICRA 2025，DOI 10.1109/ICRA55743.2025.11128862 | 官方代码已下载为 GitHub API 快照；BSD-3-Clause-Clear | E:/github_repos/hm3d_2025_baseline_refresh/zip_sources/MapEx_api_main | 是，二维 BEV 强反事实 |
| PIPE Planner | IROS 2025，DOI 10.1109/IROS60139.2025.11246190 | 官方 init-import 分支已下载为快照 | E:/github_repos/hm3d_2025_baseline_refresh/zip_sources/pipe-planner_init-import/pipe-planner-init-import | 是，二维路径信息增益反事实 |
| DHC-ME | IROS 2025 | README 明确说明代码仍在上传 | E:/github_repos/hm3d_2025_baseline_refresh/DHC_ME_git，commit af239bd | 否，只能作为论文级参考 |
| LITE | IROS 2025 | 未核到可复用官方代码 | E:/Receipt_Grounded_Repertoire_Literature_2026/peer_reviewed_2025_baseline_refresh | 否，多楼层机制参考 |
| MEF-Explore | TASE 2025 | PDF 下载未稳定完成，未核到完整代码 | E:/Receipt_Grounded_Repertoire_Literature_2026/peer_reviewed_2025_baseline_refresh | 否，通信机制参考 |
| SFExplorer | IROS 2025 | clone 时为空仓库 | E:/github_repos/hm3d_2025_baseline_refresh/SFExplorer | 否，不纳入 |

Crossref 与 OpenAlex 的原始响应保存在 reports/literature/baseline_refresh_2025。Crossref 对 MARVEL 的第一次请求曾因 TLS 失败，但重试成功；所有未核到的条目均保持未核验状态。

## 阅读后的实现判断

### MARVEL

MARVEL 的有效部分是图注意力编码、前沿和朝向特征融合、以及多机器人探索选择。它原始环境偏二维栅格，不能直接证明自由三维四旋翼能力。因此应保持相同的 TeamCandidate 动作合同，只将其图编码和学习选择逻辑迁入。它不是完整方法的替身，而是最重要的无 QD、无执行回执片段信用的学习对照。

### EPIC 和 HighStar

EPIC 的价值是点云直接探索和轻量 LiDAR 地图；HighStar 的价值是运动原语图搜索、非零末速度和 SE(3) 覆盖轨迹。二者都能解决现有仿真中逐 waypoint 停车导致的低有效飞行速度问题。二者均依赖 ROS Noetic 与原有仿真器，因此先抽取传感器、轨迹和评分机制，再在 HM3D 公共候选集上适配，不能直接启动其原始完整环境。

### MGGPlanner

MGGPlanner 检验的是没有学习、没有 QD 时，合并多机器人图和局部网格分配能做到什么程度。应实现一个轻量的 graph-merge allocation adapter，而不是移植整套 Gazebo/Mars 环境。

### MapEx 和 PIPE

MapEx 官方仓库本身实现 nearest、uncertainty-driven、Hector 风格和自身预测型方法；PIPE 将信息增益建立在路径与地图预测上。它们是审稿人关于二维小车是否足够的最强对照：

- 将 HM3D 公共 belief 投影为固定高度 BEV；
- 保持同样的物理时间、候选数量和传感帧预算；
- 只允许二维候选和二维地图预测；
- 与自由高度、跨层前沿的三维方法比较。

若它们接近完整方法，三维必要性主张必须收窄；若在跨层前沿、垂直独占观测体积和最终三维覆盖上稳定落后，才能说明三维无人机不是二维小车换皮。

## 落地顺序

1. 已接入 `mapex_bev.py` 的 fixed-altitude public-BEV `nearest` 与 `UPEN` 控制，并由单元测试保证它们只能从同一候选分母中选择；完整 MapEx 的 KTH 预训练预测器尚未准入 HM3D；
2. 再接入 MARVEL-style graph selector，得到现代学习基线；
3. 用 EPIC/HighStar 的公开机制完善稀疏 LiDAR、连续轨迹和高速执行，而不是直接复制 ROS 环境；
4. 实现 MGGPlanner-style graph-merge allocation；
5. 所有外部方法通过同一 public belief、同一 TeamCandidate 集、同一传感预算和同一失败分母；
6. 最后才比较 realised-QD、RFG 和完整方法。

## 不应做的事

- 不把 ROS/Gazebo 原始代码直接嵌进 Isaac/HM3D 然后声称复现；
- 不给自有方法额外私有 ESDF、目标真值或更高传感频率；
- 不以 DHC-ME 的不完整仓库作为可跑基线；
- 不把 MapEx/PIPE 的二维结果和自由三维结果在没有反事实协议的情况下混表；
- 不以一个成功场景替代 scene-level 多场景统计。

## 2026-08-02 实现状态补充

本轮新增的 `src/aerocity_method/adapters/mapex_bev.py` 不是对 MapEx 上游代码的复制，也不是
“MapEx 已在 HM3D 成功复现”的声明。它只实现了 MapEx README 和公开 `upen_baseline.py` 中可以在
共同协议下诚实比较的两项二维控制：

- `nearest`：在预注册的固定飞行高度上，按公共 BEV 的平面路径长度选取候选；
- `upen`：按公共 BEV 预测集成在路径上的占用方差和选取候选。

每条二维证据必须携带同一 `context_hash`，并精确覆盖公共候选池的全部候选；缺少、增加或改写候选
都会 fail closed。选择器不读取真实高度、完整 HM3D mesh、私有 ESDF、目标真值或评估器覆盖图。
候选池必须先由 `fixed_altitude_frontiers` 生成，运行时 guard 仍决定可飞性。

完整 MapEx 使用 KTH 数据与其全局地图预测模型。该模型不能直接当作 HM3D 预训练器；只有在训练数据、
传感器帧预算、地图分辨率、模型权重 hash 和 train/validation 划分被预注册后，才可新增
`mapex-style-prediction` 结果。当前状态只能写作 `clean-room 2D BEV control implemented / NOT_FORMAL_RESULT`。

## 正式主表收缩裁决

正式主表最多保留五个对照，再加本方法，共六条曲线或六行；不能把“已阅读、已下载”误当作
“必须比较”。每多一个外部算法，就多一套动作接口、传感器、训练预算和 adapter 正确性需要证明，
反而削弱对本方法机制的归因。

| 正式对照 | 要回答的问题 | 保留原因 |
| --- | --- | --- |
| `random_public_candidate` | 任务是否被随机策略饱和 | 必需的 sanity 下限 |
| `auction_cost_utility` | 透明的三维分工是否已足够 | 无学习、无 QD、无片段信用的经典中等线 |
| `c2_style_3d_public_planner` | 强三维多机规划是否已足够 | 直接面对“何必学习”的质疑；仅在 HM3D adapter smoke 通过后入表 |
| `marvel_2025_graph_marl_selector` | 2025 图学习选择器是否已足够 | 直接面对“普通现代 MARL 已解决”的质疑；仅在 HM3D adapter smoke 通过后入表 |
| `mapex_2025_fixed_altitude_upen` | 二维固定高度 BEV 是否已足够 | 直接回答“地面机器人/二维策略即可”的反事实 |

`realised_qd_rfg_rb_sf_sac` 是本方法，不计作外部基线。`planned -> realised QD`、`no reuse ->
receipt-gated reuse` 和 `vanilla SAC -> RB-SF-SAC` 是三组配对消融，只在开发/验证阶段运行，不扩展
正式主表。EPIC、HighStar、MGGPlanner、PIPE 与 DHC-ME 保留为代码和机制参考；在没有通过共同协议
adapter smoke 前，它们不能消耗正式实验预算，也不能出现在结果比较中。

该裁决与 MapEx 上游 README 的做法一致：其主比较只并列 `nearest`、`upen`、`hectoraug` 和自身方法，
而把额外模式放入消融。MARVEL 与 MapEx 的 ICRA 2025 发表记录已通过 Crossref 核验，原始响应保存在
`reports/literature/baseline_comparison_2026-08-02/`；这只能证明文献身份，不能替代 HM3D adapter 运行。

为加快进入实验，P07 任务有效性先运行已实现的 `random_public_candidate`、`auction_cost_utility` 与
`mapex_2025_fixed_altitude_upen`，P08 随后直接运行三组最小机制消融。C2-style 和 MARVEL-style adapter
在同一时期并行完成 smoke；它们不是 P07/P08 的阻塞条件。通过后加入 P09 冻结的最终主表；若失败，保留
失败分母和来源限制，不启动无止境的替代基线搜索。
