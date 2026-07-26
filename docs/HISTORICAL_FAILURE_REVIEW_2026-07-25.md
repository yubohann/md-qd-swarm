# 历史失败复核（2026-07-25）

## 这次到底查了什么

本次审计不是把旧提交全部重新运行一遍，而是把可追溯证据、当前代码边界和
历史改动逐项对照。本次审计起点为 `main@0bcdeb1`：Git 历史共 127 个提交，当前
树保留 57 个文件；`7f0e141` 重构时明确淘汰了旧 route-conditioned pipeline、
重复 runner、旧配置和生成产物。外部 `E:\rivermark-runs` 只作为历史故障线索，
不是本项目场景、N0-N5、admission 或论文证据：审计时可见 JSON 66 个、日志 29 个、
失败账本 2 条、清理记录 10 条。私有 manifest、原始
传感器和机器路径没有复制进仓库。

已有失败账本 F-001--F-024 仍是已确认的合同根因；下面的 H-001--H-100 是把
历史经验拆成可以逐项复查的防回归清单。`confirmed` 表示有最小复现或不可变
artifact，`guarded` 表示当前测试/validator 已拦截，`open` 表示尚未有正式证据，
不能当成已解决，也不能写进论文结论。

本清单完成后的增量故障 F-025--F-049 记录在现已归档的
[历史实施计划（删除前 commit）](https://github.com/yubohann/md-qd-swarm/blob/112601cfc461cc97b462ce881664c193659c22b7/docs/LIVING_IMPLEMENTATION_PLAN.md#12-%E5%A4%B1%E8%B4%A5%E8%B4%A6%E6%9C%AC)。其中 F-041 已废除固定
generation visibility：当前 N0 使用传感器无关的结构暴露规则，range/FOV/pitch 只在
N1 及以后生效。H-014 的原文字段名只保留为历史问题描述，不是当前接口。

## 100 项防回归清单

### 1. Benchmark 独立性与科学边界（H-001--H-010）

| ID | 历史坑/要问的问题 | 当前状态与依据 |
|---|---|---|
| H-001 | 目标生成器是否读取路线或方法结果 | guarded；F-001，`generate_targets` 只接收 scenario/catalogue |
| H-002 | 是否把“路线能看到”反过来筛目标 | guarded；F-001，N0/N1 分层与 funnel 检查 |
| H-003 | 是否把覆盖率当成相机进入视锥 | guarded；`funnel.py` 分离 N3/N4 |
| H-004 | 是否把进入视锥当成语义确认 | guarded；N5 只接受 semantic/depth receipt |
| H-005 | 是否用 VLA/VLM 逃避几何、执行或感知问题 | open；VLA 仍只能做独立后续消融 |
| H-006 | 是否把 CPU contract 当 native Isaac 结果 | guarded；bundle 强制 `not-admitted` |
| H-007 | 是否把 diagnostic 当正式 benchmark admission | guarded；native artifact 全部 `formal=false` |
| H-008 | 是否用被测方法影响隐藏目标 | guarded；ScenarioSpec 与 MethodSpec 分离 |
| H-009 | 是否把预注册失败改阈值后重新计为成功 | open；需要正式 pilot 审计工具 |
| H-010 | 是否在 N0-N5 闭环前训练和排名 | guarded；living plan 明确禁止，尚未有 runner gate |

### 2. 身份、数据泄漏与合同（H-011--H-020）

| ID | 历史坑/要问的问题 | 当前状态与依据 |
|---|---|---|
| H-011 | 错 layout 但同 scene_id 是否能通过 | guarded；F-006 对抗测试 |
| H-012 | 错 overlay 但同标签是否能通过 | guarded；F-006/F-017 |
| H-013 | 改 fleet 是否偷偷改 N0 | guarded；ScenarioSpec/episode hash 拆分 |
| H-014 | 改 sensor 是否重新生成目标 | guarded；generation visibility 固定 |
| H-015 | method arm 是否改变 episode_hash | guarded；F-013，MethodSpec 独立 |
| H-016 | 空 heading 是否被当默认合法 | guarded；F-008，heading 链等长检查 |
| H-017 | PublicContext 是否可伪造 | guarded；F-008，逐字段绑定 |
| H-018 | route 是否携带 target ID | guarded；F-010，公开 ActionProposal 无 ID |
| H-019 | public outcome 是否泄漏 evaluator ID | guarded；F-014，只投影 count |
| H-020 | 私有 manifest 是否出现在 public bundle | guarded；CLI validator 拒绝 `public/targets.json` |

### 3. 三维场景与目标生成（H-021--H-030）

| ID | 历史坑/要问的问题 | 当前状态与依据 |
|---|---|---|
| H-021 | dispersed 是否只是半径换挡 | guarded；F-002，三维 hard-core 采样 |
| H-022 | clustered 是否只是目标编号标签 | guarded；显式 cluster center/radius |
| H-023 | mixed 是否真的混合两种过程 | guarded；cluster_fraction + dispersed 组合 |
| H-024 | 高度是否落在少数固定平面 | guarded；low-heavy/balanced-3d/high-access |
| H-025 | 是否至少覆盖三个高度带 | guarded；CLI N1 altitude admission |
| H-026 | 目标是否贴障碍物 | guarded；clearance 合同与 manifest 校验 |
| H-027 | 目标是否漂浮在空旷区域 | open；原生结构支撑域尚未冻结 |
| H-028 | occupancy 是否被 floor 人为抬高 | guarded；F-011，拒绝 `max(floor, value)` |
| H-029 | 48/64 目标是否靠复制补数 | guarded；容量不足 fail closed |
| H-030 | cluster radius 太小是否静默降级 | guarded；显式半径容量失败，不自动复制 |

### 4. ViewPose、遮挡与 N1（H-031--H-040）

| ID | 历史坑/要问的问题 | 当前状态与依据 |
|---|---|---|
| H-031 | occlusion 是否按目标编号贴标签 | guarded；F-003，几何证据字段 |
| H-032 | 是否只用距离判可见 | guarded；ray/视锥/LOS 三重条件 |
| H-033 | 是否用 target-aware look-at 泄漏真值 | guarded；native sweep 改为 public yaw grid |
| H-034 | 相机姿态是否使用过期 Fabric pose | confirmed；native v1，已修 USD pose closure |
| H-035 | FOV 横纵比是否不一致 | confirmed；v12 preflight，v13 修 aspect guard |
| H-036 | render budget 是否制造“目标过少”假象 | confirmed；v8/v9 对比，已记录但仍非收敛 |
| H-037 | raycast 与 rendered depth 是否系统性冲突 | open；必须做收敛矩阵 |
| H-038 | 位置分辨率是否已收敛 | open；当前 bounded lattice 不是 admission |
| H-039 | yaw/pitch 分辨率是否已收敛 | open；当前只有诊断网格 |
| H-040 | 是否保存每目标 witness/loss set | guarded；native evidence schema，正式 N1 未闭环 |

### 5. N2 与多机 oracle（H-041--H-050）

| ID | 历史坑/要问的问题 | 当前状态与依据 |
|---|---|---|
| H-041 | capacity proxy 是否冒充 ideal optimum | guarded；F-004，`formal=false` |
| H-042 | N2 是否超出 N1 仍被静默裁剪 | guarded；F-021，越界整份拒绝 |
| H-043 | bounded route 是否有完整回程 | guarded；route evidence + return_to_base |
| H-044 | 多机是否把多条路线取并集 | guarded；funnel 要求单一完整 fleet chain |
| H-045 | exact single 是否丢失 unresolved IDs | guarded；本次新增回归 |
| H-046 | exact two 是否错误使用 agent_index=0 | guarded；本次实现与 funnel 检查 |
| H-047 | exact two 是否偷用总能量预算 | guarded；每机拆分预算并新增测试 |
| H-048 | Pareto solo 路线是否能证明联合最优 | guarded；明确 `formal=false`，不冒充 formal |
| H-049 | DP 是否重复计算导致测试/实验卡死 | guarded；共享子集缓存，本次修复 |
| H-050 | optimality gap 是否有可解释上下界 | guarded；result 保存 lower/upper/gap，native 仍 open |

### 6. ActionToken、执行与安全（H-051--H-060）

| ID | 历史坑/要问的问题 | 当前状态与依据 |
|---|---|---|
| H-051 | route 是否只有部分无人机链 | guarded；full fleet route 检查 |
| H-052 | heading 是否为空或长度不匹配 | guarded；ActionToken 合同 |
| H-053 | guard 改写动作是否无 lineage | guarded；derived token 设计，native executor open |
| H-054 | applied action 与原始 action 是否混为一谈 | open；需要 Isaac receipt 接线 |
| H-055 | collision 是否只看 contact force | confirmed；历史 route collision 根因，当前 CPU 采样几何 |
| H-056 | 飞行 envelope 是否允许边界值导致 overshoot | confirmed；旧 City-Lite admission，需 native guard 回归 |
| H-057 | 超时 receipt 是否仍进入学习 | guarded；F-024，projection 也检查 budget |
| H-058 | 跨 episode receipt 是否被接受 | guarded；receipt episode/token digest |
| H-059 | 同一 action 是否生成多条物理 receipt | guarded；funnel 一 token 一 receipt |
| H-060 | safety guard 干预是否被统计为成功动作 | open；必须在 N4 receipt 分离记录 |

### 7. N4/N5 感知与通信（H-061--H-070）

| ID | 历史坑/要问的问题 | 当前状态与依据 |
|---|---|---|
| H-061 | root-to-target distance 是否冒充 found | guarded；N5 需要 semantic/depth |
| H-062 | semantic marker 是否使用错误标签体系 | confirmed；旧 C3 修为 framework marker tags |
| H-063 | camera reset pose 是否未绑定校准 | confirmed；旧 U10 修复 |
| H-064 | N4 是否用计划 pose 而非实测 pose | guarded；合同要求实测 pose/timestamp，native open |
| H-065 | depth/semantic 是否只看单帧 | guarded；confirmation_frames 合同，native open |
| H-066 | 多机重复确认是否去重 | open；N5 私有 matching 尚未 native 闭环 |
| H-067 | 误报是否留存 | open；receipt schema 需接入误报字段 |
| H-068 | 通信是否只有 full/limited 标签 | guarded；带宽/延迟/丢包/范围字段 |
| H-069 | map staleness/rendezvous 是否计入 | open；native packet trace 未接线 |
| H-070 | 通信失败是否被过滤出统计 | guarded；计划要求保留失败，runner open |

### 8. QD/RL 方法因果（H-071--H-080）

| ID | 历史坑/要问的问题 | 当前状态与依据 |
|---|---|---|
| H-071 | descriptor 分母是否硬编码 8 | guarded；F-012 |
| H-072 | value 是否只按 candidate ID 存储 | guarded；context cell 条件化 |
| H-073 | context hash 是否连续变化导致无法复用 | guarded；离散 cell |
| H-074 | archive 是否用 intended descriptor 冒充 realised | open；native receipt 前不能验证 |
| H-075 | archive representation 更新是否重评历史条目 | open；需要版本/重评实验 |
| H-076 | RL 是否只从 admitted receipt 学习 | guarded；projection gate，native open |
| H-077 | R0 是否仍调用 RL 更新 | open；四臂 runner 尚不存在 |
| H-078 | Q0 是否仍调用 archive | open；四臂 runner 尚不存在 |
| H-079 | online update 是否改变 episode 2 action | open；双 episode 未实现 |
| H-080 | QD 收益是否只是更多计算预算 | open；需配平候选/感知/物理预算 |

### 9. 实验设计与统计（H-081--H-090）

| ID | 历史坑/要问的问题 | 当前状态与依据 |
|---|---|---|
| H-081 | 单因素是否偷偷换了隐藏目标 | guarded；scenario/episode identity 拆分 |
| H-082 | 目标是否被当独立样本 | open；正式统计未开始 |
| H-083 | 无单机基线能否证明多机协作增益 | guarded；正式矩阵要求 1/2/4/8 |
| H-084 | 32 目标是否未经 N2 校准直接拍板 | guarded；计划明确只是候选 |
| H-085 | 可行/平衡/过载是否由 N2/N1 校准 | open；native N2 未完成 |
| H-086 | train/test 是否按地图、起点、seed 隔离 | open；正式 split 未冻结 |
| H-087 | test 是否反复调参 | open；blind test 未开始 |
| H-088 | 失败 episode 是否从统计删除 | guarded；计划和外部 ledger，正式 runner open |
| H-089 | 是否先做 pilot 方差/功效分析 | open；正式样本数未定 |
| H-090 | 多重比较和随机效应是否计划 | open；统计管线未实现 |

### 10. 工程、环境、证据和 Git（H-091--H-100）

| ID | 历史坑/要问的问题 | 当前状态与依据 |
|---|---|---|
| H-091 | 是否误用系统 `python`（Inkscape）而非 Isaac 环境 | confirmed；历史命令记录，固定绝对路径 |
| H-092 | Isaac 依赖安装是否覆盖 packaging | confirmed；`build<1.4` 约束 |
| H-093 | Kit API 是否导致进程直接退出 | confirmed；native scanner 改 traversal/XformCache |
| H-094 | Kit 关闭是否留下残余进程 | confirmed；v7 bounded close 修复 |
| H-095 | 生成 output 是否覆盖旧结果 | guarded；CLI 拒绝已存在目录/文件 |
| H-096 | staging 失败是否留下脏目录 | guarded；CLI staging 回归 |
| H-097 | 文档是否保留旧测试数/远端状态 | confirmed；本轮发现，提交前修复 |
| H-098 | 私有运行数据是否误提交仓库 | guarded；checker 和 governance，需持续扫描 |
| H-099 | branch 是否出现历史遗留分支 | guarded；当前仅 main |
| H-100 | 本地 commit 是否被误称为已 push | confirmed；`0bcdeb1` 已记录旧 blocker，本轮重新核验 |

## 结论与边界

这 100 项中，约一半是已有复现/修复的历史事实，约一半仍是必须在后续
native runner、N1 收敛、N2、N4/N5 和双 episode 实验中证伪的开放风险。清单
不是“100 个问题都已解决”，而是防止再次把开放假设写成结论。当前最危险的
重复犯错点仍是三处：原生 N1 未收敛、N2 仍非 native joint solver、N3→N5
执行链和 QD/RL 双 episode 尚未闭环。

## 下一步最小可证伪实验

1. CPU：单机/双机各用 1 J 能量预算，验证 exact solver 的 unresolved 集合、
   每机预算和完整 route evidence。
2. 文档：以当前 pytest 数、`git status`、`git rev-parse HEAD` 和
   `git ls-remote` 重新生成发布状态，清除旧事实。
3. Native：固定公开 yaw/pitch 网格，只增加位置分辨率，输出 N1 witness
   集合变化和 raycast candidate→rendered-positive/rejected/unchecked 分区；未收敛前保持 `formal=false`。
