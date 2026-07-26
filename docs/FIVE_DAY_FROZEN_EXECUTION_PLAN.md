# 五天冻结执行计划

执行窗口固定为 2026-07-25 19:59 至 2026-07-30 19:59（Asia/Shanghai）。
机器可读的唯一实验设计是
[`examples/five_day_experiment_freeze.json`](../examples/five_day_experiment_freeze.json)。
本文解释执行次序；两者冲突时停止队列并修正文档，不在运行中临时猜测。

## 封板结论

本轮以后不再改 N0-N5 定义、已有版本字符串、数据划分、候选预算、方法四臂、基线集合、
主要终点或统计样本单位。只允许修复会导致私有真值泄漏、N0 漂移、token/receipt 错配、
原生帧证据失真或安全 guard 失效的致命问题；其他问题记录为失败 episode，队列继续。

固定样本为 5 个 train scenario、3 个 validation scenario、5 个 blind-test scenario，
每个计分 scenario 有 2 个配对 physics repeat。因此每个正式主条件有 10 个完整多机
episode 样本。功效分析只报告当前设计能识别多大效应，不再修改样本数。调试 seed
`0/17/31/20260725` 禁止进入 validation/test。

公开冻结文件只保存 blind-test 私有 seed 文件的 SHA-256 承诺。真实 seed 位于忽略的
`debug/native_runs/five_day_private_test_seeds.json`，方法进程永远不能读取。test 每个 pair
开始前从同一个冻结 checkpoint 重置；episode 1 可以按 arm 更新临时 archive/RL state，
episode 2 使用该临时状态；pair 结束即丢弃，不能把一个测试任务学到的状态带入下一个。

## 唯一执行顺序

### 第 1 天：封板、原生入口、N0/N1

1. 运行全部 CPU/仓库/构建检查和冻结清单检查，只做这一次集中审计。
2. 冻结项目自有 City-Lite geometry scan、SAR overlay、可飞域、结构支撑域和 N0 manifest。
3. 用相同 N0 运行 coarse/medium/fine ViewPose sweep，完成 raycast 与 rendered
   depth/semantic 收敛。N1 不收敛只调整公开采样分辨率，不重生成 N0。
4. 用完全相同的目标、相机 pose、路线和 physics seed 运行原生多目标、多距离视觉校准：
   `clear` 为正对照，`haze` 为主条件，`smoke` 为严重压力条件；3--6、6--10、10--14 m
   三档每档至少 4 个目标。haze 的 `N5/N4` 必须在 0.20--0.65，clear 至少 0.70，
   smoke 不高于 0.35。未通过时非 clear job 保持 pending，不得靠改目标或删帧通过。
5. 将当前 token、候选、CF2X 低层控制、相机同步帧、perception tracker 和 receipt 接到
   一个项目自有原生 runner。旧 runner 只复用 CF2X 控制和传感器接口，不复用旧目标、
   method、route-conditioned sampler 或旧结果。
6. 运行一个 1 机和一个 8 机 smoke，必须各自产出完整 token lineage、N3-N5 retained/loss
   IDs、相机帧索引、失败记录和状态 hash。8 目标只用于验证最小原生链路，不得作为
   主方法结果或外推到 32/48 目标。通过后立即停止改代码。

Day-1 Gate：项目自有场景和 manifest 可重放；N0 不随 fleet/sensor/method 改变；N1 至少
覆盖三个高度带且收敛；视觉校准 Gate 有多目标、多距离原生证据；1/8 机原生 receipt 能
闭环。缺可选日志但主要证据已落盘不重跑。

### 第 2 天：N2 与难度校准、训练启动

1. 对 1/2 机小任务跑 exact/bounded 交叉检查，对 4/8 机跑 bounded oracle，保存 gap、
   每机路线、时间、能量、通信、避碰和返航证据。
2. 按目标规模分层校准：8 目标只做链路 smoke，16 目标做小规模交叉检查，32 目标作为
   主实验候选，48 目标做压力候选，64 目标只有通过原生容量、N1 收敛和 N2 才能计入。
   对每个规模按 `N1/N0` 和 `N2/N1` 标记可见性与 feasible/balanced/overloaded；32 目标
   中心配置只有在 N1/N2 通过后才 admitted。容量不足就 fail closed，不复制目标、不放宽
   clearance。
3. 对 Q1R1、Q1R0、Q0R1 分别从空 state 开始训练；Q0R0 不学习。每个 arm 使用相同的
   train task、候选数 32、计算/感知/物理预算。每个 receipt 后原子保存 state/hash。
4. Q1R1/Q1R0 用 train receipt 重新建立 archive；Q1R1/Q0R1 用非终止 TD transition
   重新训练 selector。不得加载旧 Stage-E checkpoint 冒充当前方法训练。

Day-2 Gate：三档负载有证据；N2 不低于可执行强基线且 gap 明示；三个学习 arm 均有
当前 train receipt 支持的独立 checkpoint，Q0R0 state 为空。

### 第 3 天：完成训练、验证和基线 screening

1. 完成 5 个 train scenario x 2 physics repeat x 3 learning arms x 2 episodes，共 60 个
   去重训练 job。
2. 冻结 checkpoint，在 validation 上禁止持久更新；完成单因素和三个预注册交互。
3. 跑四个非 oracle 基线：independent 3-D coverage、cooperative region/frontier、
   FOV-aware allocation、communication/rendezvous+safety。bounded oracle 只作私有参照。
4. 检查任务是否饱和或全近零。此时不换设计：按 N0-N5 漏斗定位可见性、可达性、
   候选、执行或感知损失，并保留该结果。只有致命证据错误才暂停对应 block。

Day-3 Gate：checkpoint 冻结；validation 不泄漏进训练；基线与方法共享预算；所有失败留在
分母；队列可断点续跑且不会覆盖已完成 job。

### 第 4 天：正式 paired 矩阵和真实 online 因果实验

1. 解除 blind-test seed 承诺并只运行一次。先执行 fixed-task fleet scaling：同一 32 目标
   scenario 下比较 1/2/4/8 机。
2. 执行 proportional-workload scaling：1/8、2/16、4/32、8/64；64 只在 B-F 已 admitted
   时计入正式结果，否则作为容量失败如实报告。
3. 对相同 scenario/start/physics/budget 配对运行 Q1R1/Q1R0/Q0R1/Q0R0。
4. 每个 arm 跑真实双 episode。必须保存 episode-1 state delta、episode-2 candidate-pool
   delta、selected proposal/token delta 和 realised descriptor delta。Q1 arm 的 archive
   parent 只能变异，不能把旧父路线原样放回下一候选池。

Day-4 Gate：四臂确实行为不同；Q/R 禁用时相应 state 不变；online 更新真实改变下一动作；
机群路线不是平移、旋转、镜像或倒序复制，并有职责互补、实际 packet/handoff/retask 证据。

### 第 5 天：完成队列、统计、复现和发布

1. 完成剩余冻结 job。当前队列物理去重后为 534 个：train 60、validation 294、test 180。
   队列哈希由生成器在本次排序规则下计算并写入产物；当前冻结文件哈希为
   `3a22f5bc41b0a6bd9092435ee080e20db28b69b3767c7cda9146294012d3f9f5`，
   当前队列哈希为 `67808f9ec49789a645f28bbac026944e4078f92ec8cb97976980caf47fe3b14e`。
   300 秒上限对应约 40 小时纯仿真上限；使用单次场景加载、episode reset、提前终止、
   原子落盘和断点续跑控制墙钟时间。
2. 汇总 N0-N5 retained/loss sets 和全部资源/失败指标。一个样本是一整个多机 episode，
   目标和无人机不是独立样本。
3. 报告配对差、95% CI、效应量、失败率、scenario/physics 随机效应和 Holm 修正。
4. 生成主表、漏斗表、scaling 曲线、失败账本和 claim-boundary 表。不得只画成功 episode。
5. 从干净 clone 验证冻结配置、queue hash、checkpoint、receipt 和统计可重算；更新 living
   plan、README、CHANGELOG、ship-log，运行完整检查，commit 并 push `origin/main`。

## 实验问题与判定

“机群越大效率越高”是待检验假设，不是通过条件。主要 scaling 指标是
`area_under_N5_over_N2_time_curve`、`time_to_50_percent_of_N2` 和
`confirmed_targets_per_agent_minute`；同时报告 `N5/N2`、
重复覆盖、通信、碰撞和负载不均衡。若 8 机更慢，先由漏斗判断是任务容量、候选准入、
通信、冲突、执行还是感知瓶颈，不能修改数据把曲线做成单调。合理预期是在资源未饱和时
随 fleet 改善，随后收益递减；这比强迫 1<2<4<8 更可信。

视觉受限主结论只来自 haze。clear 的 `time_to_80_percent_of_N2` 可作为次要上界；haze/smoke
若达不到 80% 应按右删失报告，而不是延长时间或降低确认阈值。验证集最强基线的 `N5/N2`
必须位于 0.40--0.60：低于 0.40 说明任务/感知链几乎不可用，高于 0.60 说明缺少方法提升空间。

QD 的检验不是“archive 非空”，而是相同预算下 Q1R0 相对 Q0R0、Q1R1 相对 Q0R1 是否
提高 realised archive coverage/quality 和 N5/N2。RL 的检验不是“有 checkpoint”，而是
Q0R1 相对 Q0R0、Q1R1 相对 Q1R0 是否改善选择，并且在线 receipt 是否改变下一 token。

## 运行命令

```powershell
$python = 'C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe'
& $python tools/check_experiment_freeze.py examples/five_day_experiment_freeze.json `
  --private-test-seeds debug/native_runs/five_day_private_test_seeds.json
& $python tools/build_experiment_queue.py examples/five_day_experiment_freeze.json `
  debug/native_runs/five_day_queue.json `
  --private-test-seeds debug/native_runs/five_day_private_test_seeds.json
& $python -m pytest -q
& $python tools/check_repository.py
& $python -m ruff check src tests tools
& $python -m build
& $python -m pip install -e ".[dev]"
git diff --check
```

任何正式 runner 必须消费已生成 queue，而不是在代码内另写一套条件。正式执行默认使用
`tools/run_experiment_queue.py --backend-protocol batch`：一次加载 Isaac 场景，连续 reset
并处理一批 job；禁止为 534 个 job 各自启动一次 Isaac。`--backend-protocol job` 只用于单 job
smoke/debug。已有完整且 hash 校验通过的成功 artifact 直接采用，不因缺少可选日志重跑。
runner 尚未存在时 Gate G 明确为 open；不能把 queue、CPU preflight 或历史 runner 说成原生
N3-N5 结果。
