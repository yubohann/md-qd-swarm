# C²兼容三维训练与泛化执行说明

日期：2026-07-31

状态：`TRAINING_NOT_READY / C²a COMPLETE / C²b-C²c AND MAP-FAMILY ADMISSION REQUIRED`

本文件用浅显语言说明：我们以后怎样在 C² 上训练 `realised-QD + RFG-enhanced RB-SF-SAC`，以及为什么现在不能直接开始长时间训练。科研执行权威仍是[自有方法权威科研执行计划](自有方法权威科研执行计划.md)。

## 1. 先说结论

C² 官方仓库目前有三张固定地图：`cubicle_office`、`open_plan_office`、`octa_maze`。

三张图足够让我们检查：无人机是否真的在三维点云、轨迹规划和四旋翼动力学中工作；但不够让深度强化学习学会泛化。原因很简单：即使每张图换一千次目标位置，它仍然是在同一组走廊、墙面和遮挡关系里练习。

因此，我们不是把 C² 丢掉，而是分工使用：

```text
官方 C² 三图
  -> 接入、复现、外部检查

大量 C²-compatible 新三维地图
  -> QD + RL + RFG 的开发训练和机制调试

冻结的 C²-compatible holdout + 官方 octa_maze
  -> 配置冻结后的泛化检查

AeroCityBench
  -> 未来冻结后再做公开接口与高保真验证
```

`C²-compatible` 不是冒充“官方 C²”。它表示新地图继续使用 C²/MARSIM 已有的 LiDAR、候选轨迹、避障、轨迹优化、四旋翼动力学和 PID 执行链，只是把飞行场地换成我们已登记来源和许可证的新 `.pcd` 地图。

## 2. 一次训练回合到底做什么

可以把一次回合想成“给无人机一张新建筑地图，让它在有限时间内找到尽可能多的隐藏目标”。流程是：

```text
1. 选一张 development 地图
2. 随机设置无人机起点、任务随机流和评测器私有目标
3. C² 根据 LiDAR 和当前已知地图，生成多条合法、可飞的候选路线
4. QD 保存不同但有效的候选经验；RL 判断当前应执行哪一条
5. C²/MARSIM 用真实四旋翼动力学和 PID 执行唯一的一条路线
6. 评测器只检查无人机实际看到的画面/点云证据是否满足确认条件
7. 把真实执行结果写回 QD、RL replay 和 RFG
8. 下一个决策窗口重复
```

这里的分工特别重要：

- **C²** 负责“路线是否真的能飞、能否避障、无人机是否遵守动力学”。
- **QD** 负责“不要只保留一种搜索方式，而是保存多种有效分工和搜索行为”。
- **RL** 负责“这次地图、当前进度和候选路线下，选哪一种更合适”。
- **RFG** 负责“只有在片段的无人机、时间、路线和回执都一致时，才复用已经付出过执行成本的经验”。

所以我们的方法不会从 Python 直接画一条任意 B-spline 然后要求 C² 执行。它必须从 C² 已产生、已经校验的合法候选中选择，保证分数提升不是靠飞一条不真实的路线换来的。

## 3. 目标怎样不泄漏给算法

评测器可以知道所有隐藏目标在哪里，算法不可以。算法只能得到：

- LiDAR/点云、当前公开地图、无人机状态和合法候选；
- 对**已经执行的真实观察**，是否完成了合法确认的 receipt；
- 任务收益和安全/时间等成本回执。

算法不能得到：目标坐标、还剩多少未看到的目标、oracle 路线、另一个候选本来会不会找到目标，或 holdout 地图标签。

一次确认还必须通过 `range + FoV + LOS + surface orientation + dwell + source_observation_id`。距离接近、地图中路过或评测器事后知道目标存在，都不算找到。

## 4. 怎么从三张图变成可训练的地图族

训练注册表是 [c2_training_suite.json](../configs/external/c2_training_suite.json)。它现在明确要求：

| 角色 | 最低数量 | 作用 |
| --- | ---: | --- |
| C²-compatible development | 12 张、至少 3 个布局族 | 调 QD、RL、RFG |
| C²-compatible frozen holdout | 4 张、至少 2 个布局族 | 冻结后检查泛化 |
| 官方 C² development | cubicle + open plan | 外部接入与开发检查 |
| 官方 C² holdout | octa maze | 冻结后外部检查 |

一张新图要注册，至少要有：

1. `.pcd` 路径与 SHA-256，确保以后是同一张图；
2. 明确来源和可再分发许可证；
3. 它属于哪一种布局族；
4. 它在 `connectivity`、`occlusion`、`vertical_profile`、`scale` 上怎样不同；
5. reset、目标机会、候选轨迹和公平预算检查。

例如，真正不同的地图族可以包括：开放办公区、密集隔断办公区、长走廊/分叉区、多高度观测区。它们必须真实改变连通性、遮挡或高度/尺度，不是把同一张图旋转、镜像或只换家具一点点。

当前地图族清单是 `PLANNED`，没有虚构出任何不存在的地图，因此训练审计正确返回 `TRAINING_NOT_READY`。

## 5. 什么时候反复调 QD、RL 和 RFG

不是现在，也不是拿最终保留场景反复试。正确顺序是：

```text
C²b/C²c 和地图族准入
  -> 1 个 seed 检查接口和训练不会出错
  -> development 地图上的 3-seed pilot，估计方差和资源
  -> 写一个假设，只调一类机制
  -> 在同样预算的 development 地图复验
  -> 冻结配置
  -> 一次性运行 C²-compatible holdout 和 octa_maze
```

可以反复认真调整，但每次必须知道自己在改什么：

| 模块 | 可以调整 | 不能做的事 |
| --- | --- | --- |
| QD | descriptor、cell、archive 容量、emitter 比例、重评估 | 伪造不同 candidate，或让 QD 得到更多执行预算 |
| RL | 状态/候选编码、奖励和成本权重、学习率、replay、batch、更新频率 | 使用目标真值、额外 planner calls 或挑最好 seed |
| RFG | 片段长度、provenance gate、interaction residual、采样比例 | 让未执行片段产生标签，或宽松地跨时间/无人机共享 |

如果结果不理想，先检查地图是否过易/过难、目标是否可观测、候选是否足够多、预算是否公平、训练是否稳定，再判断是 QD、RL 还是 RFG 的机制需要调整。一次失败不是删除 QD、RL 或 RFG 的理由。

## 6. 现在还差什么

现在先完成 C²b：让运行时 LiDAR、目标确认和实际轨迹回执成为同一条可审计链；再完成 C²c：让 random、frontier、greedy/auction 和 learning 在同一时间、候选和失败分母下比较。

与此同时可以准备有许可的新三维 `.pcd` 地图，但没有通过每图准入前不能训练。当前命令：

```powershell
uv run --frozen --extra rl --extra dev python scripts/audit_c2_training_suite.py `
  --output reports/benchmark-qualification/c2/training-suite-audit-v1.json
```

当前该命令预期退出码为 `8`，状态为 `TRAINING_NOT_READY`。这不是失败，而是防止我们在三张固定地图、未闭合目标回执链的条件下浪费长时间训练。
# 2026-07-31 运行时状态补充

本文件中的训练顺序不变，但 C² 进入正式方法矩阵前增加一个很小的
运行时稳定性判定：

1. 先用锁定的上游 C²/MARSIM、无 overlay、无目标触发、无 GDB 跑
   预触发控制，记录容器的真实退出时间、roslaunch shutdown 原因和每个
   子进程退出码。
2. 必须能区分“运行期主动 abort”和“清理期 SIGINT/SIGABRT”。仅看到
   `boost::lock_error` 不能直接归因于 QD、RFG 或 RB-SF-SAC。
3. C² 在该门槛通过前只作为三维载体/机会编译开发环境，不产生方法胜负
   结论，不开始长时间 QD/RL 训练。
4. 门槛通过后，训练顺序仍是：公开场景生成训练集 -> 固定验证场景调参
   -> 冻结 holdout 测试；realised-QD、RFG 和 RB-SF-SAC 主链保持不变。

截至本补充记录，C² 仍为 `VALIDITY_NOT_READY`。已有结果证明任务不是
“扫一圈即可完成”，但尚未证明原生运行时在无触发、无 overlay 条件下能
稳定存活到完整观测窗口。
