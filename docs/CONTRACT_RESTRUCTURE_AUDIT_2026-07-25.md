# 2026-07-25 合同重构与复查记录

## 结论

本轮没有继续训练，也没有通过调整路线宽度、相机距离或阈值掩盖问题。
实际修复的是隐藏场景、实验条件、方法输出、物理执行和评分之间的身份边界。

此前反复卡住的根因可以用一句话概括：同一个 `TaskSpec` 同时代表“题目是什么”
和“用什么条件答题”，宽松的 route/token/receipt 又允许后续自行声明结果。
这样既无法做公平配对实验，也无法证明 N3-N5 来自真实执行。

## 已实测的历史漏洞

| 漏洞 | 原行为 | 本轮处理 |
| --- | --- | --- |
| 改 fleet/sensor 会换目标身份 | 一个 `task_hash` 同时参与目标 ID 和实验条件 | 拆为 `ScenarioSpec` 与 `EpisodeSpec`；目标只绑定 `scenario_hash` |
| 相机俯角改变目标位置 | 生成器用 Episode sensor 筛候选 | taskgen-4 的 N0 仅用传感器无关结构暴露；N1 才使用 Episode sensor |
| 错误或被篡改的 scene catalogue 仍生成 | 只比较 `scene_id` 或自报版本字符串 | 三个 scene 字段逐一核对，并把 canonical catalogue 内容摘要写入 `ScenarioSpec` |
| `local_occupancy=0` 被写成 0.08 | 使用 `max(0.08, value)` | 低占用 support 被拒绝，输出保留原测量值 |
| 空 heading 被接受 | heading 校验是条件式 | 每机、每 waypoint 必须有有限 heading |
| 伪造 PublicContext 被接受 | 只比较 public hash | 从 public Episode 投影构造并逐字段验证 |
| route 直接提交隐藏 target IDs | N3 读取 `route.target_ids` | route/proposal 只含公开 ViewPose 和 heading；evaluator 私下计算 N3 |
| 不完整/负数/cross-episode receipt 可计分 | receipt 构造和 evaluator 均未 fail closed | 完整 lifecycle、有限非负值、episode/token/集合关系全部强制验证 |
| QD descriptor 固定除以 8 | 非 8 目标任务尺度错误 | 使用冻结 `ScenarioSpec.target_count` |
| RL value 不随 context/几何变化 | 只按 candidate ID 存储 | 使用离散 context cell + versioned route-geometry digest；archive 按 context 与表示版本分区 |
| 方法仍能拿到 private spec/token | 构造和更新接口泄漏隐藏身份 | 方法只接收 public spec，输出 `ActionProposal`，runtime 授权 token，并投影 public outcome |
| 方法消融会改变物理 episode 身份 | `factor_arm` 和 `method_id` 被放进 `EpisodeSpec` | 独立 `MethodSpec`；四个 treatment arm 共享同一 `episode_hash`，只改变 `method_hash` |
| method outcome 暴露隐藏 target ID | public outcome 复制 evaluator 的 N4/N5 ID 集 | method 侧只接收计数；目标 ID 仍留在 receipt/evaluator |
| 未通过 N3 的 receipt 可先污染在线更新 | outcome 投影只检查 token，不检查几何机会集 | 投影必须接收 evaluator 已准入的 N3 集合，超集 fail closed |
| N1 与 N3 使用不同 yaw 宇宙 | N1 只用 ViewPose 默认朝向，N3 允许命令 heading | N1 对合法可控 yaw 取并集，N3 仍严格使用实际命令 heading |
| manifest 可删除 witness 声明 | 空 witness 集是有效集合的子集 | 声明必须是完整且至少含两个成员的重算 witness 集 |
| 不同分箱配置共用 method hash | `bins` 是未哈希构造参数 | descriptor/context bins 进入 MethodSpec；实现只能读取已哈希配置 |
| reward 和当次时限未绑定 receipt | caller 额外传任意 AUC；receipt 只比总 episode budget | reward 由准入确认计数计算；剩余预算进入 proposal/token，超时 fail closed |
| 合法但被替换的 bundle 可通过 | 只检查几何合法性 | 保存 manifest hash，重新确定性生成 manifest，并全量核对 public ViewPose |
| method 私有导入检查可绕过 | 只拦截少量 `from` 名字，包导入、绝对导入和聚合出口仍可拿到私有对象 | 改为最小公开 ABI 白名单，并把直接、相对、包级和常见字面动态导入写成检查器回归测试 |
| evaluator 静默修剪矛盾 N2 | 对 oracle 的 `reachable_ids` 与 N1 求交，掩盖“声称可达但根本不可见” | N2 必须已经是 N1 子集，否则整份 reachability evidence 被拒绝；capacity proxy 也按 Episode sensor 重算 witness |
| funnel 可接收替换后的 manifest | CLI 会重生成，但直接 evaluator 入口只看相同 `scenario_hash` | funnel 重新生成并逐字段核对冻结 manifest，不能靠相同 hash 自报身份 |
| JSON 外层 hash 和未知字段被忽略 | validator 只读取内层对象，丢弃 envelope/manifest 的多余内容 | private/public envelope、manifest 和 bundle metadata 全量、规范 JSON 核对 |
| `frozen=True` 内部仍可变且 hash 有数值别名 | 调用者传入的 list/set 可事后改内容；`True==1`、`6`/`6.0`、`-0.0`/`0.0` 产生错误准入或不同身份 | 整数拒绝 bool，数值规范化，序列/集合防御性冻结后再计算 hash |

## 当前代码链

```text
ScenarioSpec(private seed + catalogue hash) -> TargetManifest(N0, scenario_hash)
ScenarioSpec.public_spec + EpisodeSpec.public_spec -> PublicContext
EpisodeSpec.public_spec + treatment arm -> MethodSpec
PublicContext + MethodSpec -> QD/RL -> ActionProposal(no private episode identity)
EpisodeSpec + MethodSpec + ActionProposal -> runtime ActionToken
ActionToken -> evaluator ConfirmationSnapshot -> complete ActionReceipt(private evidence)
ActionReceipt + evaluator-admitted N3 -> count-only PublicActionOutcome(method update)
manifest + episode + route geometry + receipt -> N0-N5 report
```

静态仓库检查会阻止 method 包通过常见直接、相对、包级或字面动态导入重新取得 private
`ScenarioSpec`、`EpisodeSpec`、`TargetManifest`、`ActionToken`、完整 `ActionReceipt`、
evaluator/oracle/taskgen/scene 或私有 outcome 投影函数。它是 CI 静态边界，不是恶意代码安全沙箱；
反射、运行时注入和独立进程权限仍必须由 Gates G/H 的多进程 runner 隔离。

## 可复现实测结果

- 本节的 `81` 个 pytest 是当时的历史快照，不是当前测试总数；它包括伪造 context、空 heading、错误朝向、不完整/非有限 receipt、
  cross-episode token、未知 ViewPose、target-ID-free N3、独立 MethodSpec、无 ID outcome、
  N3 投影准入、context-cell 复用、防 replay、catalogue/manifest/envelope 篡改、N2 矛盾、
  防御性不可变和方法私有导入测试。
- repository checker 通过，覆盖 `23` 个 Python 文件。
- Ruff 通过。
- 旧 `taskgen-2` 的 54/54 容量矩阵只证明规则圆环能够补足坐标，随后被 `taskgen-3` 取代；两者现在都不是现行生成合同。
- 历史 `taskgen-3` 冻结矩阵（8/16/24/32/48/64 x 三种空间模式 x 三种遮挡层级）为
  54/54；64 目标聚簇的默认半径已经是 6 m。显式指定 4 m 且容量不足时才会
  fail closed，要求增大半径或降低目标数，绝不会静默复制目标补数。现行版本是
  `taskgen-4`，移除了 generation camera/range 并增加真实 z 薄层拒绝；正式原生容量仍待重测。
- 相机反例：同一 8 目标 scenario 中，单独将 range `14 -> 6 m` 时 N1 仍为 8；
  使用 `30 deg` 俯角和 `30 x 30 deg` 窄 FOV 后 N1 降为 1。
  因此距离、姿态和 FOV 必须分别校准，不能只调识别距离。

## 尚未解决，禁止夸大

1. CPU 分布已改为连续三维硬核分散、显式中心聚簇和 mixed 组合；原生 City-Lite 结构域尚未导出。
2. CPU 遮挡已由 eligible/blocked ViewPose、遮挡比、可见方位范围和最近 witness 决定；
   仍没有 Isaac raycast、rendered depth 和可见面积证据。
3. `local_occupancy` 已改为可追溯的 CPU 结构邻域 proxy，但不是原生 mesh/voxel 实测。
4. low-heavy/balanced-3d/high-access 已连续采样并要求至少三个高度带；`stratified-4` 仅保留诊断。
5. `compute_capacity_proxy` 不是理想最优多机路线；它明确标记为
   `capacity-proxy-v1`、`formal=false`，不能用于论文正式 N2 难度结论。
6. 当前 N4/N5 只有严格合同，没有原生 Isaac 相机帧、语义/depth 和多帧确认闭环。
7. CPU 测试和生成容量矩阵不是方法实验，更不是论文结果。

## 后续施工顺序

1. 从原生 City-Lite 资产导出结构 ID、collider、可飞域和 SAR overlay，关闭 Gate B。
2. 将已验证的 CPU 三维点过程接到原生结构支撑域、mesh occupancy 和失败账本，关闭 Gate D。
3. 用 Isaac raycast/depth 标定 N1 与遮挡分箱，关闭 Gate E。
4. 在 1/2 机小实例实现有证书的 N2，再扩到 4/8 机有界求解，关闭 Gate F。
5. 接原生 controller/guard/camera，使 token 到 receipt 的 N3-N5 物理链闭环。
6. 最后才运行冻结 task 上的 Q1R1/Q1R0/Q0R1/Q0R0 配对实验。

只要第 1-5 项未完成，就不启动正式训练，不发布方法排名。
