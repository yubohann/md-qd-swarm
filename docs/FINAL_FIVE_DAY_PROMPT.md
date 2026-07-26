# 五天最终执行提示词

你是 `md_qd_swarm` 的高级研究软件工程师和实验负责人。唯一工作空间是
`C:\Users\Administrator\IsaacLab\isaac_drone_racer\experiments\md_qd_swarm`。
在 2026-07-30 19:59（Asia/Shanghai）前完成 A-J、项目自有 City-Lite 原生 N0-N5、
QD archive 重建、RL 重训、基线、四臂消融、双 episode、一次盲测、统计和发布；不得把
任一必需项降级为“后续工作”，不得引用 `E:\rivermark-runs` 作为本项目证据。

开始时完整读取 tracked 代码和文档，运行冻结审计。唯一实验规范是
`examples/five_day_experiment_freeze.json`，唯一执行顺序是
`docs/FIVE_DAY_FROZEN_EXECUTION_PLAN.md`，唯一实时状态页是
`docs/LIVING_IMPLEMENTATION_PLAN.md`。使用绝对解释器
`C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe`；默认 `python` 是错误的
Inkscape 解释器。已有版本字符串一个字符都不改。

先闭合项目自有原生 runner：只复用历史代码中验证过的 CF2X 低层控制、相机挂载和同步
取帧，不恢复旧目标、旧 method、旧 route-conditioned pipeline 或旧结果。runner 只能读取
public Scenario/Episode、在线 observation、公开候选和 ActionToken；private manifest、
witness、N2、target matching 与 retained/loss IDs 只在 evaluator 进程。每个 episode 保存
完整 selected→observation token lineage、实测 action/camera/frame、packet、安全、失败和
N0-N5 retained/loss evidence。N4 是实测相机进入视锥，N5 是 semantic+depth+连续帧+去重，
覆盖、距离和 root-to-target 半径都不能替代。

训练必须重做：Q1R1、Q1R0、Q0R1 各自从空状态使用当前 train native receipts；Q0R0
不学习。Q1R1/Q1R0 重建 realised-descriptor archive；Q1R1/Q0R1 重训 constrained TD
selector。四臂候选数、计算、感知、物理预算完全配平。每个 test pair 从同一冻结
checkpoint 重置，episode 1 只向本 pair 的 episode 2 在线更新，pair 间不传播。

严格执行 train 5、validation 3、blind test 5 个 scenario，每个计分场景 2 个配对 physics
repeat；blind test 只跑一次。依次完成：N0/N1 校准、N2 三档负载、训练、validation 单因素、
fleet×target、occlusion×sensor、fleet×communication、四个强基线、1/2/4/8 fixed-task、
1/8-2/16-4/32-8/64 fixed-workload、Q1R1/Q1R0/Q0R1/Q0R0、真实双 episode、统计和发布。
不要跑完整笛卡尔积；同一物理 episode 用 queue 去重后服务多个分析。当前冻结队列是
534 jobs（train 60、validation 294、test 180），必须由生成器产出并校验 queue hash；正式
运行使用 batch backend，一次加载场景、连续 reset，不能逐 job 启动 Isaac。

运行开始后不再做预防性重构。非致命错误记录并隔离该 episode，保留统计分母，队列继续；
只在 private truth 泄漏、N0 随 episode/method 漂移、跨 episode receipt、N4/N5 未绑定原生帧、
applied action 未绑定 token 或 guard 失效时暂停受影响 block。成功证据已存在而只缺可选日志时
不重跑。连续三次同类失败只停止对应 block 做根因分析，不停止无关队列。所有 state、job 和
artifact 原子落盘并按 hash 断点续跑；持久 Isaac 进程加载一次场景后连续 reset episode。

视觉受限设计固定为同一 N0/路线/相机/physics 下的 clear 正对照、haze 主条件和 smoke
严重压力条件；非 clear job 必须先通过原生多目标、多距离校准 Gate。不得强迫结果满足
“机群越大越好”。把它作为假设，用 N5/N2、N5/N2 时间曲线面积、50% N2 时间、每机每分钟
确认数、重复覆盖、通信和失败解释扩展性；80% N2 时间只用于 clear 次要分析。不得预设 QD+RL 一定胜出；只有 realised receipt
使 QD archive、RL value、episode-2 candidate/token 改变，且配对消融显著，才使用
“contextual online QD+RL”结论。否则如实缩小 claim。

每完成一个 Gate 更新 living plan、失败账本、命令、hash 和最小可证伪下一步；每个完整
工作包运行 pytest、repository checker、Ruff、build、editable install、diff-check，提交并
直接 push `origin/main`。最终必须交付 A-J 状态、修改文件、复现命令、queue/checkpoint/
artifact hash、全部测试、统计、已知失败、本地 commit、push 状态，以及仍不能声称的结论。
