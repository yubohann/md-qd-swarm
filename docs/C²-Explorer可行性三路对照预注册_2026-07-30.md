# C²-Explorer 可行性三路对照预注册

日期：2026-07-30

状态：`PRE_REGISTERED / NOT_EXECUTED / DEVELOPMENT_ONLY`

## 目的

在训练 realised-QD + RL + RFG 前，先用同一个 `cubicle_office`、两架无人机、同一起点、30 秒预算和真实 `360°/90°` LiDAR 合同，判断当前三维目标搜索任务是否“可解但不饱和”。这不是算法比赛，也不产生 QD、RL 或 RFG 成绩。

三路固定为：

| 角色 | 轨迹/动作来源 | 能否读取目标 | 作用 |
| --- | --- | --- | --- |
| `native_frontier` | 未修改的 C² 原生 frontier 探索器 | 否，只读取上游公开几何 | 强公开基线 |
| `public_sweep` | 只由公开几何、起点和冻结规则生成的固定扫描 | 否 | 防止把原生规划器当成唯一可行路线 |
| `evaluator_oracle` | 评估器内部、目标感知的上界路线 | 是，但仅在评估器进程内 | 判断目标生成与预算是否存在可达上界 |

三个结果必须使用同一 evaluator manifest hash、相同确认分母和同一个 30 秒预算。报告只保存聚合数字；目标坐标、目标 ID、位姿和 `source_observation_id` 留在 `private_eval/`，不得进入方法输入、replay、checkpoint 或 Git。

## 不可更改项

- 上游 C² planner、cascade PID 和 MARSIM 四旋翼动力学方程不改；`public_sweep` 即使采用 MARSIM 低层 PositionCommand，也必须标为“控制级开发诊断”，不能冒充 C² planner。
- 不依据任何一条分数移动目标、扩大 range/FoV 或缩短 dwell。
- LiDAR 的点云、建图体素增长和已确认目标数量是不同的量，不能相互代替。
- oracle 只用于评估器上界，绝不作为方法、训练数据或 public baseline。

## 通过条件

冻结在 [c2_feasibility_bracket.json](../configs/external/c2_feasibility_bracket.json) 中：8 个合法目标、oracle 最终 recall 至少 0.5、至少一个公共非学习路线至少确认 0.125、公共路线不高于 0.875，且 oracle 比最强公共路线高至少 0.125。

这些是任务有效性的最低条件，不是为了卡住项目的额外 gate。任何条件不满足时，结论只能是“需要分别检查目标分布、时间预算、路线安全性和传感器合同”，不能归因于 QD+RL+RFG。

## 当前状态

审计器、JSON schema 和 fail-closed 单元测试已经就绪；三条冻结运行尚未全部完成，因此当前结果应为 `NOT_READY`。原生 C² 已有一次运行时 witness，但不能替代这套统一三路对照。
