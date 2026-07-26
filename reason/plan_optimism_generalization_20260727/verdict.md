# Verdict：RB-SF-SAC 计划的乐观偏差、泛化与收缩边界

- 完成轮数：2
- 收敛：是

## Winning Argument

- ID：`ARG-F74F`
- 揭示：可归因的 context-conditioned realised-SF + task/cost critics
- 平均评分：8.67/10

当前计划确实过于乐观。最大理论错误是把烟雾、通信、先验误差和故障都当成 reward-context，
然后用固定 `psi` 和 `w(c)` 声称价值重组；这些因素会改变 observation、option duration 和 transition
dynamics，标准 SF/GPI 保证不适用。最大工程错误是同时要求多 policy head、GPI、learned residual、
uncertainty、cost critics 和完整 online SAC，导致失败不可归因且无法在当前窗口完成全部消融。

## 修订后的主算法

保留 `RB-SF-SAC` 名称，但把核心限定为：

1. context-conditioned successor critic 从 native receipt 学 target-free realised behavior；
2. 独立 task critic 学 evaluator-admitted 增量确认，避免 SF proxy 替代真实任务；
3. 独立 cost critics 与 dual update 进入 categorical SAC actor loss，硬 mask/guard 仍权威；
4. reward preference `c_r` 可以重组行为权重；dynamics context `c_d` 必须 condition critic 并在线适应；
5. 删除主线 residual 和多-head GPI，uncertainty 只承担 OOD 保守惩罚和拒绝。

## 证据边界

- QDAC（ICML 2024）直接支持“value critic + SF critic + adaptive Lagrangian 共同更新 actor”，但其
  constraint 是技能 descriptor attainment，不是物理安全。
- SafeDreamer（ICLR 2024）支持 reward/cost 分离和 Lagrangian 进入规划/actor 更新，但世界模型
  在本项目中会扩大模型偏差，不应照搬。
- Full-Gradient SF（2026 preprint）指出非线性 semi-gradient SF 的收敛风险，要求把 SF Bellman
  residual 和 target/full-gradient 消融列为 admission。
- 没有直接工作已经解决本项目完整组合；创新有空间，但不能据此假设泛化自然成立。

## 泛化判定

只在一个 geometry 上变 target seed 不能证明泛化。最低证据必须分开报告：

- 同 geometry 的 held-out start/target/context interpolation；
- held-out corruption/fault/visibility/communication block；
- 至少一个 test-only geometry 或明确限制为 City-Lite family；
- cold-start 与 online adaptation regret；
- OOD detector 的拒绝率、误拒率和 fallback 表现。

## 时间裁决

88 小时不能同时可靠完成 backend、正式 N1/N2/N3-N5、六类 native structure、全部强基线、完整
算法、三 seed 训练和盲测。计划必须先通过 toy optimum、native receipt overfit 和
leave-one-context-out 三道 RL admission；未通过就阻断论文，而不是启动大矩阵。时间窗仍用于完成
尽可能多的关键路径，但不再承诺到点自动得到论文级结果。

## Confidence

高。收缩方案有 QDAC/SafeDreamer 的组件先例，也保留了 receipt-grounded joint-option SF 的真正
差异；剩余主要不确定性是 native receipt 吞吐和第二 geometry 是否能及时建立。
