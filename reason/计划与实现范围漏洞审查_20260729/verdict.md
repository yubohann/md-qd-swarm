# 最终裁决：如何解释并完成“所有代码”

完成轮数：2

收敛：是

## 获胜立场

编号：`ARG-996A`

平均分：9.0/10

结论：完整实现当前权威阶段 M0-H、M0-V、M0-QD、M0-RFG 和 G0 的可运行闭环，并以机器测试证明其完整性；对尚未冻结或尚未获准的 M1--M5 外部环境、原生 Isaac、AeroCityBench public adapter 和 blind 流程，只保留 manifest admission 状态，不创建可被误用的假实现。

关键依据：

- 权威计划明令 G0 前禁止 native session、长训练和未通过相邻消融的复杂扩展；
- `aerocity-method` 当前没有代码，M0/G0 已经包含完整的合同、QD、RL、RFG、有效性、注册、证据链和五类测试工作，不是微型演示；
- 历史踩坑显示空壳 adapter、artifact 缺失、候选无 headroom、descriptor 无执行因果和 proxy 冒充正式结果比“代码少”更危险；
- 只有依赖外部冻结、昂贵环境或新权限的部分允许 `pending_admission`；本地纯 Python 的 M0/G0 要求不得用 pending 逃避；
- pending 对象必须有注册拒绝测试，确保不能进入 G0 或生成伪结果。

## 少数立场

- `ARG-F590`：失败在于把“所有”理解成跨越阶段门，最终有效部分仅剩 manifest 中登记未来对象。
- `ARG-A55D`：正确提醒不要过早实现复杂 GNN/native/高 UTD，但把 validator、RL 兼容核和泄漏门推迟会重复历史坑。

## 综合裁决

本轮“所有代码”的可核验含义是“当前权威阶段所有应当存在的代码”，而不是“一次性伪造整个多年实验路线”。M0/G0 完成必须包含可安装包、核心 schema、canonical hash、原子写入、ActionToken/receipt/provenance、deterministic graph、realised-QD archive/emitter/re-evaluation、pad+mask replay、masked duration-aware actor-critic 兼容核、任务有效性报告、历史防回归记录、预算与失败账本、实验注册、G0 汇总器和端到端 CLI。

测试必须覆盖单元、属性、集成、泄漏和性能回归，并包含失败路径；“能 import”“有目录”或“toy 分数好看”都不算完成。后续 M1--M5 只有在相应 gate 和外部依赖真实就绪后实施，不能用 fake adapter、常量结果或跳过测试来补齐表面数量。

## 置信度

高。剩余不确定性主要来自当前机器是否安装可用 PyTorch，以及外部 benchmark/Isaac 的未来版本，而不是 M0/G0 本地实现范围。
