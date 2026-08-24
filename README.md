# HM3D 多无人机三维探索

<p align="center">
  <img src="assets/demos/hm3d-scene-1.gif" alt="HM3D 多无人机探索场景" width="78%" />
</p>

<p align="center"><em>HM3D 派生室内场景中的多无人机协作探索。</em></p>

本目录只维护一条活动主线：在 HM3D 派生的室内三维可飞空间中，CF2X 机群依据公共稀疏三维测距、已投递的地图增量和真实执行结果进行同步团队探索。

**GitHub identity:** `hm3d-realised-qd` — outcome-grounded quality-diversity and reinforcement learning for target-free multi-UAV exploration in HM3D-derived 3D environments.

任务不设置隐藏目标、目标点或目标数量；正式方法不使用机载深度相机、RGB-D、完整网格或私有 ESDF。正式比较共享相同的初始状态、稀疏测距合同、通信约束、CF2X 动力学、守卫与物理时间预算。

唯一活动文档入口是 [docs/README.md](docs/README.md)。未列入活动索引的材料均已归档，不能用于当前训练、评测或论文结论。

## 当前状态

- P01 资产与许可证锁定：已有真实证据。
- P02 A-B-A reset：已有真实证据。
- P03 三维可飞空间、碰撞回放与自由高度反事实：已有真实证据。
- P04 公共稀疏测距观察合同：已有真实证据。
- P05 场景划分：已有真实证据。
- P06 H15：正式论文只使用四架 CF2X；H15 是 `N=4` 下 `physics_only/sparse_range_3d` 的两个真实运行单元。此前多机规模记录均为历史开发证据，不可进入论文。
- P07：已有 00626/00803 的 40 秒真实 PhysX engineering smoke；M5 工程 smoke 已可关闭，正式性能与训练数据仍未冻结。候选池已增加多机长路线合同与四机串行错时。
- P08：QD/RL 机制比较未启动正式主表，300 决策采集未开始。
- P09：正式预算、场景和主表未冻结。

因此当前不是正式实验结果阶段。禁止将工程 smoke、几何反事实或旧协议下的记录写入主表。

## 活动入口

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe scripts\audit_hm3d_formal_preflight.py --contract-only --output reports\hm3d-formal-preflight-contract-current.json
.\.venv\Scripts\python.exe -m pytest tests\unit\test_sensor_contracts.py tests\unit\test_hm3d_h15_assembler.py tests\unit\test_hm3d_h15_matrix_runner.py tests\unit\test_hm3d_formal_preflight.py
```

真实 Isaac 运行、HM3D 单元测试和静态检查统一使用
`C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe`；不要让
Inkscape 自带 Python 或裸 `pytest` 进入实验记录。若某个不依赖 Isaac 的工具使用
`.venv`，必须在该工具自己的输出中显式记录解释器路径，不能把结果混入 HM3D 合同测试。

Isaac 运行时的 CF2X USD 资产通过 `AEROCITY_CF2X_USD` 指定；嵌套在
IsaacLab 工程中的历史目录仍可自动发现。纯 Python 测试不需要该资产文件。

The performance test is a host-level regression smoke for the M0 toy path. Its
wall-clock limits are not HM3D or Isaac performance claims; run it separately
when diagnosing a busy workstation.

## 研究边界

主指标为 `Explored-Free-Flight-Volume-AUC_time`：在冻结的物理时间预算内，对真实稀疏测距已确认、去重后的可飞自由体积覆盖率曲线做时间积分。它只与同一连续 CF2X 合同下的方法比较，不能与 Habitat PointNav/ObjectNav 的 Success、SPL 或离散步数直接横比。

候选由公共三维前沿、已观测净空、公开通信状态和能量状态产生。所有方法可以选择水平、上升、下降和中继等同一批合法团队候选；方法差别只在候选选择和分配。无人机不读取楼层标签，也不“走楼梯”。

本项目的可证伪机制假设是：当规划与真实执行存在稳定差异时，按真实执行结果维护行为多样性档案，并只复用来源和上下文兼容的已执行片段，能够提高团队候选的选择效率。QD、RL、通信图、ESDF 和安全守卫均不是单独的论文贡献，必须由 P08 的机制比较证明其边际作用。
