# C²-Explorer/MARSIM 复现与 CPU 兼容说明

<!-- direction-aligned-2026-08-01 -->
> **2026-08-01 状态对齐：** 本文保留原始证据。当前论文主线、文献审计和执行优先级以[当前研究方向与文献收口](当前研究方向与文献收口_2026-08-01.md)和[自有方法权威科研执行计划](自有方法权威科研执行计划.md)为准；AeroCityBench 保持只读，HM3D runtime 未验证不得写成正式结果。

## 结论先行

当前完成的是 **CPU/headless 兼容运行**，不是把 C²-Explorer 上游源码在原始 OpenGL 运行时下零修改复现。上游规划器、PID 参数、控制公式、动力学公式、场景、起点和资格判据没有改动；为了在本机无图形环境下运行，使用了上游已有的 CPU PCL 渲染路径，并在构建副本中关闭 5 处 200 Hz 热路径调试日志。

这项兼容改动不是降低速度门，也不是修改算法使结果变好。它只移除了每个控制周期打印 odom、RPM、torque、回调通知和 `R_des` 矩阵的同步 I/O。原始 logging-on 失败轮仍保留，作为调度失稳的诊断对照。

## 复现配置

| 项目 | 冻结值 |
| --- | --- |
| 场景 | `cubicle_office`、`octa_maze` |
| 无人机 | 2 架 |
| 起点 | 各场景上游官方起点 |
| 资源 | 16 CPU、12 GiB memory、14 GiB memory+swap、2048 PIDs |
| 规划速度 | 2.0 m/s |
| 资格硬门 | 分量速度 3.25 m/s，持续超限不得通过 |
| 观测 | 预热 12 s，正式观测 30 s |
| 证据 | odometry、pose 差分、PositionCommand、积分步长、跟踪误差、超速前上下文 |

## 结果

### 原始 logging-on 失败对照

`cubicle-office-cpu-2uav-diagnostic-v5-r6`：UAV-1 最大实际分量速度 4.437539 m/s，73 个样本越过 3.25 m/s，最长连续超限 0.455799 s；两架机最大积分步长为 82.370/145.435 ms。整轮命令最大分量只有 2.210979 m/s，超速事件中的最新命令速度均为零。

### logging-off 重复回归

| 运行 | 地图 | 最大实际分量速度（UAV-1/UAV-2）m/s | 最大积分步长（ms） | 硬门超限 | 状态 |
| --- | --- | ---: | ---: | ---: | --- |
| r7 | cubicle_office | 2.400440 / 2.175465 | 33.187 / 37.270 | 0 | PASS |
| r8 | cubicle_office | 2.233030 / 2.215275 | 28.581 / 25.826 | 0 | PASS |
| r9 | cubicle_office | 2.467744 / 2.367360 | 36.681 / 29.923 | 0 | PASS |
| r10 | octa_maze | 2.099297 / 2.233006 | 33.319 / 39.180 | 0 | PASS |

结构化证据位于：

- `reports/benchmark-qualification/c2/cubicle-office-cpu-2uav-diagnostic-v5-r7-hotlogoff/`
- `reports/benchmark-qualification/c2/cubicle-office-cpu-2uav-diagnostic-v5-r8-hotlogoff/`
- `reports/benchmark-qualification/c2/cubicle-office-cpu-2uav-diagnostic-v5-r9-hotlogoff/`
- `reports/benchmark-qualification/c2/octa-maze-cpu-2uav-diagnostic-v5-r10-hotlogoff/`

## 科研解释与限制

logging-on 与 logging-off 的差异支持如下解释：同步日志的 CPU/IO 竞争放大了连通图重规划造成的调度缺口；控制器内部固定使用 5 ms `dt`，动力学节点按墙钟间隔积分并在回调延迟时复用旧 RPM，因而合法的零速命令也可能出现跟踪失稳。四次 logging-off 回归只能证明这个兼容层在当前 CPU/headless 配置下有效，不能证明任意硬件、GPU 渲染或上游原始日志配置都稳定。

因此后续报告必须：

1. 把 logging-on 失败作为公开诊断对照，不删除或覆盖；
2. 记录兼容层的源码快照和 hash，并明确其不是 upstream exact reproduction；
3. 在换资源档位或渲染模式时重新验证，不能把当前四次 PASS 外推成普适结论；
4. 若再次失败，优先使用 `timing_events`、`pre_overspeed_context` 和最大步长证据，测试有界动力学步长；不得放宽速度门、删掉失败场景或用少量目标宣称通过。
