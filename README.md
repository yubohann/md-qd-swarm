# Realised-QD for HM3D Multi-UAV Exploration

本仓库研究真实四旋翼执行约束下的三维多无人机无目标协作探索。多机从公共传感观测构建局部 belief，在共同候选池中选择安全可执行的团队探索计划，并且只用真实执行回执更新行为多样性和片段复用。

主任务不是为每张 HM3D 场景布置隐藏目标。没有人工目标点、目标数量、目标机会或 confirmed-recall；主指标是 `Explored-Free-Flight-Volume-AUC_time`。

完整任务边界、P01--P10 入口和最小基线在[当前执行说明](docs/HM3D无目标三维协作探索执行说明_2026-08-02.md)中。旧路线、目标搜索和 C2 调试材料已移入 `archive/2026-08-02_pre_target_freeze/`，不属于当前实验。

本机测试只能通过 `powershell -ExecutionPolicy Bypass -File scripts/run_verified_tests.ps1 -q` 运行。该入口固定 IsaacLab Conda Python，并在执行前验证 `pytest` 与 `isaaclab.app.AppLauncher`；禁止使用 PATH 中的裸 `python`。

HM3D 原始资产、转换后的资产、Isaac Sim 内容、权重、原始日志和 AeroCityBench 内容均不随仓库发布。AeroCityBench 不在本仓库任何读取、训练、适配或发布范围内。
