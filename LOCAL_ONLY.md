# Local-Only Boundary

本仓库可以发布代码、测试、公共配置、补丁和不含资产的文档。下列内容必须保持本地，不得加入 Git：

- HM3D `.glb`、纹理、转换后的 USD、语义标注和任何派生网格；
- Isaac Sim/IsaacLab 安装、缓存、扩展、模型权重和 checkpoint；
- evaluator-private 目标、机会真值、holdout 标识、原始传感器日志与运行录像；
- `AeroCityBench` 的任何内容，包括 public/train/validation 的本地副本；
- 第三方仓库、二进制、构建目录与未明确允许再分发的补丁以外源码；
- 原始调试记录、临时报告、性能剖析和个人环境文件。

`.gitignore` 已覆盖这些路径。发布前仍须检查 `git status --ignored` 和暂存区，确认没有资产、凭据或私有评测数据。
