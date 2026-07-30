# FALCON 资格测试容器

该镜像只补齐 FALCON README 明示的系统库和第一次实际配置发现的
`eigen_conversions`。它不包含 CUDA 或 Open3D 0.18，因此镜像构建成功不代表
FALCON 已构建或已复现。

上游 checkout 以只读 bind mount 方式进入容器，任何兼容补丁必须放在独立构建副本，
不得写回 `external/baselines/falcon-official`。
