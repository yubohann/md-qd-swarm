# Realised-QD for HM3D Multi-UAV Exploration

这是面向真实四旋翼执行约束的三维多无人机探索研究代码。它研究如何在昂贵、部分可观测的室内三维场景中，用真实执行回执维护行为候选库，并且只复用来源和执行条件可核验的协作片段。

```text
公开三维观测与合法团队候选
  -> 基于真实执行的行为多样性候选库
  -> 候选选择强化学习
  -> 受保护的 CF2X 执行
  -> 执行回执与真实行为描述
  -> 基于来源证据的片段复用
```

## 当前状态

- 已公开：协议、核心实现、单元测试、P01--P09 脚本与最小基线配置。
- 尚未公开也尚未声称：HM3D 正式结果、模型权重、转换场景、私有目标真值或运行视频。
- 正式主图最多五行：随机公共候选、效用-代价拍卖、固定高度二维反事实、通过共同协议 smoke 的图多智能体参考，以及本方法。
- `AeroCityBench` 不在本仓库的读取、训练、适配或发布范围内。

## 安装与检查

需要 Python 3.11 或更高版本。基础协议和测试不需要 HM3D 资产或 Isaac Sim；训练相关测试需要可选的 `torch`。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,rl]"
python -m pytest -p no:cacheprovider
python -m ruff check src tests scripts
python scripts/validate_repository.py --root . --output reports/repository-validation-report.json
```

`reports/` 中的输出始终是本地产物，不会提交。HM3D/Isaac 脚本在缺少合法资产、运行时或所需证据时会失败，不会制造正式实验结果。

## 文档

- [执行计划与论文主张](docs/自有方法权威科研执行计划.md)
- [相关工作与开源实现审查](docs/三维多无人机探索相关刊会与开源实现审查_2026-08-02.md)
- [完整文档索引](docs/README.md)

## 发布边界

本仓库采用 [LICENSE](LICENSE) 中的权利保留条款发布。它不包含 HM3D 资产、Isaac Sim 内容、第三方源码、模型权重、私有评测数据、原始运行日志或 AeroCityBench 内容。使用者需要自行获得数据与运行时的合法访问权限。
