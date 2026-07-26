# Sealed position map

- `ARG-C75A`: 保留完整 RB-SF-SAC、GPI、多 policy head、残差 critic、不确定度头和三阶段训练，按原 88 小时计划全部实现。
- `ARG-F74F`: 收缩为可归因核心：context-conditioned realised-behavior SF + 独立 task/cost critics + categorical SAC；严格区分 reward context 与 dynamics context，取消主线 GPI 和 residual。
- `ARG-8D0C`: 放弃 SF 创新，使用成熟 constrained discrete SAC/MAPPO，优先完成系统和实验。
