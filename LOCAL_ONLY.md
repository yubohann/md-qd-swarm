# 本地隔离声明

> 当前方法状态：`realised-QD + RL` 固定主链；RFG 为链内改进；MIQD-compatible 为强基线；BCRR 失活。本文件只声明隔离与发布边界，不决定算法。

- 本目录暂不初始化 Git remote，不 push，不发布 package、checkpoint 或论文结果。
- AeroCityBench 是公开 benchmark 仓库；本目录是自有方法工作区。二者不得混合提交历史、私有 evaluator truth 或调参记录。
- 新对话可以读取 AeroCityBench 的公开 schema、train/validation 和开发 evaluator；不得读取 formal blind/private test。
- 若未来需要公开本目录，必须先完成许可证、第三方 NOTICE、数据泄漏、secret、checkpoint 和 blind-test transcript 审计，并由用户明确授权。
