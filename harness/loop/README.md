# 搜索驱动

从仓库根目录运行 `python -m harness.loop --help`。每次启动先测当前源码。模型命令在 `agents.toml`，编码轮和反思轮分别在临时工作副本中运行，驱动在会话结束后检查可导出的文件。调试日志在 `logs/`。

`--eval local` 对初筛胜者执行 B-A-A-B；`local+platform` 在本地初筛后向平台发候选；`platform` 只走网页。两种平台模式都复测暂时领先的候选。正式赛逐次人工确认。晋升由驱动判定并提交至当前工作分支。

[评审与验收步骤](../../docs/HARNESS_REVIEW.md) 包含 GPU 锁、隔离边界、实际测试范围及待办。`docs/ARCHITECTURE.md` 中的 bwrap、锁频和多祖先搜索仍是设计。
