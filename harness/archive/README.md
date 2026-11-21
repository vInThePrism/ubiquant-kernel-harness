# archive — L4 血缘档案

**思路来源**：CompoundingKernel（保存所有正确版本，最优路径上常有先变慢后变快的中间版本）、KernelLife（按改动类别和 profiler 状态去重）。

- 存储：仓库根 `archive/`（sqlite + 源码快照），**驱动写，agent 只读**。
- 每条：源码哈希、题目、父版本、语言、各用例中位数、本地分、瓶颈类型、改动类别、round_report 摘要、时间。
- 入库条件：通过 hardened check（无论快慢）。
- 去重：同一父版本下，"瓶颈类型 + 改动类别"相同的只保留最快一个。
- 给 agent 的视图：命令 `harness archive summary <id>` 输出精简表（前 N 个最快 + 每个分支的代表），不给全量。
