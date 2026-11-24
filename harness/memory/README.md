# memory — L4 经验记忆（Wins & Traps）

**思路来源**：KernelArc 的"只存结论"共享记忆。

- 每题 `problems/<id>/wins_traps.md`：成功经验 ≤16 条（按带来的提升排序）+ 踩坑 ≤16 条（保留最近的）。
- **驱动写，agent 只读**。来源是 round_report 里 agent 提出的结论，但只有经过驱动测量确认后才写入：赢 → wins，正确但没赢 → traps，不正确 → traps 并注明原因。
- 跨运行、跨题的经验图检索与参考代际见 `docs/CROSS_RUN.md`（`harness/experience`、`harness/promote`）。
- 跨题通用的经验（如"H20 上某种 TMA 写法普遍有效"）由人整理进 `docs/knowledge/`。
