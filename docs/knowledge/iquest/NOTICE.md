# 来源说明

本目录的文档与数据取自 ForgeKernel 竞赛 harness 交接包（ForgeKernel-harness-2026-11-28.zip，
上游 [OpenBMB/ForgeKernel](https://github.com/OpenBMB/ForgeKernel)，Apache-2.0）：

- `ITERATION_REVIEW.md`、`IQUEST_2026_11_27.md`、`IQUEST_RANKED_SOLUTIONS.md`、`ranked_lessons.json`：原样复制。
  文内相对链接（`../../shared_knowledge/...`）指向交接包的目录，在本仓库里不可用；对应的
  `lesson.json` 已复制到 `lessons/<题>/<提交 ID>/`；`operator_families.json` 是交接包的家族信号表（skills.json），提交源码与 H20 回放压缩包（约 3 MB）没有复制，仍在交接包里。
- 回执链接和榜单名次属于原参赛账号 `KimLyu1997`，不是本队账号；只当作经验参考，不是本队成绩。
- 方法（成对统计、条件分歧处理）的实现见 `harness/review/`，是重新写的代码，没有复制上游源码。

题目是 IQuest 练习赛（2026-11-18 至 11-27）的题，不是九坤正式赛题。其中与本仓库同名的题
（kl-loss、matmul-swish、matrix-power、selu 等）规格是否一致需要对照本队题面确认，经验里的形状和阈值不能直接照搬。
