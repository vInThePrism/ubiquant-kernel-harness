# harness/（人类所有 · agent 只读）

判卷人与护栏。**agent 不得修改本目录**；本目录的文件哈希由 `guard` 校验。

计划中的统一入口（**未实现**）：`harness <subcommand> <problem_id> [options]`

| 子命令 | 目录 | 回答的问题 |
|---|---|---|
| `lint` | `lint/` | 源码会不会被平台静态检查拒绝？ |
| `check` | `check/` | 在更宽的 shape 集合上结果对不对？ |
| `bench` | `bench/` | 按平台口径跑多快？本地分是多少？ |
| `profile` | `profile/` | 为什么慢？瓶颈是哪一类？实际启动了哪些 kernel？ |
| `pack` | `pack/` | 能否生成合规的单文件提交物？ |
| `guard` | `guard/` | agent 有没有改不该改的东西？ |
| `loop` | `loop/` | 如何一轮接一轮、无人值守地调度 agent？ |

## 通用约定

- 所有命令：**机器可读 JSON 输出到 stdout**，人读日志到 stderr。
- 退出码：`0` 通过；`1` 被测对象不合格（违规/错误/不过）；`2` harness 自身错误（环境、配置缺失）。区分 1 和 2，避免把基础设施故障当成 kernel 的失败。
- 所有命令只从 `problems/<id>/problem.yaml` 读取题目参数，不接受命令行覆盖精度或 shape。
- 随机性：每次调用使用新种子并写入输出，便于复现。
