# loop — 驱动（沙箱外运行）

**复用**：autokernel `program.md` 的循环骨架；flashinfer-contest skill 的"先查参考、按 shape 分档、每轮归档"纪律。**自写**：驱动脚本、bwrap 封装。

## 每轮
1. 选题与父版本（默认当前最优；连续 N 轮无提升 → 从档案挑其他分支，并在指令里强制换算法家族）。
2. 在 bwrap 沙箱里以非交互模式启动全新 agent 会话（Claude Code `claude -p` 或 Codex `codex exec`，参数以 `--help` 为准）。
3. 会话结束 → guard → lint → hardened check → ABBA → 提交或回滚 → 写档案、wins_traps、results.tsv。
4. 额度限流 → 退避；单轮超时 → 杀掉并回滚。

## 沙箱（bwrap）
- 仓库只读挂载；`problems/<id>/{solution,scratch}/`、`notes.md`、`round_report.md` 可写挂载。
- 透传 `/dev/nvidia*`；保留网络（agent 要连模型 API）；agent 配置目录（`~/.claude`、`~/.codex`）可写。
- GPU 锁文件放在共享可写位置。
- 与"独立低权限用户"方案相比：不改文件属主，ncu 权限与你一致。

## 并行
每题一个 git worktree + tmux 窗口 + 驱动进程；只有测量串行（GPU 锁）。

## 交互模式
前期（调 harness、观察 agent 行为）直接在仓库里交互式启动 agent，不走驱动。
