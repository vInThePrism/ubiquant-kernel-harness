# ubiquant-kernel-harness

九坤投资大模型性能优化挑战赛（初赛：5 道单算子优化题）的 **agent harness**。

> 状态：**架构设计阶段**。仓库里只有目录契约、规程和配置模板，**尚无实现代码**。
> 私有仓库：赛事规则要求题面、规则文档、demo 不得传播，所以题面原文只放本地 `problems/*/spec/`（已 gitignore）。

## 它是什么

Claude Code / Codex CLI 是现成的 agent（模型 + 循环 + 工具）。本仓库是它们的 **harness**：
指令、判卷人、状态存储、护栏、知识。agent 在本仓库目录里启动，读 `CLAUDE.md` / `PROGRAM.md`，
调用 `harness/` 里的命令，只修改自己被允许修改的文件。

```
你（教练） ──设定目标/审阅/提交──▶  harness（本仓库）  ◀── agent（Claude Code / Codex，跑在 Hopper GPU 机上）
                                        │
                                        └─ 本地镜像评测（尽量贴近平台） ──▶ 候选解 ──▶ 人工/浏览器提交平台
```

## 目录

| 路径 | 内容 | 谁能写 |
|---|---|---|
| `CLAUDE.md` / `AGENTS.md` | agent 入口（`AGENTS.md` 是软链接） | 人 |
| `PROGRAM.md` | 单轮优化循环规程 | 人 |
| `docs/` | 架构、规则摘要、待确认问题、知识库 | 人 |
| `harness/` | lint / check / bench / profile / pack / guard / loop 契约（只读） | 人 |
| `problems/<id>/` | 每题：配置、参考实现、解、笔记、实验日志 | 见 `problems/README.md` |
| `submissions/` | 打包后的候选解 + 平台反馈记录 | 脚本/人 |
| `infra/` | GPU 机初始化与版本固定 | 人 |

## 先读哪个

1. `docs/ARCHITECTURE.md`：为什么这样设计（由赛制倒推）
2. `docs/RULES_SUMMARY.md`：赛制要点（自己的话总结，非原文）
3. `docs/OPEN_QUESTIONS.md`：还没确认、会影响实现的问题
