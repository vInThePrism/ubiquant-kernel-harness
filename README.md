# ubiquant-kernel-harness

九坤投资大模型性能优化挑战赛（初赛：5 道单算子优化题）的 **agent harness**。

> 状态：**架构设计阶段（v2，复用优先）**。仓库里只有设计文档和接口契约，**尚无实现代码，第三方代码也尚未引入**。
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
| `PROGRAM.md` | 单轮规程 | 人 |
| `docs/` | 架构、调研、规则摘要、待确认问题、知识库 | 人 |
| `vendor/` | 第三方代码原样引入（Tensara、SOL-ExecBench、KernelAgent 等），清单见 `vendor/VENDOR.md` | 人 |
| `harness/` | L0 平台镜像 → L1 lint/check → L2 bench → L3 profile → L4 档案/记忆 → L5 pack，加 guard 与驱动 | 人 |
| `problems/<id>/` | Tensara 格式题目定义、解、笔记、经验记忆 | 见 `problems/README.md` |
| `archive/` | 所有正确版本的血缘档案 | 驱动 |
| `submissions/` | 打包后的候选解 + 平台反馈 | 脚本/人 |
| `infra/` | GPU 机初始化 | 人 |

## 先读哪个

1. `docs/RESEARCH.md`：调研了哪些代码和论文，复用什么（含"平台疑似基于 Tensara"的证据）
2. `docs/ARCHITECTURE.md`：v2 架构，每层的概念、机制、复用来源，以及实现顺序
3. `docs/DUAL_TRACK.md`：有 ncu 的本地轨 + 无 ncu 的平台轨（含平台实测事实）
4. `docs/OPEN_QUESTIONS.md`：拿到模拟题后要先验证的事
